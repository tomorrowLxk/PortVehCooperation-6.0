"""单车PTGR空间图、懒曲线验证与候选path生成。"""

from dataclasses import dataclass, field
import heapq
import math

import numpy as np

from localPlanner.pathCollision import (
    first_polygon_stop_s,
    interval_contains,
    interval_crossed,
    line_blocked_intervals,
    path_vehicle_intersects,
)
from localPlanner.pathGeometry import (
    append_polyline,
    clean_xy,
    frenet_connector,
    path_curvatures,
    project_to_polyline,
    project_points_to_polyline,
    resample_polyline,
    slice_polyline,
    truncate_polyline,
)
from parameters import (
    PATH_CURVATURE_SMOOTHING_POINTS,
    PATH_CURVATURE_TOLERANCE,
    PATH_CURVATURE_WINDOW,
    PATH_COLLISION_SAMPLE_SPACING,
    PATH_CURVE_SAMPLE_SPACING,
    PATH_G0_LATERAL_TOLERANCE,
    PATH_LANE_CHANGE_MIN_LATERAL_DISTANCE,
    PATH_START_SAME_LANE_CHANGE_LATERAL_DISTANCE,
    PATH_GRAPH_START_OFFSET,
    PATH_LANE_CHANGE_LONGITUDINAL_RATIO,
    PATH_LANE_CHANGE_PENALTY,
    PATH_LATERAL_SAFETY_MARGIN,
    PATH_LANE_CHANGE_LATERAL_SAFETY_MARGIN,
    PATH_JUNCTION_LATERAL_SAFETY_MARGIN,
    PATH_MAX_CANDIDATES,
    PATH_MAX_GRAPH_ITERATIONS,
    PATH_MAX_LANE_CHANGE_LONGITUDINAL_DISTANCE,
    PATH_MAX_LATERAL_CONNECTION_DISTANCE,
    PATH_MAX_SIGNATURES_PER_NODE,
    PATH_NODE_SPACING,
    PATH_OBSTACLE_REAR_CLEARANCE,
    PATH_ON_LINE_HEADING_TOLERANCE_DEG,
    PATH_OUTPUT_POINT_SPACING,
    PATH_REFERENCE_WEIGHT,
    PATH_SEARCH_VALIDATION_BATCH_SIZE,
    PATH_STATIC_STOP_DISTANCE,
    REVERSE_POINT_LOCATE_TOLERANCE,
)


PATH_ON_LINE_POSITION_TOLERANCE = 1e-2


def _max_validation_curvature(path):
    "对空间验收用的曲率序列做固定点数中值平滑。"
    curvature = path_curvatures(path, PATH_CURVATURE_WINDOW)
    if len(curvature) <= 2:
        return 0.0
    radius = PATH_CURVATURE_SMOOTHING_POINTS // 2
    if radius == 0:
        return float(np.max(curvature))
    count = len(curvature)
    if count >= 2 * radius + 1:
        windows = np.lib.stride_tricks.sliding_window_view(
            curvature, 2 * radius + 1)
        maximum = float(np.max(np.median(windows, axis=1)))
    else:
        maximum = 0.0
    for index in list(range(min(radius, count))) + list(range(
            max(radius, count - radius), count)):
        maximum = max(maximum, float(np.median(curvature[
            max(0, index - radius):min(count, index + radius + 1)
        ])))
    return maximum


@dataclass
class PathCandidate:
    xy: np.ndarray
    score: float
    lineSequence: tuple
    maxCurvature: float
    terminalStop: bool = False
    terminalReason: str | None = None
    degraded: bool = False
    degradationReason: str | None = None
    laneChangeBoundaries: tuple = ()


@dataclass
class PathPlanResult:
    success: bool
    candidates: list[PathCandidate] = field(default_factory=list)
    failureReason: str | None = None
    searchNodePaths: tuple[np.ndarray, ...] = ()


@dataclass
class _Node:
    id: str
    point: np.ndarray
    progress: float
    lateral: float
    referenceS: float
    referenceLateral: float
    roles: set[str] = field(default_factory=set)
    lineS: dict[int, float] = field(default_factory=dict)
    headings: dict[int, float] = field(default_factory=dict)


@dataclass
class _Edge:
    id: int
    source: str
    target: str
    sourceLine: int | None
    targetLine: int
    kind: str
    geometry: np.ndarray | None = None
    state: str = "UNKNOWN"
    maxCurvature: float = 0.0
    cost: float = 0.0
    isLaneChange: bool | None = None


@dataclass
class _Graph:
    lines: list[np.ndarray]
    lineMetrics: list
    referenceMetric: "_LineMetric"
    crossMetric: "_LineMetric"
    nodes: dict[str, _Node]
    edges: dict[int, _Edge]
    adjacency: dict[str, list[int]]
    goals: list[str]
    stops: list[str]
    primaryLine: int | None
    currentLine: int
    junctionIntervals: tuple[tuple[tuple[float, float], ...], ...]
    historyJunctionExit: np.ndarray | None = None


@dataclass
class _LineMetric:
    """一次规划内复用的折线弧长、方向和投影数据。"""
    points: np.ndarray
    arc: np.ndarray
    segments: np.ndarray
    segmentLengths: np.ndarray
    headings: np.ndarray

    @classmethod
    def from_line(cls, line):
        points = clean_xy(line)
        if len(points) == 0:
            raise ValueError("_LineMetric requires at least one valid point")
        segments = np.diff(points, axis=0)
        segment_lengths = np.linalg.norm(segments, axis=1)
        arc = np.concatenate(([0.0], np.cumsum(segment_lengths)))
        headings = np.arctan2(segments[:, 1], segments[:, 0])
        return cls(points, arc, segments, segment_lengths, headings)

    @property
    def total(self):
        return float(self.arc[-1])

    def values_at(self, values):
        targets = np.clip(
            np.asarray(values, dtype=float), 0.0, self.arc[-1])
        if len(self.points) == 1:
            return (np.repeat(self.points, len(targets), axis=0),
                    np.full(len(targets), np.nan))
        indices = np.minimum(
            np.searchsorted(self.arc, targets, side="right") - 1,
            len(self.points) - 2,
        )
        indices = np.maximum(indices, 0)
        lengths = self.segmentLengths[indices]
        ratios = np.divide(
            targets - self.arc[indices], lengths,
            out=np.zeros(len(targets), dtype=float),
            where=lengths > 1e-12,
        )
        points = (
            self.points[indices]
            + ratios[:, None] * self.segments[indices]
        )
        return points, self.headings[indices]

    def project_many(self, query_points):
        queries = np.asarray(query_points, dtype=float).reshape(-1, 2)
        if len(self.points) == 1:
            count = len(queries)
            return {
                "s": np.zeros(count),
                "d": np.full(count, np.nan),
                "distance": np.linalg.norm(queries - self.points[0], axis=1),
                "point": np.repeat(self.points, count, axis=0),
                "tangent": np.full((count, 2), np.nan),
                "segmentIndex": np.full(count, -1, dtype=int),
            }
        lengths_squared = self.segmentLengths * self.segmentLengths
        residuals = queries[:, None, :] - self.points[:-1][None, :, :]
        ratios = np.divide(
            np.sum(residuals * self.segments[None, :, :], axis=2),
            lengths_squared[None, :],
            out=np.zeros((len(queries), len(self.segments)), dtype=float),
            where=lengths_squared[None, :] > 1e-12,
        )
        ratios = np.clip(ratios, 0.0, 1.0)
        projections = (
            self.points[:-1][None, :, :]
            + ratios[:, :, None] * self.segments[None, :, :]
        )
        differences = queries[:, None, :] - projections
        distances_squared = np.sum(differences * differences, axis=2)
        indices = np.argmin(distances_squared, axis=1)
        rows = np.arange(len(queries))
        lengths = self.segmentLengths[indices]
        tangents = np.divide(
            self.segments[indices], lengths[:, None],
            out=np.tile(np.asarray([[1.0, 0.0]]), (len(queries), 1)),
            where=lengths[:, None] > 1e-12,
        )
        residual = differences[rows, indices]
        return {
            "s": self.arc[indices] + ratios[rows, indices] * lengths,
            "d": tangents[:, 0] * residual[:, 1]
                 - tangents[:, 1] * residual[:, 0],
            "distance": np.sqrt(distances_squared[rows, indices]),
            "point": projections[rows, indices],
            "tangent": tangents,
            "segmentIndex": indices,
        }

    def project(self, point):
        values = self.project_many(np.asarray(point, dtype=float)[:2])
        return {
            key: (value[0].copy() if isinstance(value[0], np.ndarray)
                  else float(value[0]))
            for key, value in values.items()
        }

    def slice(self, start_s, end_s):
        start = float(np.clip(start_s, 0.0, self.arc[-1]))
        end = float(np.clip(end_s, start, self.arc[-1]))
        boundaries, _ = self.values_at([start, end])
        mask = (self.arc > start + 1e-9) & (self.arc < end - 1e-9)
        middle = self.points[mask]
        if end <= start + 1e-9:
            return boundaries[:1]
        return clean_xy(np.vstack((boundaries[0], middle, boundaries[1])))

    def frenet_hermite_connector(
            self, start, start_heading, start_reference_s,
            end, end_heading, end_reference_s, spacing):
        """使用当前已缓存的参考线几何量生成 Frenet-Hermite 连接线。"""
        first = np.asarray(start, dtype=float)[:2]
        last = np.asarray(end, dtype=float)[:2]
        start_s = float(start_reference_s)
        end_s = float(end_reference_s)
        span = end_s - start_s
        if span <= 1e-9:
            return clean_xy(np.vstack((first, last)))
        if len(self.points) == 1:
            raise ValueError("Frenet connector requires a line direction")

        curvature_step = max(0.1, min(float(spacing), 0.5))
        lower_start = max(0.0, start_s - curvature_step)
        upper_start = min(self.total, start_s + curvature_step)
        lower_end = max(0.0, end_s - curvature_step)
        upper_end = min(self.total, end_s + curvature_step)
        state_s = np.asarray([
            start_s, lower_start, upper_start,
            end_s, lower_end, upper_end,
        ])
        state_points, state_headings = self.values_at(state_s)

        def endpoint_state(point, heading, offset, lower, upper):
            reference_heading = state_headings[offset]
            normal = np.asarray([
                -math.sin(reference_heading), math.cos(reference_heading)])
            lateral = float(np.dot(point - state_points[offset], normal))
            if upper <= lower + 1e-9:
                reference_curvature = 0.0
            else:
                heading_delta = math.atan2(
                    math.sin(state_headings[offset + 2]
                             - state_headings[offset + 1]),
                    math.cos(state_headings[offset + 2]
                             - state_headings[offset + 1]),
                )
                reference_curvature = heading_delta / (upper - lower)
            relative_heading = math.atan2(
                math.sin(float(heading) - reference_heading),
                math.cos(float(heading) - reference_heading),
            )
            slope = (
                (1.0 - reference_curvature * lateral)
                * math.tan(relative_heading)
            )
            return lateral, slope

        start_d, start_slope = endpoint_state(
            first, start_heading, 0, lower_start, upper_start)
        end_d, end_slope = endpoint_state(
            last, end_heading, 3, lower_end, upper_end)

        count = max(
            3, int(math.ceil(span / max(float(spacing), 0.1))) + 1)
        sample_s = np.linspace(start_s, end_s, count)
        parameter = (sample_s - start_s) / span
        h00 = 2.0 * parameter ** 3 - 3.0 * parameter ** 2 + 1.0
        h10 = parameter ** 3 - 2.0 * parameter ** 2 + parameter
        h01 = -2.0 * parameter ** 3 + 3.0 * parameter ** 2
        h11 = parameter ** 3 - parameter ** 2
        lateral = (
            h00 * start_d
            + h10 * span * start_slope
            + h01 * end_d
            + h11 * span * end_slope
        )
        bases, headings = self.values_at(sample_s)
        normals = np.column_stack((-np.sin(headings), np.cos(headings)))
        result = bases + lateral[:, None] * normals
        result[0] = first
        result[-1] = last
        return resample_polyline(result, spacing)


def plan_spatial_path(
        drivable_lines, current_position, current_heading, reference_line,
        polygons, vehicle_static_info, vehicle_dynamic_info,
        reverse_point=None, stop_at_route_end=False,
        continuation_path=None, destination_lane_id=None,
        current_lane_id=None, history_junction_match=False):
    current = np.asarray(current_position, dtype=float)[:2]
    reference = clean_xy(reference_line)
    if (stop_at_route_end and len(reference) == 1
            and np.linalg.norm(reference[0] - current) <= 1e-6):
        return PathPlanResult(True, [PathCandidate(
            current.reshape(1, 2), 0.0, (), 0.0,
            True, "GLOBAL_ROUTE_END",
        )])
    if len(reference) < 2:
        return PathPlanResult(False, failureReason="INVALID_REFERENCE_LINE")

    lines = []
    line_lane_segments = []
    for raw_line in drivable_lines:
        line = clean_xy(getattr(raw_line, 'points', raw_line))
        if len(line) >= 2:
            lines.append(line)
            line_lane_segments.append(tuple(
                getattr(raw_line, 'laneSegments', ())
            ))
    if not lines:
        return PathPlanResult(False, failureReason="NO_DRIVABLE_LINE")
    graph = _build_graph(
        lines, line_lane_segments,
        current, float(current_heading), reference, polygons,
        vehicle_static_info, vehicle_dynamic_info, reverse_point,
        continuation_path, stop_at_route_end, destination_lane_id,
        current_lane_id, history_junction_match,
    )
    searchNodePaths = []
    searchGoals = graph.goals
    terminalLine = graph.primaryLine

    immediate = []
    immediate.extend((node_id, "REVERSE_POINT")
                     for node_id in searchGoals
                     if "R" in graph.nodes[node_id].roles)
    if stop_at_route_end:
        immediate.extend((node_id, "GLOBAL_ROUTE_END")
                         for node_id in searchGoals
                         if "G" in graph.nodes[node_id].roles)
    immediate.extend((node_id, "STATIC_OBSTACLE_STOP")
                     for node_id in graph.stops)
    for node_id, reason in immediate:
        if np.linalg.norm(graph.nodes[node_id].point - current) <= 1e-6:
            return PathPlanResult(True, [PathCandidate(
                current.reshape(1, 2), 0.0,
                (graph.currentLine,), 0.0, True, reason,
            )])

    for goal_id in searchGoals:
        candidates, safeNodePaths, _, _ = _strict_candidates(
            graph, goal_id, reference, polygons,
            vehicle_static_info, vehicle_dynamic_info,
        )
        searchNodePaths.extend(safeNodePaths)
        if candidates:
            terminal = graph.nodes[goal_id]
            stop = "R" in terminal.roles or (
                stop_at_route_end and "G" in terminal.roles)
            reason = (
                "REVERSE_POINT" if "R" in terminal.roles
                else "GLOBAL_ROUTE_END" if stop else None
            )
            candidates = [
                PathCandidate(
                    item.xy, item.score, item.lineSequence,
                    item.maxCurvature, stop, reason,
                    laneChangeBoundaries=item.laneChangeBoundaries,
                )
                for item in candidates
            ]
            return PathPlanResult(
                True, select_optimal_paths(candidates, reference),
                searchNodePaths=tuple(searchNodePaths))

        if safeNodePaths and graph.historyJunctionExit is None:
            terminal = graph.nodes[goal_id]
            terminal_reason = (
                "REVERSE_POINT" if "R" in terminal.roles
                else "GLOBAL_ROUTE_END"
                if stop_at_route_end and "G" in terminal.roles
                else None
            )
            fallback = _frenet_fallback(
                current, graph.nodes[goal_id].point, reference, polygons,
                vehicle_static_info, vehicle_dynamic_info,
                terminal_reason=terminal_reason,
            )
            return PathPlanResult(
                True, [fallback],
                searchNodePaths=tuple(searchNodePaths))

    ordered_stops = sorted(
        graph.stops,
        key=lambda node_id: (
            0 if (
                terminalLine is not None
                and terminalLine in graph.nodes[node_id].lineS
            ) else 1,
            graph.nodes[node_id].lateral,
            graph.nodes[node_id].progress,
        ),
    )
    for stop_id in ordered_stops:
        candidates, safeNodePaths, _, _ = _strict_candidates(
            graph, stop_id, reference, polygons,
            vehicle_static_info, vehicle_dynamic_info,
        )
        searchNodePaths.extend(safeNodePaths)
        if candidates:
            candidates = [
                PathCandidate(
                    item.xy, item.score, item.lineSequence,
                    item.maxCurvature, True, "STATIC_OBSTACLE_STOP",
                    laneChangeBoundaries=item.laneChangeBoundaries,
                )
                for item in candidates
            ]
            return PathPlanResult(
                True, select_optimal_paths(candidates, reference),
                searchNodePaths=tuple(searchNodePaths))
    return PathPlanResult(
        False, failureReason="NO_SPATIAL_PATH",
        searchNodePaths=tuple(searchNodePaths))

def select_optimal_paths(candidates, reference_line):
    """???????????path?????????????????"""
    best_by_signature = {}
    for candidate in candidates:
        path = clean_xy(candidate.xy)
        lateral = float(np.mean(np.abs(
            project_points_to_polyline(path, reference_line)["d"]
        )))
        length = float(np.sum(np.linalg.norm(
            np.diff(path, axis=0), axis=1)))
        curvature = float(candidate.maxCurvature)
        laneChanges = sum(
            sourceLine != targetLine
            for sourceLine, targetLine in zip(
                candidate.lineSequence[:-1],
                candidate.lineSequence[1:],
            )
        )
        score = (
            length
            + PATH_REFERENCE_WEIGHT * lateral
            + PATH_LANE_CHANGE_PENALTY * laneChanges
        )
        value = PathCandidate(
            path, score, candidate.lineSequence, curvature,
            candidate.terminalStop, candidate.terminalReason,
            candidate.degraded, candidate.degradationReason,
            candidate.laneChangeBoundaries,
        )
        previous = best_by_signature.get(value.lineSequence)
        if previous is None or value.score < previous.score:
            best_by_signature[value.lineSequence] = value
    ranked = sorted(
        best_by_signature.values(),
        key=lambda item: (item.score, len(item.lineSequence)),
    )
    selected = []
    geometry_keys = set()
    for candidate in ranked:
        geometry_key = tuple(map(tuple, np.round(candidate.xy, 3)))
        if geometry_key in geometry_keys:
            continue
        geometry_keys.add(geometry_key)
        selected.append(candidate)
        if len(selected) >= PATH_MAX_CANDIDATES:
            break
    return selected


def _build_graph(
        lines, line_lane_segments,
        current, current_heading, reference, polygons,
        static_info, dynamic_info, reverse_point, continuation_path,
        stop_at_route_end, destination_lane_id, current_lane_id,
        history_junction_match=False):
    line_metrics = [_LineMetric.from_line(line) for line in lines]
    reference_metric = _LineMetric.from_line(reference)
    cross_metric = max(line_metrics, key=lambda metric: metric.total)
    current_projections = [metric.project(current) for metric in line_metrics]
    current_line = min(
        range(len(lines)),
        key=lambda index: current_projections[index]["distance"],
    )
    if current_lane_id is not None:
        matched_junction_lines = [
            index for index, segments in enumerate(line_lane_segments)
            if any(
                segment.isJunction
                and str(segment.laneId) == str(current_lane_id)
                and segment.startS - 1e-6
                <= current_projections[index]["s"]
                < segment.endS - 1e-6
                for segment in segments
            )
        ]
        if matched_junction_lines:
            current_line = min(
                matched_junction_lines,
                key=lambda index: current_projections[index]["distance"],
            )
    reference_start_projection = reference_metric.project(current)
    reference_start_s = reference_start_projection["s"]
    nodes = {
        "S": _Node(
            "S", current.copy(), 0.0,
            abs(float(reference_start_projection["d"])),
            float(reference_start_s),
            float(reference_start_projection["d"]), {"S"},
            {current_line: float(current_projections[current_line]["s"])},
            {current_line: float(current_heading)},
        )
    }
    node_keys = {}
    line_nodes = {index: [] for index in range(len(lines))}
    blocked = {}

    length = float(static_info["length"])
    width = float(static_info['width'])
    longitudinal_uncertainty = float(
        dynamic_info.get('longitudinalUncertainty', 0.0))
    lateral_uncertainty = float(
        dynamic_info.get('lateralUncertainty', 0.0))
    for line_index, line in enumerate(lines):
        metric = line_metrics[line_index]
        blocked[line_index] = line_blocked_intervals(
            line, polygons, length, width,
            longitudinal_uncertainty, lateral_uncertainty,
            PATH_LATERAL_SAFETY_MARGIN,
            PATH_STATIC_STOP_DISTANCE,
            PATH_OBSTACLE_REAR_CLEARANCE,
            PATH_CURVE_SAMPLE_SPACING,
        )

        total = metric.total
        line_start_s = float(current_projections[line_index]['s'])
        sample_s = np.arange(
            line_start_s + PATH_GRAPH_START_OFFSET,
            total,
            PATH_NODE_SPACING,
        )
        lane_segments = line_lane_segments[line_index]
        if lane_segments:
            # 普通车道仍按固定间距放置P点；交叉口内虚拟车道不切分，
            # 在搜索图中只保留该车道的头、尾节点。
            sample_s = [
                float(value) for value in sample_s
                if any(
                    not segment.isJunction
                    and segment.startS - 1e-6 <= value
                    <= segment.endS + 1e-6
                    for segment in lane_segments
                )
            ]
        specifications = [
            (float(value), {"P"}, "P")
            for value in sample_s
            if not interval_contains(blocked[line_index], value)
        ]

        for segment_index, segment in enumerate(lane_segments):
            if not segment.isJunction:
                continue
            for boundary_index, value in enumerate(
                    (segment.startS, segment.endS)):
                if (value <= line_start_s + 1e-6
                        or value > total + 1e-6
                        or interval_contains(blocked[line_index], value)):
                    continue
                specifications.append((
                    float(value), {"P"},
                    f"J{segment_index}_{boundary_index}",
                ))

        for obstacle_index, interval in enumerate(blocked[line_index]):
            stop_s = float(interval.startS)
            junction_segment = next((
                segment for segment in lane_segments
                if segment.isJunction
                and segment.startS + 1e-6 < interval.startS
                < segment.endS - 1e-6
            ), None)
            if junction_segment is not None:
                if line_start_s < junction_segment.startS - 1e-6:
                    stop_s = float(junction_segment.startS)
                elif line_start_s < junction_segment.endS - 1e-6:
                    stop_s = float(line_start_s)
                else:
                    continue
            if (line_index == current_line
                    and stop_s <= line_start_s + 1e-6):
                nodes["S"].roles.add("T")
                continue
            specifications.append((
                stop_s, {"T"}, f"T{obstacle_index}"))

        if not interval_contains(blocked[line_index], total):
            terminal_roles = {"P"} if stop_at_route_end else {"G"}
            terminal_suffix = "END" if stop_at_route_end else "G"
            specifications.append((total, terminal_roles, terminal_suffix))
        values = [item[0] for item in specifications]
        points, headings = metric.values_at(values)
        reference_projections = reference_metric.project_many(points)
        for item_index, (value, roles, suffix) in enumerate(specifications):
            _add_node(
                nodes, node_keys, line_nodes, line_index, value,
                points[item_index], headings[item_index],
                float(reference_projections["s"][item_index]),
                float(reference_projections["d"][item_index]),
                float(reference_projections["s"][item_index]
                      - reference_start_s),
                abs(float(reference_projections["d"][item_index])),
                line_metrics, roles, suffix=suffix,
            )

    reverse_id = None
    if reverse_point is not None:
        reverse = np.asarray(reverse_point, dtype=float)[:2]
        ranked = []
        for line_index, metric in enumerate(line_metrics):
            projection = metric.project(reverse)
            residual = reverse - projection["point"]
            along = float(np.dot(residual, projection["tangent"]))
            if ((projection["s"] >= metric.total - 1e-6
                 and along > 1e-6)
                    or (projection["s"] <= 1e-6 and along < -1e-6)):
                continue
            if projection["distance"] > REVERSE_POINT_LOCATE_TOLERANCE:
                continue
            if projection["s"] <= current_projections[line_index]["s"] + 1e-6:
                continue
            if interval_contains(blocked[line_index], projection["s"]):
                continue
            ranked.append((projection["distance"], line_index, projection))
        if ranked:
            _, line_index, projection = min(ranked)
            reference_projection = reference_metric.project(reverse)
            reverse_id = _add_node(
                nodes, node_keys, line_nodes, line_index,
                projection["s"], reverse,
                line_metrics[line_index].values_at(
                    [projection["s"]])[1][0],
                float(reference_projection["s"]),
                float(reference_projection["d"]),
                float(reference_projection["s"] - reference_start_s),
                abs(float(reference_projection["d"])),
                line_metrics, {"R"}, suffix="R",
            )

    for line_index in line_nodes:
        unique = sorted(
            set(line_nodes[line_index]),
            key=lambda node_id: nodes[node_id].lineS[line_index],
        )
        line_nodes[line_index] = unique

    if stop_at_route_end and reverse_id is None:
        destination_lane_id = (
            None if destination_lane_id is None
            else str(destination_lane_id)
        )
        destination_lines = [
            line_index
            for line_index, segments in enumerate(line_lane_segments)
            if any(
                str(segment.laneId) == destination_lane_id
                for segment in segments
            )
        ]
        primary_line = min(
            destination_lines or range(len(line_metrics)),
            key=lambda index: (
                line_metrics[index].project(reference[-1])['distance'],
                index,
            ),
        )
        destination_needs_lane_change = (
            destination_lane_id is not None
            and not destination_lines
            and line_metrics[primary_line].project(reference[-1])['distance']
            > PATH_LANE_CHANGE_MIN_LATERAL_DISTANCE
        )
        destination_heading = float(reference_metric.headings[-1])
        destination_id = "D"
        nodes[destination_id] = _Node(
            destination_id,
            reference[-1].copy(),
            float(reference_metric.total - reference_start_s),
            0.0,
            float(reference_metric.total),
            0.0,
            {"G", "LC"} if destination_needs_lane_change else {"G"},
            {},
            {primary_line: destination_heading},
        )
        goals = [destination_id]
    else:
        goals, primary_line = _ordered_goals(
            nodes, line_metrics, current, current_line, reverse_id)
    stops = [
        node.id for node in nodes.values() if "T" in node.roles
    ]
    edges = {}
    adjacency = {node_id: [] for node_id in nodes}
    edge_keys = set()

    # 起点先接入当前所在可行域线。这样正常直行沿零换线代价向前传播，
    # 不会为了抵达第一个P点而枚举全部跨线Hermite边。
    current_start_s = current_projections[current_line]["s"]
    current_junction_end_s = None
    for segment in line_lane_segments[current_line]:
        if (segment.isJunction
                and segment.startS - 1e-6 <= current_start_s
                < segment.endS - 1e-6):
            current_junction_end_s = float(segment.endS)
            break

    for target_id in line_nodes[current_line]:
        target = nodes[target_id]
        target_s = target.lineS[current_line]
        if target_s <= current_start_s + 1e-6:
            continue
        if (current_junction_end_s is not None
                and abs(target_s - current_junction_end_s) > 1e-6
                and not (target_id == reverse_id
                         and target_s < current_junction_end_s)):
            continue
        is_current_junction_exit = (
            current_junction_end_s is not None
            and abs(target_s - current_junction_end_s) <= 1e-6
        )
        if (target.progress > PATH_MAX_LANE_CHANGE_LONGITUDINAL_DISTANCE
                and not is_current_junction_exit):
            break
        if interval_crossed(
                blocked[current_line], current_start_s, target_s):
            continue
        projected_start = current_projections[current_line]["point"]
        heading_error = abs(math.atan2(
            math.sin(current_heading - line_metrics[current_line].values_at(
                [current_start_s])[1][0]),
            math.cos(current_heading - line_metrics[current_line].values_at(
                [current_start_s])[1][0]),
        ))
        if (np.linalg.norm(projected_start - current)
                <= PATH_ON_LINE_POSITION_TOLERANCE
                and heading_error <= math.radians(
                    PATH_ON_LINE_HEADING_TOLERANCE_DEG)):
            geometry = line_metrics[current_line].slice(
                current_start_s, target_s)
            geometry[0] = current
        else:
            geometry = line_metrics[current_line].frenet_hermite_connector(
                current, current_heading,
                current_start_s,
                target.point, target.headings[current_line],
                target_s,
                PATH_CURVE_SAMPLE_SPACING,
            )
        _add_edge(
            edges, adjacency, edge_keys, "S", target_id,
            current_line, current_line, "SAME", geometry, nodes,
        )

    for line_index, group in line_nodes.items():
        for source_id, target_id in zip(group[:-1], group[1:]):
            source, target = nodes[source_id], nodes[target_id]
            if source.roles.intersection({"G", "T", "R"}):
                continue
            source_s = source.lineS[line_index]
            target_s = target.lineS[line_index]
            if interval_crossed(blocked[line_index], source_s, target_s):
                continue
            _add_edge(
                edges, adjacency, edge_keys, source_id, target_id,
                line_index, line_index, "SAME", None, nodes,
            )

    sources = ["S"] + [
        node.id for node in nodes.values()
        if "P" in node.roles and node.id != "S"
    ]
    source_points = np.asarray([nodes[node_id].point for node_id in sources])
    lateral_to_line = {}
    for target_line, metric in enumerate(line_metrics):
        distances = metric.project_many(source_points)["distance"]
        for source_id, distance in zip(sources, distances):
            lateral_to_line[(source_id, target_line)] = float(distance)
    for source_id in sources:
        if source_id == "S" and current_junction_end_s is not None:
            continue
        source = nodes[source_id]
        source_lines = set(source.lineS)
        for target_line, group in line_nodes.items():
            if target_line in source_lines:
                continue
            lateral = lateral_to_line[(source_id, target_line)]
            if lateral > PATH_MAX_LATERAL_CONNECTION_DISTANCE:
                continue
            for target_id in group:
                target = nodes[target_id]
                delta = target.progress - source.progress
                if delta <= 1e-6:
                    continue
                if delta < lateral * PATH_LANE_CHANGE_LONGITUDINAL_RATIO:
                    continue
                if delta > PATH_MAX_LANE_CHANGE_LONGITUDINAL_DISTANCE:
                    continue
                source_line = (
                    min(source_lines) if source_lines else None
                )
                _add_edge(
                    edges, adjacency, edge_keys, source_id, target_id,
                    source_line, target_line, "CROSS", None, nodes,
                )


    if stop_at_route_end and reverse_id is None:
        destination_id = goals[0]
        destination = nodes[destination_id]
        terminal_sources = list(line_nodes[primary_line])
        if (current_line == primary_line
                and (current_junction_end_s is None
                     or destination.referenceS <= reference_metric.project(
                         line_metrics[current_line].values_at(
                             [current_junction_end_s])[0][0]
                     )["s"] + 1e-2)):
            terminal_sources.insert(0, "S")
        for source_id in terminal_sources:
            source = nodes[source_id]
            if source.roles.intersection({"G", "T", "R"}):
                continue
            distance = float(np.linalg.norm(
                destination.point - source.point))
            longitudinal = float(
                destination.referenceS - source.referenceS)
            if longitudinal <= 1e-6:
                if distance > 1e-6:
                    continue
                geometry = clean_xy(np.vstack((
                    source.point, destination.point)))
            else:
                if (longitudinal
                        < source.lateral
                        * PATH_LANE_CHANGE_LONGITUDINAL_RATIO):
                    continue
                geometry = None
            _add_edge(
                edges, adjacency, edge_keys,
                source_id, destination_id,
                primary_line, primary_line,
                "GLOBAL", geometry, nodes,
            )
    graph = _Graph(
        lines, line_metrics, reference_metric, cross_metric,
        nodes, edges, adjacency, goals, stops,
        primary_line, current_line,
        tuple(tuple(
            (float(segment.startS), float(segment.endS))
            for segment in segments if segment.isJunction
        ) for segments in line_lane_segments),
        (line_metrics[current_line].values_at(
            [current_junction_end_s])[0][0]
         if history_junction_match and current_junction_end_s is not None
         else None))
    if current_junction_end_s is None:
        _prefer_safe_continuation_edge(
            graph, edge_keys, continuation_path,
            polygons, static_info, dynamic_info,
        )
    return graph


def _add_node(
        nodes, node_keys, line_nodes, line_index, line_s,
        point, heading, reference_s, reference_d, progress, lateral,
        line_metrics,
        roles, suffix="P"):
    key = (
        round(float(point[0]), 6),
        round(float(point[1]), 6),
        round(float(reference_s), 3),
    )
    node_id = None
    for candidate_id in node_keys.get(key, ()):
        candidate = nodes[candidate_id]
        if any(_continuous_shared_point(
                line_metrics[line_index], line_s,
                line_metrics[other_line], other_s)
                for other_line, other_s in candidate.lineS.items()):
            node_id = candidate_id
            break
    if node_id is None:
        node_id = f"N{len(nodes)}_{suffix}"
        node_keys.setdefault(key, []).append(node_id)
        nodes[node_id] = _Node(
            node_id,
            np.asarray(point, dtype=float)[:2],
            float(progress), float(lateral), float(reference_s),
            float(reference_d),
        )
    node = nodes[node_id]
    node.roles.update(roles)
    node.lineS[line_index] = float(line_s)
    node.headings[line_index] = float(heading)
    line_nodes[line_index].append(node_id)
    return node_id


def _continuous_shared_point(first, first_s, second, second_s):
    """仅合并连续重合区段；孤立几何交叉点保持为两个节点。"""
    first_heading = first.values_at([first_s])[1][0]
    second_heading = second.values_at([second_s])[1][0]
    if math.cos(first_heading - second_heading) < 1.0 - 1e-6:
        return False
    first_total = first.total
    second_total = second.total
    for offset in (-0.5, 0.5):
        first_test = float(first_s) + offset
        second_test = float(second_s) + offset
        if (0.0 <= first_test <= first_total
                and 0.0 <= second_test <= second_total
                and np.linalg.norm(
                    first.values_at([first_test])[0][0]
                    - second.values_at([second_test])[0][0]
                ) <= 1e-5):
            return True
    return False


def _ordered_goals(nodes, line_metrics, current, current_line, reverse_id):
    if reverse_id is not None:
        line_index = min(nodes[reverse_id].lineS)
        return [reverse_id], line_index
    goals = [
        node for node in nodes.values() if "G" in node.roles
    ]
    if not goals:
        return [], None
    primary = min(goals, key=lambda item: (
        0 if item.lateral < PATH_G0_LATERAL_TOLERANCE else 1,
        item.lateral, -item.progress, item.id,
    ))
    primary_line = min(primary.lineS)

    current_on_primary = (
        line_metrics[primary_line].project(current)["distance"] <= 1e-6)
    current_side = 0.0
    if not current_on_primary and current_line != primary_line:
        current_projection = line_metrics[primary_line].project(
            line_metrics[current_line].points[-1])
        current_side = math.copysign(
            1.0, current_projection["d"]
        ) if abs(current_projection["d"]) > 1e-6 else 0.0

    def order(node):
        if node.id == primary.id:
            return (-1, 0.0, node.id)
        signed = line_metrics[primary_line].project(node.point)["d"]
        same_side = (
            current_side == 0.0
            or abs(signed) <= 1e-6
            or math.copysign(1.0, signed) == current_side
        )
        return (0 if same_side else 1, abs(signed), node.id)

    ordered = sorted(goals, key=order)
    return [item.id for item in ordered], primary_line


def _add_edge(
        edges, adjacency, edge_keys, source_id, target_id,
        source_line, target_line, kind, geometry, nodes):
    key = (source_id, target_id, source_line, target_line)
    if key in edge_keys:
        return
    edge_keys.add(key)
    edge_id = len(edges)
    source, target = nodes[source_id], nodes[target_id]
    if geometry is not None:
        cost = float(np.sum(np.linalg.norm(
            np.diff(geometry, axis=0), axis=1)))
    elif kind == "SAME":
        cost = abs(
            target.lineS[target_line] - source.lineS[target_line])
    else:
        cost = math.hypot(
            target.referenceS - source.referenceS,
            target.referenceLateral - source.referenceLateral,
        )
    cost += PATH_REFERENCE_WEIGHT * 0.5 * (
        source.lateral + target.lateral)
    if kind == "CROSS":
        cost += PATH_LANE_CHANGE_PENALTY
    edges[edge_id] = _Edge(
        edge_id, source_id, target_id, source_line, target_line,
        kind, geometry, "UNKNOWN", 0.0, cost,
    )
    adjacency[source_id].append(edge_id)


def _prefer_safe_continuation_edge(
        graph, edge_keys, continuation_path,
        polygons, static_info, dynamic_info):
    """Prefer the safe unfinished prefix of the previous base path."""
    if continuation_path is None:
        return
    previous = clean_xy(continuation_path)
    if len(previous) < 2:
        return

    previous_metric = _LineMetric.from_line(previous)
    current = graph.nodes["S"].point
    current_projection = previous_metric.project(current)
    if current_projection["distance"] > PATH_G0_LATERAL_TOLERANCE:
        return
    if (graph.lineMetrics[graph.currentLine].project(current)["distance"]
            <= PATH_G0_LATERAL_TOLERANCE):
        return
    start_s = float(current_projection["s"])
    minimum_s = start_s + PATH_GRAPH_START_OFFSET
    if minimum_s >= previous_metric.total - 1e-6:
        return

    anchors = []
    for node in graph.nodes.values():
        if node.id == "S" or not node.lineS:
            continue
        projection = previous_metric.project(node.point)
        old_s = float(projection["s"])
        if (old_s < minimum_s
                or projection["distance"] > PATH_G0_LATERAL_TOLERANCE):
            continue
        check_s = min(previous_metric.total, old_s + PATH_NODE_SPACING)
        check_point = previous_metric.values_at([check_s])[0][0]
        for line_index in node.lineS:
            if line_index == graph.currentLine:
                continue
            if (graph.lineMetrics[line_index].project(check_point)["distance"]
                    > PATH_G0_LATERAL_TOLERANCE):
                continue
            anchors.append((old_s, projection["distance"], node, line_index))

    original_edges = list(graph.adjacency["S"])
    for old_s, _, anchor, target_line in sorted(
            anchors, key=lambda item: (item[1], item[0], item[2].id)):
        geometry = previous_metric.slice(start_s, old_s)
        geometry[0] = current
        geometry = append_polyline(geometry, anchor.point.reshape(1, 2))

        before = len(graph.edges)
        _add_edge(
            graph.edges, graph.adjacency, edge_keys,
            "S", anchor.id, None, target_line,
            "CONTINUATION", geometry, graph.nodes,
        )
        if len(graph.edges) == before:
            continue
        edge_id = len(graph.edges) - 1
        _validate_edge(
            graph, graph.edges[edge_id],
            polygons, static_info, dynamic_info,
        )
        if graph.edges[edge_id].state == "VALID":
            graph.adjacency["S"] = [edge_id]
            return
    graph.adjacency["S"] = original_edges


def _same_line_baseline_paths(graph, terminal, dynamic_info):
    """Build independent same-line S-P-G candidates without graph search."""
    current_line = graph.currentLine
    metric = graph.lineMetrics[current_line]
    current_node = graph.nodes["S"]
    current = current_node.point
    start_s = current_node.lineS[current_line]
    end_s = terminal.lineS[current_line]
    current_heading = float(dynamic_info.get("heading", 0.0))
    projected_start, line_headings = metric.values_at([start_s])
    heading_error = abs(math.atan2(
        math.sin(current_heading - line_headings[0]),
        math.cos(current_heading - line_headings[0]),
    ))
    if (np.linalg.norm(projected_start[0] - current)
            <= PATH_ON_LINE_POSITION_TOLERANCE
            and heading_error <= math.radians(
                PATH_ON_LINE_HEADING_TOLERANCE_DEG)):
        path = metric.slice(start_s, end_s)
        path[0] = current
        return [(path, clean_xy(np.vstack((current, terminal.point))))]

    anchors = sorted(
        [
            node
            for node in graph.nodes.values()
            if node.id != "S"
            and "P" in node.roles
            and current_line in node.lineS
            and start_s + 1e-6 < node.lineS[current_line]
            < end_s - 1e-6
            and node.lineS[current_line] - start_s
            <= PATH_MAX_LANE_CHANGE_LONGITUDINAL_DISTANCE + 1e-6
        ],
        key=lambda node: node.lineS[current_line],
    )
    if not anchors:
        anchors = [terminal]

    candidates = []
    for anchor in anchors:
        anchor_s = anchor.lineS[current_line]
        first = metric.frenet_hermite_connector(
            current, current_heading,
            start_s,
            anchor.point, anchor.headings[current_line],
            anchor_s,
            PATH_CURVE_SAMPLE_SPACING,
        )
        remainder = metric.slice(anchor_s, end_s)
        path = append_polyline(first, remainder)
        node_path = clean_xy(np.vstack((
            current,
            anchor.point,
            terminal.point,
        )))
        candidates.append((path, node_path))
    return candidates

def _path_margin_intervals(graph, path, line_index, lane_change_until=0.0):
    """Mark junction and lane-change arc lengths for exact collision checks."""
    points = clean_xy(path)
    if len(points) < 2:
        return ()
    arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(
        np.diff(points, axis=0), axis=1))))
    intervals = []
    if lane_change_until > 0.0:
        intervals.append((0.0, min(float(lane_change_until), float(arc[-1])),
                          PATH_LANE_CHANGE_LATERAL_SAFETY_MARGIN))
    if line_index is not None and graph.junctionIntervals[line_index]:
        projected = graph.lineMetrics[line_index].project_many(points)["s"]
        for start_s, end_s in graph.junctionIntervals[line_index]:
            indices = np.flatnonzero(
                (np.minimum(projected[:-1], projected[1:]) < end_s + 1e-9)
                & (np.maximum(projected[:-1], projected[1:]) > start_s - 1e-9)
            )
            intervals.extend((float(arc[i]), float(arc[i + 1]),
                              PATH_JUNCTION_LATERAL_SAFETY_MARGIN)
                             for i in indices)
    return tuple(intervals)


def _edge_margin_intervals(graph, edge):
    if edge.geometry is None:
        return ()
    if _is_lane_change_edge(graph, edge) or (
            edge.source == "S" and edge.kind in ("SAME", "CONTINUATION")
            and graph.lineMetrics[edge.targetLine].project(
                graph.nodes["S"].point)["distance"]
            > PATH_START_SAME_LANE_CHANGE_LATERAL_DISTANCE):
        length = float(np.linalg.norm(np.diff(edge.geometry, axis=0), axis=1).sum())
        return ((0.0, length, PATH_LANE_CHANGE_LATERAL_SAFETY_MARGIN),)
    return _path_margin_intervals(graph, edge.geometry, edge.targetLine)


def _joined_margin_intervals(graph, edge_ids):
    intervals = []
    offset = 0.0
    previous_end = None
    for edge_id in edge_ids:
        edge = graph.edges[edge_id]
        if previous_end is not None:
            gap = float(np.linalg.norm(edge.geometry[0] - previous_end))
            if gap > 1e-8:
                offset += gap
        for start_s, end_s, margin in _edge_margin_intervals(graph, edge):
            intervals.append((offset + start_s, offset + end_s, margin))
        offset += float(np.linalg.norm(np.diff(edge.geometry, axis=0), axis=1).sum())
        previous_end = edge.geometry[-1]
    return tuple(intervals)


def _strict_candidates(
        graph, target_id, reference, polygons, static_info, dynamic_info):
    collision_pairs = set()
    curvature_pairs = set()
    accepted = {}
    safe_node_paths = {}

    current_line = graph.currentLine
    terminal = graph.nodes[target_id]
    if current_line in terminal.lineS:
        start_s = graph.nodes["S"].lineS[current_line]
        end_s = terminal.lineS[current_line]
        if end_s > start_s + 1e-9:
            safe_baselines = []
            valid_baselines = []
            start_off_line = (
                graph.lineMetrics[current_line].project(
                    graph.nodes["S"].point)["distance"]
                > PATH_START_SAME_LANE_CHANGE_LATERAL_DISTANCE
            )
            for path, node_path in _same_line_baseline_paths(
                    graph, terminal, dynamic_info):
                lane_change_until = 0.0
                if start_off_line and len(node_path) >= 2:
                    lane_change_until = project_to_polyline(
                        node_path[1], path)["s"]
                margin_intervals = _path_margin_intervals(
                    graph, path, current_line, lane_change_until)
                collision = path_vehicle_intersects(
                    path, polygons,
                    static_info["length"], static_info["width"],
                    dynamic_info.get("longitudinalUncertainty", 0.0),
                    dynamic_info.get("lateralUncertainty", 0.0),
                    PATH_LATERAL_SAFETY_MARGIN,
                    PATH_COLLISION_SAMPLE_SPACING,
                    margin_intervals=margin_intervals,
                )
                if collision:
                    continue
                length = float(np.sum(np.linalg.norm(
                    np.diff(path, axis=0), axis=1)))
                lateral = float(np.mean(np.abs(
                    project_points_to_polyline(path, reference)["d"]
                )))
                score = length + PATH_REFERENCE_WEIGHT * lateral
                safe_baselines.append((score, node_path))

                checked_path = _path_after_history_junction_exit(graph, path)
                maximum = _max_validation_curvature(checked_path)
                limit = (
                    PATH_CURVATURE_TOLERANCE
                    / max(float(static_info["minTurningRadius"]), 1e-6)
                )
                if maximum > limit + 1e-9:
                    continue
                sampled = resample_polyline(
                    path, PATH_OUTPUT_POINT_SPACING)
                scored_path = _path_after_history_junction_exit(graph, sampled)
                scored_curvature = float(np.max(path_curvatures(
                    scored_path, PATH_CURVATURE_WINDOW
                ))) if len(scored_path) > 2 else 0.0
                lane_change_boundaries = ()
                if start_off_line and len(node_path) >= 2:
                    lane_change_boundaries = ((
                        tuple(node_path[0, :2]),
                        tuple(node_path[1, :2]),
                    ),)
                valid_baselines.append((
                    score,
                    PathCandidate(
                        sampled, 0.0, (current_line,),
                        scored_curvature,
                        laneChangeBoundaries=lane_change_boundaries,
                    ),
                ))

            signature = (current_line,)
            if safe_baselines:
                safe_node_paths[signature] = min(
                    safe_baselines, key=lambda item: item[0])[1]
            if valid_baselines:
                accepted[signature] = min(
                    valid_baselines, key=lambda item: item[0])[1]

    baseline_available = bool(accepted)
    for _ in range(PATH_MAX_GRAPH_ITERATIONS):
        paths = _search(
            graph, target_id, collision_pairs, curvature_pairs)
        if not paths:
            return (
                list(accepted.values()),
                tuple(safe_node_paths.values()),
                collision_pairs,
                curvature_pairs,
            )
        valid = []
        changed = False
        for edge_ids, signature in paths:
            edge_invalid = False
            for edge_id in edge_ids:
                edge = graph.edges[edge_id]
                previous_state = edge.state
                _validate_edge(
                    graph, edge, polygons, static_info, dynamic_info)
                if edge.state in (
                        "COLLISION_INVALID", "CURVATURE_INVALID",
                        "JUNCTION_CROSS_INVALID"):
                    edge_invalid = True
                    if previous_state == "UNKNOWN":
                        changed = True
                    break
            if edge_invalid:
                continue

            path = _join_edges(graph, edge_ids)
            margin_intervals = _joined_margin_intervals(graph, edge_ids)
            collision = path_vehicle_intersects(
                path, polygons,
                static_info["length"], static_info["width"],
                dynamic_info.get("longitudinalUncertainty", 0.0),
                dynamic_info.get("lateralUncertainty", 0.0),
                PATH_LATERAL_SAFETY_MARGIN,
                PATH_COLLISION_SAMPLE_SPACING,
                margin_intervals=margin_intervals,
            )
            if collision:
                pair = _invalid_pair(
                    graph, edge_ids, polygons, static_info, dynamic_info,
                    collision=True)
                if pair is not None and pair not in collision_pairs:
                    collision_pairs.add(pair)
                    changed = True
                continue

            if (signature not in safe_node_paths
                    and len(safe_node_paths) < PATH_MAX_CANDIDATES):
                safe_node_paths[signature] = _edge_node_path(graph, edge_ids)

            curvature_edge_ids = edge_ids
            if edge_ids and graph.edges[edge_ids[-1]].kind == "GLOBAL":
                curvature_edge_ids = edge_ids[:-1]
            curvature_path = _join_edges(graph, curvature_edge_ids)
            checked_path = _path_after_history_junction_exit(
                graph, curvature_path)
            maximum = _max_validation_curvature(checked_path)
            limit = (
                PATH_CURVATURE_TOLERANCE
                / max(float(static_info["minTurningRadius"]), 1e-6)
            )
            if maximum > limit + 1e-9:
                pair = _invalid_pair(
                    graph, curvature_edge_ids,
                    polygons, static_info, dynamic_info,
                    collision=False)
                if pair is not None and pair not in curvature_pairs:
                    curvature_pairs.add(pair)
                    changed = True
                continue

            sampled = resample_polyline(path, PATH_OUTPUT_POINT_SPACING)
            sampled_curvature_path = resample_polyline(
                curvature_path, PATH_OUTPUT_POINT_SPACING)
            scored_path = _path_after_history_junction_exit(
                graph, sampled_curvature_path)
            scored_curvature = float(np.max(path_curvatures(
                scored_path, PATH_CURVATURE_WINDOW
            ))) if len(scored_path) > 2 else 0.0
            valid.append(PathCandidate(
                sampled, 0.0, signature, scored_curvature,
                laneChangeBoundaries=_edge_lane_change_boundaries(
                    graph, edge_ids),
            ))

        for candidate in valid:
            if len(accepted) >= PATH_MAX_CANDIDATES:
                break
            accepted.setdefault(candidate.lineSequence, candidate)
        if len(accepted) >= PATH_MAX_CANDIDATES:
            break
        if baseline_available:
            break
        if not changed:
            break

    return (
        list(accepted.values()),
        tuple(safe_node_paths.values()),
        collision_pairs,
        curvature_pairs,
    )


def _search(graph, target_id, collision_pairs, curvature_pairs):
    queue = [(
        0.0, 0.0, 0, "S", None,
        (graph.currentLine,), tuple(), False,
    )]
    serial = 1
    best = {}
    results = {}
    result_limit = PATH_SEARCH_VALIDATION_BATCH_SIZE
    settled_signatures_per_node = {}
    pair_sensitive = bool(collision_pairs or curvature_pairs)
    while queue:
        (cost, _, _, node_id, previous_edge, signature, edge_ids,
         previous_was_lane_change) = heapq.heappop(queue)
        state_key = (
            node_id,
            previous_edge if pair_sensitive else None,
            signature,
            previous_was_lane_change,
        )
        if cost > best.get(state_key, float("inf")) + 1e-9:
            continue
        settled_signatures = settled_signatures_per_node.setdefault(node_id, set())
        if signature not in settled_signatures:
            if len(settled_signatures) >= PATH_MAX_SIGNATURES_PER_NODE:
                continue
            settled_signatures.add(signature)
        if node_id == target_id:
            results.setdefault(signature, (cost, edge_ids))
            if len(results) >= result_limit:
                break
            continue
        for edge_id in graph.adjacency.get(node_id, ()):
            edge = graph.edges[edge_id]
            if edge.state in (
                    "COLLISION_INVALID", "CURVATURE_INVALID",
                    "JUNCTION_CROSS_INVALID"):
                continue
            pair = (previous_edge, edge_id)
            is_lane_change = _is_lane_change_edge(graph, edge)
            if previous_was_lane_change and is_lane_change:
                continue
            if pair in collision_pairs or pair in curvature_pairs:
                continue
            new_signature = signature
            if not new_signature or new_signature[-1] != edge.targetLine:
                new_signature = signature + (edge.targetLine,)
            new_previous_was_lane_change = is_lane_change
            new_cost = cost + edge.cost
            new_key = (
                edge.target,
                edge_id if pair_sensitive else None,
                new_signature,
                new_previous_was_lane_change,
            )
            if new_cost >= best.get(new_key, float("inf")) - 1e-9:
                continue
            best[new_key] = new_cost
            heapq.heappush(queue, (
                new_cost, -graph.nodes[edge.target].progress,
                serial, edge.target, edge_id,
                new_signature, edge_ids + (edge_id,),
                new_previous_was_lane_change,
            ))
            serial += 1
    return [
        (edge_ids, signature)
        for signature, (_, edge_ids) in sorted(
            results.items(), key=lambda item: item[1][0])
    ]

def _edge_node_path(graph, edge_ids):
    if not edge_ids:
        return np.empty((0, 2), dtype=float)
    nodeIds = [graph.edges[edge_ids[0]].source]
    nodeIds.extend(graph.edges[edgeId].target for edgeId in edge_ids)
    return np.asarray([
        graph.nodes[nodeId].point for nodeId in nodeIds
    ], dtype=float)


def _is_lane_change_edge(graph, edge):
    if edge.kind == "GLOBAL":
        return "LC" in graph.nodes[edge.target].roles
    if edge.kind != "CROSS":
        return False
    if edge.isLaneChange is not None:
        return edge.isLaneChange
    source_lines = graph.nodes[edge.source].lineS
    target_point = graph.nodes[edge.target].point
    edge.isLaneChange = bool(source_lines) and min(
        graph.lineMetrics[line_index].project(target_point)["distance"]
        for line_index in source_lines
    ) > PATH_LANE_CHANGE_MIN_LATERAL_DISTANCE
    return edge.isLaneChange


def _edge_lane_change_boundaries(graph, edge_ids):
    boundaries = []
    for edge_id in edge_ids:
        edge = graph.edges[edge_id]
        if edge.kind == "CROSS" and _is_lane_change_edge(graph, edge):
            boundaries.append((
                tuple(graph.nodes[edge.source].point[:2]),
                tuple(graph.nodes[edge.target].point[:2]),
            ))
        elif edge.kind == "GLOBAL" and _is_lane_change_edge(graph, edge):
            boundaries.append((
                tuple(graph.nodes["S"].point[:2]),
                tuple(graph.nodes[edge.target].point[:2]),
            ))
        elif (edge.source == "S"
              and edge.kind in ("SAME", "CONTINUATION")
              and graph.lineMetrics[edge.targetLine].project(
                  graph.nodes["S"].point)["distance"]
              > PATH_START_SAME_LANE_CHANGE_LATERAL_DISTANCE):
            boundaries.append((
                tuple(graph.nodes["S"].point[:2]),
                tuple(graph.nodes[edge.target].point[:2]),
            ))
    return tuple(boundaries)




def _validate_edge(graph, edge, polygons, static_info, dynamic_info):
    if edge.state != "UNKNOWN":
        return
    if edge.kind == "SAME" and not polygons:
        edge.state = "VALID"
        return
    cross_s = None
    if edge.kind == "CROSS":
        projections = graph.crossMetric.project_many(np.vstack((
            graph.nodes[edge.source].point,
            graph.nodes[edge.target].point,
        )))
        start_s, end_s = map(float, projections["s"])
        if end_s <= start_s + 1e-6:
            edge.state = "CURVATURE_INVALID"
            return
        cross_s = (start_s, end_s)
    _materialize_edge(graph, edge, dynamic_info, cross_s)
    if edge.kind == "CROSS" and _cross_edge_spans_junction(graph, edge):
        edge.state = "JUNCTION_CROSS_INVALID"
        return
    if path_vehicle_intersects(
            edge.geometry, polygons,
            static_info["length"], static_info["width"],
            dynamic_info.get("longitudinalUncertainty", 0.0),
            dynamic_info.get("lateralUncertainty", 0.0),
            PATH_LATERAL_SAFETY_MARGIN,
            PATH_COLLISION_SAMPLE_SPACING,
            margin_intervals=_edge_margin_intervals(graph, edge)):
        edge.state = "COLLISION_INVALID"
        return
    if edge.kind in ("SAME", "GLOBAL"):
        edge.state = "VALID"
        return
    maximum = _max_validation_curvature(edge.geometry)
    edge.maxCurvature = maximum
    limit = (
        PATH_CURVATURE_TOLERANCE
        / max(float(static_info["minTurningRadius"]), 1e-6)
    )
    edge.state = (
        "VALID" if maximum <= limit + 1e-9
        else "CURVATURE_INVALID"
    )


def _cross_edge_spans_junction(graph, edge):
    if edge.sourceLine is None:
        return False
    source_intervals = graph.junctionIntervals[edge.sourceLine]
    target_intervals = graph.junctionIntervals[edge.targetLine]
    if not source_intervals or not target_intervals:
        return False
    source = graph.nodes[edge.source]
    target = graph.nodes[edge.target]
    source_metric = graph.lineMetrics[edge.sourceLine]
    target_metric = graph.lineMetrics[edge.targetLine]
    source_s = source.lineS.get(edge.sourceLine)
    if source_s is None:
        source_s = source_metric.project(source.point)["s"]
    target_s = target.lineS.get(edge.targetLine)
    if target_s is None:
        target_s = target_metric.project(target.point)["s"]
    for source_start_s, source_end_s in source_intervals:
        if source_s > source_start_s + 1e-2:
            continue
        source_bounds, _ = source_metric.values_at((source_start_s, source_end_s))
        source_ref_s = graph.referenceMetric.project_many(source_bounds)["s"]
        for target_start_s, target_end_s in target_intervals:
            if target_s < target_end_s - 1e-2:
                continue
            target_bounds, _ = target_metric.values_at((target_start_s, target_end_s))
            target_ref_s = graph.referenceMetric.project_many(target_bounds)["s"]
            if (min(source_ref_s[1], target_ref_s[1])
                    > max(source_ref_s[0], target_ref_s[0]) + 1e-6):
                return True
    return False


def _materialize_edge(graph, edge, dynamic_info=None, cross_s=None):
    if edge.geometry is not None:
        return edge.geometry
    source, target = graph.nodes[edge.source], graph.nodes[edge.target]
    if edge.kind == "SAME":
        edge.geometry = graph.lineMetrics[edge.targetLine].slice(
            source.lineS[edge.targetLine],
            target.lineS[edge.targetLine],
        )
    else:
        source_heading = (
            float((dynamic_info or {}).get("heading", 0.0))
            if edge.source == "S"
            else source.headings[edge.sourceLine]
        )
        if edge.kind == "CROSS":
            metric = graph.crossMetric
            if cross_s is None:
                projections = metric.project_many(np.vstack((
                    source.point, target.point,
                )))
                cross_s = tuple(map(float, projections["s"]))
            start_s, end_s = cross_s
        else:
            metric = graph.referenceMetric
            start_s, end_s = source.referenceS, target.referenceS
        edge.geometry = metric.frenet_hermite_connector(
            source.point, source_heading,
            start_s,
            target.point, target.headings[edge.targetLine],
            end_s,
            PATH_CURVE_SAMPLE_SPACING,
        )
    return edge.geometry


def _join_edges(graph, edge_ids):
    path = graph.nodes["S"].point.reshape(1, 2)
    for edge_id in edge_ids:
        edge = graph.edges[edge_id]
        path = append_polyline(path, _materialize_edge(graph, edge))
    return clean_xy(path)


def _path_after_history_junction_exit(graph, path):
    "历史虚拟车道匹配时，只豁免实际位置到旧出口的曲率。"
    exit_point = graph.historyJunctionExit
    if exit_point is None or len(path) < 2:
        return path
    projection = project_to_polyline(exit_point, path)
    if projection['distance'] > 1e-2:
        return path
    total = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    return slice_polyline(path, projection['s'], total)


def _invalid_pair(
        graph, edge_ids, polygons, static_info, dynamic_info, collision):
    for previous, current in zip(edge_ids[:-1], edge_ids[1:]):
        if (not collision and graph.historyJunctionExit is not None
                and graph.edges[previous].source == 'S'
                and np.linalg.norm(
                    graph.nodes[graph.edges[previous].target].point
                    - graph.historyJunctionExit) <= 1e-2):
            continue
        joined = append_polyline(
            graph.edges[previous].geometry,
            graph.edges[current].geometry,
        )
        if collision:
            invalid = path_vehicle_intersects(
                joined, polygons,
                static_info["length"], static_info["width"],
                dynamic_info.get("longitudinalUncertainty", 0.0),
                dynamic_info.get("lateralUncertainty", 0.0),
                PATH_LATERAL_SAFETY_MARGIN,
                PATH_COLLISION_SAMPLE_SPACING,
                margin_intervals=_joined_margin_intervals(
                    graph, (previous, current)),
            )
        else:
            maximum = _max_validation_curvature(joined)
            invalid = maximum > (
                PATH_CURVATURE_TOLERANCE
                / max(float(static_info["minTurningRadius"]), 1e-6)
            ) + 1e-9
        if invalid:
            return previous, current
    return None


def _frenet_fallback(
        current, target, reference, polygons, static_info, dynamic_info,
        terminal_reason):
    path = frenet_connector(
        current, target, reference, PATH_OUTPUT_POINT_SPACING)
    stop_s = first_polygon_stop_s(
        path, polygons,
        static_info["length"],
        0.0,
        PATH_STATIC_STOP_DISTANCE,
        PATH_CURVE_SAMPLE_SPACING,
    )
    stop = terminal_reason == "REVERSE_POINT"
    reason = terminal_reason
    if stop_s is not None:
        path = truncate_polyline(path, stop_s)
        stop = True
        reason = "STATIC_OBSTACLE_STOP"
    maximum = float(np.max(path_curvatures(
        path, PATH_CURVATURE_WINDOW))) if len(path) > 2 else 0.0
    return PathCandidate(
        resample_polyline(path, PATH_OUTPUT_POINT_SPACING),
        0.0, ("FRENET",), maximum, stop, reason,
        True, "FRENET_FALLBACK",
    )
