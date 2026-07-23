# -*- coding: utf-8 -*-
"""Pure geometry helpers for viewer overlay objects.

Builds wireframe edge lists, bounds and focus targets for the box-like
overlay dicts the viewer works with (``kind`` in ``box`` / ``cylinder``
/ ``line`` / ``point``).  No Qt or QGIS dependency — everything here is
plain numpy and unit-testable without a running viewer.
"""

import math

import numpy as np

#: Fallback pick radius for point and line overlays (world units).
DEFAULT_PICK_RADIUS = 0.35

#: Number of ring segments used to outline a cylinder wireframe.
CYLINDER_SIDE_COUNT = 16

_EMPTY_POSITIONS = np.empty((0, 3), dtype=np.float32)


def polyline_to_line_segments(points):
    """Expand a polyline into a flat (2n, 3) array of segment endpoint pairs."""
    if points is None or len(points) < 2:
        return _EMPTY_POSITIONS
    segments = []
    for index in range(1, len(points)):
        segments.append(np.asarray((points[index - 1], points[index]), dtype=np.float32))
    if not segments:
        return _EMPTY_POSITIONS
    return np.vstack(segments)


def positions_bounds(positions):
    """Axis-aligned bounds of a position array as two float tuples."""
    if positions is None or len(positions) == 0:
        zero = (0.0, 0.0, 0.0)
        return zero, zero
    arr = np.asarray(positions, dtype=np.float32)
    mins = arr.min(axis=0)
    maxs = arr.max(axis=0)
    return (
        (float(mins[0]), float(mins[1]), float(mins[2])),
        (float(maxs[0]), float(maxs[1]), float(maxs[2])),
    )


def bounds_for_xyz(xyz):
    """Min/max corner arrays of a point array, or ``None`` when empty."""
    if xyz is None or len(xyz) == 0:
        return None
    xyz = np.asarray(xyz, dtype=np.float32)
    return xyz.min(axis=0), xyz.max(axis=0)


def box_bounds(box):
    """Axis-aligned bounds of an upright box dict."""
    hw = float(box['width']) / 2.0
    hd = float(box.get('depth', box['width'])) / 2.0
    cx = float(box['cx'])
    cy = float(box['cy'])
    z0 = float(box['min_z'])
    z1 = float(box['max_z'])
    return (
        (cx - hw, cy - hd, min(z0, z1)),
        (cx + hw, cy + hd, max(z0, z1)),
    )


def compute_box_edges(box):
    """Wireframe edges (12 segments, 24 vertices) of an upright box dict."""
    hw = box['width'] / 2.0
    hd = box['depth'] / 2.0
    cx, cy = box['cx'], box['cy']
    z0, z1 = box['min_z'], box['max_z']

    c = np.array([
        [cx - hw, cy - hd, z0], [cx + hw, cy - hd, z0],
        [cx + hw, cy + hd, z0], [cx - hw, cy + hd, z0],
        [cx - hw, cy - hd, z1], [cx + hw, cy - hd, z1],
        [cx + hw, cy + hd, z1], [cx - hw, cy + hd, z1],
    ], dtype=np.float32)

    return np.array([
        c[0], c[1], c[1], c[2], c[2], c[3], c[3], c[0],
        c[4], c[5], c[5], c[6], c[6], c[7], c[7], c[4],
        c[0], c[4], c[1], c[5], c[2], c[6], c[3], c[7],
    ], dtype=np.float32)


def compute_cylinder_edges(box, side_count=CYLINDER_SIDE_COUNT):
    """Wireframe edges of a cylinder dict (two rings plus mantle lines).

    Returns an empty array for degenerate cylinders (zero-length axis).
    """
    start = np.asarray(box.get('start') or (0.0, 0.0, 0.0), dtype=np.float32)
    end = np.asarray(box.get('end') or (0.0, 0.0, 0.0), dtype=np.float32)
    axis = end - start
    axis_length = float(np.linalg.norm(axis))
    if axis_length <= 1e-9:
        return _EMPTY_POSITIONS

    axis = axis / axis_length
    radius = max(float(box.get('radius', 0.0)), 0.0001)
    up = np.array((0.0, 0.0, 1.0), dtype=np.float32)
    if abs(float(np.dot(axis, up))) > 0.9:
        up = np.array((1.0, 0.0, 0.0), dtype=np.float32)

    normal_a = np.cross(axis, up)
    normal_a_length = float(np.linalg.norm(normal_a))
    if normal_a_length <= 1e-9:
        return _EMPTY_POSITIONS
    normal_a = normal_a / normal_a_length
    normal_b = np.cross(axis, normal_a)
    normal_b = normal_b / max(float(np.linalg.norm(normal_b)), 1e-9)

    start_ring = []
    end_ring = []
    for index in range(side_count):
        angle = (2.0 * math.pi * index) / float(side_count)
        offset = normal_a * (math.cos(angle) * radius) + normal_b * (math.sin(angle) * radius)
        start_ring.append(start + offset)
        end_ring.append(end + offset)

    edges = []
    mantle_step = max(1, side_count // 4)
    for index in range(side_count):
        next_index = (index + 1) % side_count
        edges.extend((start_ring[index], start_ring[next_index]))
        edges.extend((end_ring[index], end_ring[next_index]))
        if index % mantle_step == 0:
            edges.extend((start_ring[index], end_ring[index]))
    return np.asarray(edges, dtype=np.float32)


def cylinder_midpoint(box):
    """Midpoint between cylinder start and end as a float tuple."""
    start = box.get('start') or (0.0, 0.0, 0.0)
    end = box.get('end') or (0.0, 0.0, 0.0)
    return (
        (float(start[0]) + float(end[0])) / 2.0,
        (float(start[1]) + float(end[1])) / 2.0,
        (float(start[2]) + float(end[2])) / 2.0,
    )


def cylinder_radius_direction(box):
    """Unit vector pointing from the cylinder axis towards the radius handle.

    Returns ``None`` for degenerate cylinders.
    """
    start = np.asarray(box.get('start') or (0.0, 0.0, 0.0), dtype=np.float64)
    end = np.asarray(box.get('end') or (0.0, 0.0, 0.0), dtype=np.float64)
    axis = end - start
    axis_length = float(np.linalg.norm(axis))
    if axis_length <= 1e-10:
        return None
    axis = axis / axis_length

    forward = np.asarray((0.0, 0.0, -1.0), dtype=np.float64)
    radius_direction = np.cross(axis, forward)
    if float(np.linalg.norm(radius_direction)) <= 1e-10:
        radius_direction = np.cross(axis, np.asarray((0.0, 0.0, 1.0), dtype=np.float64))
    if float(np.linalg.norm(radius_direction)) <= 1e-10:
        radius_direction = np.cross(axis, np.asarray((1.0, 0.0, 0.0), dtype=np.float64))

    length = float(np.linalg.norm(radius_direction))
    if length <= 1e-10:
        return None
    return tuple(radius_direction / length)


def cylinder_radius_handle_position(box):
    """World position of the radius drag handle, or ``None`` if degenerate."""
    radius_direction = cylinder_radius_direction(box)
    if radius_direction is None:
        return None
    midpoint = cylinder_midpoint(box)
    radius = max(float(box.get('radius', 0.0)), 0.0001)
    return (
        midpoint[0] + radius_direction[0] * radius,
        midpoint[1] + radius_direction[1] * radius,
        midpoint[2] + radius_direction[2] * radius,
    )


def box_focus_target(box, point_pick_radius=DEFAULT_PICK_RADIUS):
    """(center, radius) the camera should focus on for any overlay kind."""
    kind = box.get('kind', 'box')
    if kind == 'point':
        point = (float(box['cx']), float(box['cy']), float(box['z']))
        return point, float(box.get('pick_radius', point_pick_radius))
    if kind == 'cylinder':
        start = np.asarray(box.get('start') or (0.0, 0.0, 0.0), dtype=np.float64)
        end = np.asarray(box.get('end') or (0.0, 0.0, 0.0), dtype=np.float64)
        midpoint = tuple(float(value) for value in ((start + end) / 2.0))
        axis_radius = float(np.linalg.norm(end - start)) / 2.0
        return midpoint, max(axis_radius, float(box.get('radius', 0.0)), 0.05)
    if kind == 'line':
        points = box.get('points') or ()
        if points:
            bounds = positions_bounds(np.asarray(points, dtype=np.float64))
            return bounds_focus_target(bounds)
    return bounds_focus_target(box_bounds(box))


def bounds_focus_target(bounds):
    """(center, radius) focus target for an axis-aligned bounds pair."""
    mins = np.asarray(bounds[0], dtype=np.float64)
    maxs = np.asarray(bounds[1], dtype=np.float64)
    center = (mins + maxs) / 2.0
    radius = float(np.linalg.norm(maxs - mins)) / 2.0
    return tuple(float(value) for value in center), max(radius, 0.05)


def collect_box_outline_points(boxes):
    """Representative outline points across overlay dicts of any kind.

    Used for camera fitting and bounds computation; returns ``None``
    when no box yields points.
    """
    points = []
    for box in boxes:
        if box.get('kind') == 'line':
            points.extend(box.get('points') or ())
        elif box.get('kind') == 'cylinder':
            points.extend(compute_cylinder_edges(box)[::2])
        elif box.get('kind') == 'point':
            points.append((box['cx'], box['cy'], box['z']))
        else:
            points.extend(compute_box_edges(box)[::2])
    if not points:
        return None
    return np.asarray(points, dtype=np.float32)


def bounds_for_boxes(boxes):
    """Axis-aligned bounds across overlay dicts, or ``None`` when empty."""
    points = collect_box_outline_points(boxes)
    if points is None:
        return None
    return bounds_for_xyz(points)


def build_batched_line_positions(lines):
    """Concatenate the segment arrays of all line overlays for batch drawing."""
    if not lines:
        return _EMPTY_POSITIONS
    segments = []
    for line in lines:
        points = line.get('points')
        if points is None or len(points) < 2:
            continue
        polyline_segments = polyline_to_line_segments(points)
        if len(polyline_segments) > 0:
            segments.append(polyline_segments)
    if not segments:
        return _EMPTY_POSITIONS
    return np.vstack(segments)


def build_batched_box_positions(boxes):
    """Concatenate the wireframe edges of all box overlays for batch drawing."""
    if not boxes:
        return _EMPTY_POSITIONS
    segments = []
    for box in boxes:
        edges = compute_box_edges(box)
        if len(edges) > 0:
            segments.append(edges)
    if not segments:
        return _EMPTY_POSITIONS
    return np.vstack(segments)


def build_batched_cylinder_positions(cylinders):
    """Concatenate the wireframe edges of all cylinder overlays for batch drawing."""
    if not cylinders:
        return _EMPTY_POSITIONS
    segments = []
    for cylinder in cylinders:
        edges = compute_cylinder_edges(cylinder)
        if len(edges) > 0:
            segments.append(edges)
    if not segments:
        return _EMPTY_POSITIONS
    return np.vstack(segments)


def build_batched_point_positions(points):
    """Positions array of all point overlays for batch drawing."""
    if not points:
        return _EMPTY_POSITIONS
    return np.asarray(
        [(point['cx'], point['cy'], point['z']) for point in points],
        dtype=np.float32,
    )
