# -*- coding: utf-8 -*-
"""Ray casting and BVH picking for viewer overlay objects.

Pure numpy implementation of the 3D pick pipeline: build pick
primitives (AABB / sphere / capsule) per overlay object, organise them
in a bounding volume hierarchy, and intersect screen rays against it.
No Qt or QGIS dependency — fully unit-testable.
"""

import math

import numpy as np

from .box_geometry import DEFAULT_PICK_RADIUS, box_bounds
from .models import PickNode, PickPrimitive

#: Maximum number of objects per BVH leaf before the node is split.
BVH_LEAF_SIZE = 24


def capsule_pick_primitive(start, end, radius, kind='capsule'):
    """Capsule primitive with a precomputed conservative AABB."""
    radius = max(float(radius), 0.0001)
    return PickPrimitive(
        kind=kind,
        start=start,
        end=end,
        radius=radius,
        aabb_min=(
            min(start[0], end[0]) - radius,
            min(start[1], end[1]) - radius,
            min(start[2], end[2]) - radius,
        ),
        aabb_max=(
            max(start[0], end[0]) + radius,
            max(start[1], end[1]) + radius,
            max(start[2], end[2]) + radius,
        ),
    )


def build_pick_primitives(box, line_pick_radius=DEFAULT_PICK_RADIUS,
                          point_pick_radius=DEFAULT_PICK_RADIUS):
    """Pick primitives for an overlay dict, depending on its ``kind``."""
    kind = box.get('kind', 'box')
    if kind == 'point':
        center = (float(box['cx']), float(box['cy']), float(box['z']))
        radius = float(box.get('pick_radius', point_pick_radius))
        return (
            PickPrimitive(
                kind='sphere',
                center=center,
                radius=radius,
                aabb_min=(center[0] - radius, center[1] - radius, center[2] - radius),
                aabb_max=(center[0] + radius, center[1] + radius, center[2] + radius),
            ),
        )

    if kind == 'line':
        primitives = []
        points = box.get('points') or ()
        radius = float(box.get('pick_radius', line_pick_radius))
        for index in range(1, len(points)):
            start = tuple(float(v) for v in points[index - 1])
            end = tuple(float(v) for v in points[index])
            primitives.append(capsule_pick_primitive(start, end, radius, kind='capsule'))
        return tuple(primitives)

    if kind == 'cylinder':
        start = tuple(float(v) for v in (box.get('start') or (0.0, 0.0, 0.0)))
        end = tuple(float(v) for v in (box.get('end') or (0.0, 0.0, 0.0)))
        radius = float(box.get('radius', 0.0))
        return (capsule_pick_primitive(start, end, radius, kind='capsule'),)

    mins, maxs = box_bounds(box)
    return (
        PickPrimitive(
            kind='aabb',
            aabb_min=mins,
            aabb_max=maxs,
        ),
    )


def bounds_for_pick_primitives(primitives):
    """Combined AABB across pick primitives as two float tuples."""
    if not primitives:
        zero = (0.0, 0.0, 0.0)
        return zero, zero
    mins = np.asarray([primitive.aabb_min for primitive in primitives], dtype=np.float64)
    maxs = np.asarray([primitive.aabb_max for primitive in primitives], dtype=np.float64)
    min_values = mins.min(axis=0)
    max_values = maxs.max(axis=0)
    return (
        (float(min_values[0]), float(min_values[1]), float(min_values[2])),
        (float(max_values[0]), float(max_values[1]), float(max_values[2])),
    )


def build_pick_index(objects, leaf_size=BVH_LEAF_SIZE):
    """Root BVH node over overlay objects, or ``None`` when empty."""
    if not objects:
        return None
    object_indices = tuple(obj.index for obj in objects)
    return build_pick_node(objects, object_indices, leaf_size)


def build_pick_node(objects, object_indices, leaf_size=BVH_LEAF_SIZE):
    """Recursively build a BVH node by splitting along the widest axis."""
    if not object_indices:
        return None

    mins = np.asarray([objects[index].bounds_world[0] for index in object_indices], dtype=np.float64)
    maxs = np.asarray([objects[index].bounds_world[1] for index in object_indices], dtype=np.float64)
    min_values = mins.min(axis=0)
    max_values = maxs.max(axis=0)
    bounds_world = (
        (float(min_values[0]), float(min_values[1]), float(min_values[2])),
        (float(max_values[0]), float(max_values[1]), float(max_values[2])),
    )

    if len(object_indices) <= leaf_size:
        return PickNode(bounds_world=bounds_world, object_indices=tuple(object_indices))

    centers = (mins + maxs) / 2.0
    axis = int(np.argmax(max_values - min_values))
    sorted_indices = tuple(
        index for _center, index in sorted(
            zip(centers[:, axis], object_indices),
            key=lambda item: item[0],
        )
    )
    mid = len(sorted_indices) // 2
    left = build_pick_node(objects, sorted_indices[:mid], leaf_size)
    right = build_pick_node(objects, sorted_indices[mid:], leaf_size)
    return PickNode(bounds_world=bounds_world, left=left, right=right)


def query_pick_index(node, ray_origin, ray_direction):
    """Indices of all objects whose BVH leaf is hit by the ray."""
    if node is None:
        return ()
    if ray_aabb_hit(ray_origin, ray_direction, node.bounds_world[0], node.bounds_world[1]) is None:
        return ()
    if node.left is None and node.right is None:
        return node.object_indices
    return (query_pick_index(node.left, ray_origin, ray_direction)
            + query_pick_index(node.right, ray_origin, ray_direction))


def object_hit_depth(obj, ray_origin, ray_direction):
    """Closest ray hit depth across an object's pick primitives, or ``None``."""
    best = None
    for primitive in obj.pick_primitives:
        hit = primitive_hit_depth(primitive, ray_origin, ray_direction)
        if hit is not None and (best is None or hit < best):
            best = hit
    return best


def screen_space_fallback_hit(objects, screen_distance_func, threshold):
    """Closest object within a screen-space pick radius.

    This is used after precise ray casting misses.  The distance function is
    supplied by the viewer because projection needs the current Qt MVP matrix.
    """
    best = None
    threshold = float(threshold)
    for obj in objects:
        screen_dist = screen_distance_func(obj)
        if screen_dist is None:
            continue
        screen_dist = float(screen_dist)
        if screen_dist > threshold:
            continue
        if best is None or screen_dist < best[2]:
            best = (obj.index, obj.feature_id, screen_dist)
    return best


def primitive_hit_depth(primitive, ray_origin, ray_direction):
    """Ray hit depth for a single pick primitive, or ``None`` on miss."""
    if primitive.kind == 'aabb':
        return ray_aabb_hit(ray_origin, ray_direction, primitive.aabb_min, primitive.aabb_max)
    if primitive.kind == 'sphere':
        return ray_sphere_hit(ray_origin, ray_direction, primitive.center, primitive.radius)
    if primitive.kind == 'capsule':
        return ray_capsule_hit(ray_origin, ray_direction, primitive.start, primitive.end, primitive.radius)
    return None


def ray_aabb_hit(ray_origin, ray_direction, mins, maxs):
    """Slab-method ray/AABB intersection; entry depth or ``None`` on miss."""
    mins = np.asarray(mins, dtype=np.float64)
    maxs = np.asarray(maxs, dtype=np.float64)
    tmin = -np.inf
    tmax = np.inf
    for axis in range(3):
        direction = float(ray_direction[axis])
        if abs(direction) <= 1e-12:
            if ray_origin[axis] < mins[axis] or ray_origin[axis] > maxs[axis]:
                return None
            continue
        inv = 1.0 / direction
        t0 = (mins[axis] - ray_origin[axis]) * inv
        t1 = (maxs[axis] - ray_origin[axis]) * inv
        if t0 > t1:
            t0, t1 = t1, t0
        tmin = max(tmin, t0)
        tmax = min(tmax, t1)
        if tmax < tmin:
            return None
    if tmax < 0:
        return None
    return max(0.0, float(tmin))


def ray_sphere_hit(ray_origin, ray_direction, center, radius):
    """Ray/sphere intersection; entry depth or ``None`` on miss."""
    center = np.asarray(center, dtype=np.float64)
    oc = ray_origin - center
    b = float(np.dot(oc, ray_direction))
    c = float(np.dot(oc, oc) - radius * radius)
    disc = b * b - c
    if disc < 0:
        return None
    root = math.sqrt(disc)
    t0 = -b - root
    t1 = -b + root
    if t1 < 0:
        return None
    return max(0.0, t0)


def ray_capsule_hit(ray_origin, ray_direction, start, end, radius):
    """Ray/capsule intersection via closest point between ray and segment."""
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    seg = end - start
    w0 = ray_origin - start
    a = float(np.dot(ray_direction, ray_direction))
    b = float(np.dot(ray_direction, seg))
    c = float(np.dot(seg, seg))
    d = float(np.dot(ray_direction, w0))
    e = float(np.dot(seg, w0))
    denom = a * c - b * b

    if c <= 1e-12:
        return ray_sphere_hit(ray_origin, ray_direction, start, radius)

    if abs(denom) <= 1e-12:
        t_seg = min(max(e / c, 0.0), 1.0)
        s_ray = max(0.0, -d / a) if a > 1e-12 else 0.0
    else:
        s_ray = (b * e - c * d) / denom
        t_seg = (a * e - b * d) / denom
        if s_ray < 0.0:
            s_ray = 0.0
            t_seg = min(max(e / c, 0.0), 1.0)
        else:
            t_seg = min(max(t_seg, 0.0), 1.0)
            s_ray = max(0.0, (b * t_seg - d) / a) if a > 1e-12 else 0.0

    closest_ray = ray_origin + ray_direction * s_ray
    closest_seg = start + seg * t_seg
    if float(np.linalg.norm(closest_ray - closest_seg)) > radius:
        return None
    return float(s_ray)
