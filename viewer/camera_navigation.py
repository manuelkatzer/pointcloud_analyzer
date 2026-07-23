# -*- coding: utf-8 -*-
"""Camera navigation math for the 3D point cloud viewer."""

import math


DEFAULT_MINIMUM_CAMERA_DISTANCE = 0.001
WHEEL_ZOOM_BASE = 0.999
ORBIT_DEGREES_PER_PIXEL = 0.35
MIN_ORBIT_ELEVATION = -89.0
MAX_ORBIT_ELEVATION = 89.0


def camera_distance_for_extent(
    width,
    height,
    viewport_width,
    viewport_height,
    fov_degrees,
    padding=1.0,
    minimum_distance=DEFAULT_MINIMUM_CAMERA_DISTANCE,
):
    viewport_width = max(float(viewport_width), 1.0)
    viewport_height = max(float(viewport_height), 1.0)
    aspect = viewport_width / viewport_height
    fov_rad = math.radians(max(float(fov_degrees), 1.0) / 2.0)
    tan_half_fov = max(math.tan(fov_rad), 1e-9)

    safe_width = max(float(width), 0.0)
    safe_height = max(float(height), 0.0)
    distance_x = (safe_width / 2.0) / tan_half_fov
    distance_y = ((safe_height * aspect) / 2.0) / tan_half_fov
    distance = max(distance_x, distance_y) * max(float(padding), 0.0)
    return max(float(distance), float(minimum_distance))


def wheel_zoom_distance(
    current_distance,
    wheel_delta,
    minimum_distance=DEFAULT_MINIMUM_CAMERA_DISTANCE,
):
    current_distance = float(current_distance)
    if current_distance <= 0.0:
        return float(minimum_distance)
    factor = WHEEL_ZOOM_BASE ** float(wheel_delta)
    return max(current_distance * factor, float(minimum_distance))


def zoom_center_for_anchor(center, anchor, old_distance, new_distance):
    old_distance = float(old_distance)
    if old_distance <= 0.0:
        return tuple(float(value) for value in center)
    ratio = float(new_distance) / old_distance
    return tuple(
        float(anchor[index]) + (float(center[index]) - float(anchor[index])) * ratio
        for index in range(3)
    )


def orbit_angles_for_drag(
    azimuth,
    elevation,
    delta_x,
    delta_y,
    degrees_per_pixel=ORBIT_DEGREES_PER_PIXEL,
):
    new_azimuth = float(azimuth) - float(delta_x) * float(degrees_per_pixel)
    new_elevation = float(elevation) + float(delta_y) * float(degrees_per_pixel)
    return (
        new_azimuth,
        min(max(new_elevation, MIN_ORBIT_ELEVATION), MAX_ORBIT_ELEVATION),
    )


def pan_center_for_drag(
    center,
    camera_right,
    camera_up,
    delta_x,
    delta_y,
    distance,
    fov_degrees,
    viewport_height,
):
    viewport_height = max(float(viewport_height), 1.0)
    fov_rad = math.radians(max(float(fov_degrees), 1.0) / 2.0)
    units_per_pixel = 2.0 * max(float(distance), 0.0) * math.tan(fov_rad) / viewport_height
    right_units = float(delta_x) * units_per_pixel
    up_units = float(delta_y) * units_per_pixel
    return tuple(
        float(center[index])
        - float(camera_right[index]) * right_units
        + float(camera_up[index]) * up_units
        for index in range(3)
    )


def depth_anchored_pivot(
    center,
    forward,
    hit,
    distance,
    minimum_distance=DEFAULT_MINIMUM_CAMERA_DISTANCE,
):
    """Move the look-at center along the view axis to the depth of ``hit``.

    The camera distance is compensated by the same amount, so the eye
    position and view direction - and therefore the rendered image - stay
    exactly unchanged. Afterwards orbit, pan and zoom pivot at the depth
    of the structure the cursor points at instead of wherever the center
    happened to be ("auto depth pivot", as in CloudCompare/Potree).

    Returns ``(new_center, new_distance)`` or ``None`` when the hit lies
    behind the camera or the shift is negligible.
    """
    depth_shift = sum(
        (float(hit[index]) - float(center[index])) * float(forward[index])
        for index in range(3)
    )
    if abs(depth_shift) < 1e-9:
        return None
    new_distance = float(distance) + depth_shift
    if new_distance < float(minimum_distance):
        return None
    new_center = tuple(
        float(center[index]) + float(forward[index]) * depth_shift
        for index in range(3)
    )
    return new_center, new_distance


def focus_distance_for_radius(
    radius,
    fov_degrees,
    padding=1.4,
    minimum_distance=DEFAULT_MINIMUM_CAMERA_DISTANCE,
):
    fov_rad = math.radians(max(float(fov_degrees), 1.0) / 2.0)
    distance = max(float(radius), 0.0) / max(math.tan(fov_rad), 1e-9)
    return max(distance * max(float(padding), 0.0), float(minimum_distance))
