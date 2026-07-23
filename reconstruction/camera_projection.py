# -*- coding: utf-8 -*-
"""Shared equirectangular panorama camera projection math.

Single source of truth for the camera model used by both the 3D box
reconstruction (:mod:`reconstruction.bbox3d`) and the panorama exports
(:mod:`export.panorama`).  Both packages previously carried identical
copies of these functions.

All functions are duck-typed over a *camera reference* object that
provides the attributes ``roll``, ``pitch``, ``heading`` (degrees) and
``projected_x``, ``projected_y``, ``projected_z`` (world coordinates).
Both ``reconstruction.bbox3d.CameraReference`` and
``export.panorama.PanoramaReference`` satisfy this contract.

Conventions
-----------
* Azimuth 0 looks along the camera's +y axis; positive azimuth turns
  clockwise (atan2(x, y)).
* Elevation 0 is the horizon; positive elevation looks up.
* Panorama pixels follow the equirectangular mapping: x wraps around
  the full 360 degrees, y spans -90..+90 degrees top to bottom.
"""

from __future__ import annotations

import csv
import math


def project_to_angles(world_point, camera):
    """Project a world point into camera-relative (azimuth, elevation).

    Returns ``None`` when the point coincides with the camera position
    (the direction is undefined there).
    """
    dx = world_point[0] - camera.projected_x
    dy = world_point[1] - camera.projected_y
    dz = world_point[2] - camera.projected_z

    heading_rad = math.radians(camera.heading)
    pitch_rad = math.radians(camera.pitch)
    roll_rad = math.radians(camera.roll)

    cos_h = math.cos(heading_rad)
    sin_h = math.sin(heading_rad)
    cos_p = math.cos(pitch_rad)
    sin_p = math.sin(pitch_rad)
    cos_r = math.cos(roll_rad)
    sin_r = math.sin(roll_rad)

    hx = cos_h * dx - sin_h * dy
    hy = sin_h * dx + cos_h * dy
    hz = dz

    px = hx
    py = cos_p * hy - sin_p * hz
    pz = sin_p * hy + cos_p * hz

    x_cam = cos_r * px + sin_r * pz
    y_cam = py
    z_cam = -sin_r * px + cos_r * pz

    dist = math.sqrt(x_cam * x_cam + y_cam * y_cam)
    if dist < 1e-10:
        return None

    return math.atan2(x_cam, y_cam), math.atan2(z_cam, dist)


def angles_to_world_ray(camera, azimuth: float, elevation: float):
    """Invert :func:`project_to_angles`: angles to a world-space ray.

    Returns ``(origin, direction)`` where ``origin`` is the camera
    position and ``direction`` is a unit vector.
    """
    cos_e = math.cos(elevation)
    x_cam = math.sin(azimuth) * cos_e
    y_cam = math.cos(azimuth) * cos_e
    z_cam = math.sin(elevation)

    heading_rad = math.radians(camera.heading)
    pitch_rad = math.radians(camera.pitch)
    roll_rad = math.radians(camera.roll)

    cos_h = math.cos(heading_rad)
    sin_h = math.sin(heading_rad)
    cos_p = math.cos(pitch_rad)
    sin_p = math.sin(pitch_rad)
    cos_r = math.cos(roll_rad)
    sin_r = math.sin(roll_rad)

    px = cos_r * x_cam - sin_r * z_cam
    py = y_cam
    pz = sin_r * x_cam + cos_r * z_cam

    hx = px
    hy = cos_p * py + sin_p * pz
    hz = -sin_p * py + cos_p * pz

    dx = cos_h * hx + sin_h * hy
    dy = -sin_h * hx + cos_h * hy
    dz = hz

    length = math.sqrt(dx * dx + dy * dy + dz * dz)
    if length <= 1e-12:
        direction = (0.0, 0.0, 0.0)
    else:
        direction = (dx / length, dy / length, dz / length)
    origin = (float(camera.projected_x), float(camera.projected_y), float(camera.projected_z))
    return origin, direction


def angles_to_panorama_pixel(azimuth: float, elevation: float, image_width: int, image_height: int):
    """Map (azimuth, elevation) to equirectangular pixel coordinates."""
    x_value = (azimuth / (2.0 * math.pi) + 0.5) * float(image_width)
    x_value = math.fmod(x_value, float(image_width))
    if x_value < 0.0:
        x_value += float(image_width)
    y_value = (0.5 - elevation / math.pi) * float(image_height)
    y_value = max(0.0, min(float(image_height), y_value))
    return x_value, y_value


def pixel_to_angles(x_value: float, y_value: float, image_width: int, image_height: int):
    """Map equirectangular pixel coordinates to (azimuth, elevation)."""
    azimuth = (float(x_value) / float(image_width) - 0.5) * 2.0 * math.pi
    elevation = (0.5 - float(y_value) / float(image_height)) * math.pi
    return azimuth, elevation


def read_camera_reference_rows(csv_path: str):
    """Read camera reference rows from the shared ``reference.csv`` format.

    The file is tab-separated with one header line; rows with fewer than
    11 columns are skipped.  Yields dicts with the keys ``file_name``,
    ``roll``, ``pitch``, ``heading``, ``projected_x``, ``projected_y``,
    ``projected_z`` so callers can build their own reference dataclass.
    """
    with open(csv_path, 'r', encoding='utf-8-sig', newline='') as handle:
        reader = csv.reader(handle, delimiter='\t')
        next(reader, None)
        for row in reader:
            if len(row) < 11:
                continue
            yield {
                'file_name': row[1].strip(),
                'roll': float(row[5]),
                'pitch': float(row[6]),
                'heading': float(row[7]),
                'projected_x': float(row[8]),
                'projected_y': float(row[9]),
                'projected_z': float(row[10]),
            }
