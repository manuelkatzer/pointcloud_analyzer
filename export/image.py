# -*- coding: utf-8 -*-
from dataclasses import dataclass
import math
import os
import struct
import zlib

import numpy as np

from .naming import (
    EXPORT_KIND_2D_PROJECTION,
    EXPORT_KIND_TRAINING_2D_PROJECTION,
    build_object_export_file_name,
)


DEFAULT_RGB = np.array([255, 255, 0], dtype=np.uint8)
FAST_PNG_COMPRESSION_LEVEL = 1


@dataclass(frozen=True)
class RenderedImage:
    canvas: np.ndarray
    width: int
    height: int


def render_cylindrical_canvas(points_xyz, export_object, rgb=None, width=720, height=720):
    if len(points_xyz) == 0:
        return None

    box = export_object.box
    center_x = (box.min.x + box.max.x) / 2.0
    center_y = (box.min.y + box.max.y) / 2.0
    min_z = box.min.z
    z_range = max(box.max.z - box.min.z, 1e-9)

    rel_x = points_xyz[:, 0] - center_x
    rel_y = points_xyz[:, 1] - center_y
    theta = np.arctan2(rel_y, rel_x)
    radius_sq = rel_x * rel_x + rel_y * rel_y

    normalized_theta = (theta + math.pi) / (2.0 * math.pi)
    px = np.clip((normalized_theta * width).astype(np.int32), 0, width - 1)

    normalized_z = (points_xyz[:, 2] - min_z) / z_range
    py = np.clip(((1.0 - normalized_z) * height).astype(np.int32), 0, height - 1)

    linear_idx = py * width + px
    nearest_radius = np.full(width * height, np.inf, dtype=np.float64)
    np.minimum.at(nearest_radius, linear_idx, radius_sq)
    winner_candidates = np.flatnonzero(radius_sq == nearest_radius[linear_idx])
    _, first_indices = np.unique(linear_idx[winner_candidates], return_index=True)
    selected = winner_candidates[first_indices]

    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    flat_canvas = canvas.reshape(-1, 3)
    if rgb is None:
        flat_canvas[linear_idx[selected]] = DEFAULT_RGB
    else:
        flat_canvas[linear_idx[selected]] = rgb[selected]

    return RenderedImage(canvas=canvas, width=width, height=height)


def render_cylindrical_image(points_xyz, export_object, rgb=None, width=720, height=720):
    rendered = render_cylindrical_canvas(points_xyz, export_object, rgb=rgb, width=width, height=height)
    if rendered is None:
        return None
    return rendered.canvas


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    return (
        struct.pack('!I', len(data))
        + chunk_type
        + data
        + struct.pack('!I', zlib.crc32(chunk_type + data) & 0xFFFFFFFF)
    )


def encode_png_bytes(canvas: np.ndarray, compression_level: int = FAST_PNG_COMPRESSION_LEVEL) -> bytes:
    if canvas.ndim != 3 or canvas.shape[2] != 3:
        raise ValueError('PNG-Canvas muss ein RGB-Array mit 3 Kanaelen sein.')

    height, width, _channels = canvas.shape
    raw = np.empty((height, width * 3 + 1), dtype=np.uint8)
    raw[:, 0] = 0
    raw[:, 1:] = canvas.reshape(height, width * 3)
    raw_data = raw.tobytes()
    compressed = zlib.compress(raw_data, level=max(0, min(int(compression_level), 9)))

    header = b'\x89PNG\r\n\x1a\n'
    ihdr = struct.pack('!IIBBBBB', width, height, 8, 2, 0, 0, 0)
    return header + _png_chunk(b'IHDR', ihdr) + _png_chunk(b'IDAT', compressed) + _png_chunk(b'IEND', b'')


def save_png_image(canvas: np.ndarray, file_path: str, compression_level: int = FAST_PNG_COMPRESSION_LEVEL) -> bool:
    png_bytes = encode_png_bytes(canvas, compression_level=compression_level)
    with open(file_path, 'wb') as handle:
        handle.write(png_bytes)
    return True


def build_object_image_name(export_object, pointcloud_name: str, prefix: str = '') -> str:
    return build_object_export_file_name(
        export_object,
        EXPORT_KIND_2D_PROJECTION,
        'png',
        source_name=pointcloud_name or 'pointcloud',
        prefix=prefix,
    )


def export_object_image(points_xyz, export_object, output_directory: str, pointcloud_name: str, rgb=None, prefix: str = ''):
    rendered = render_cylindrical_canvas(points_xyz, export_object, rgb=rgb)
    if rendered is None:
        return None

    os.makedirs(output_directory, exist_ok=True)
    file_name = build_object_image_name(export_object, pointcloud_name, prefix=prefix)
    file_path = os.path.join(output_directory, file_name)
    if not save_png_image(rendered.canvas, file_path):
        return None
    return file_name


def export_training_image(points_xyz, export_object, output_directory: str, rgb=None):
    rendered = render_cylindrical_canvas(points_xyz, export_object, rgb=rgb)
    if rendered is None:
        return None

    os.makedirs(output_directory, exist_ok=True)
    file_name = build_object_export_file_name(
        export_object,
        EXPORT_KIND_TRAINING_2D_PROJECTION,
        'png',
    )
    file_path = os.path.join(output_directory, file_name)
    if not save_png_image(rendered.canvas, file_path):
        return None
    return file_name
