# -*- coding: utf-8 -*-
from dataclasses import dataclass
import math
import os

import numpy as np

from ...export.image import (
    DEFAULT_RGB,
    build_object_image_name,
    save_png_image,
)
from ...export.naming import EXPORT_KIND_TRAINING_2D_PROJECTION, build_object_export_file_name
from .pointcloud_source import PointCloudLoadInfo, PointCloudSource


IMAGE_WIDTH = 720
IMAGE_HEIGHT = 720
COPC_TILE_SIZE = 25.0
STREAMING_BATCH_ITEM_LIMIT = 128


@dataclass(frozen=True)
class ImageExportChunkItem:
    feature_id: int
    export_object: object
    export_id: int = 0
    object_key: str = ''


@dataclass(frozen=True)
class ImageExportChunkTask:
    pointcloud_path: str
    pointcloud_name: str
    bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None
    output_directory: str
    items: tuple[ImageExportChunkItem, ...]
    prefix: str = ''
    training_mode: bool = False


@dataclass(frozen=True)
class ImageExportChunkResult:
    count: int
    attachment_paths: dict[int, str]
    object_images: dict[int, str]
    load_info: PointCloudLoadInfo


class ImageExportProcessError(Exception):
    """Raised when a background image export task fails."""


@dataclass(frozen=True)
class _ImageExportPlan:
    pointcloud_path: str
    pointcloud_name: str
    output_directory: str
    prefix: str
    training_mode: bool
    items: tuple[ImageExportChunkItem, ...]


@dataclass(frozen=True)
class _ImageExportTile:
    tile_id: tuple[int, int]
    items: tuple[ImageExportChunkItem, ...]
    bounds: tuple[tuple[float, float, float], tuple[float, float, float]]


class _ObjectProjectionState:
    def __init__(self, item: ImageExportChunkItem, width: int = IMAGE_WIDTH, height: int = IMAGE_HEIGHT):
        self.item = item
        self.export_object = item.export_object
        self.width = int(width)
        self.height = int(height)
        self._pixel_count = self.width * self.height
        self.nearest_radius = np.full(self._pixel_count, np.inf, dtype=np.float64)
        self.canvas = np.zeros((self._pixel_count, 3), dtype=np.uint8)
        self.has_points = False

        box = self.export_object.box
        self.center_x = (float(box.min.x) + float(box.max.x)) / 2.0
        self.center_y = (float(box.min.y) + float(box.max.y)) / 2.0
        self.min_z = float(box.min.z)
        self.z_range = max(float(box.max.z) - float(box.min.z), 1e-9)

    def consume(self, x, y, z, rgb=None):
        if len(x) == 0:
            return

        rel_x = x - self.center_x
        rel_y = y - self.center_y
        theta = np.arctan2(rel_y, rel_x)
        radius_sq = rel_x * rel_x + rel_y * rel_y

        normalized_theta = (theta + math.pi) / (2.0 * math.pi)
        px = np.clip((normalized_theta * self.width).astype(np.int32), 0, self.width - 1)

        normalized_z = (z - self.min_z) / self.z_range
        py = np.clip(((1.0 - normalized_z) * self.height).astype(np.int32), 0, self.height - 1)

        linear_idx = py * self.width + px
        batch_nearest = np.full(self._pixel_count, np.inf, dtype=np.float64)
        np.minimum.at(batch_nearest, linear_idx, radius_sq)
        winner_candidates = np.flatnonzero(radius_sq == batch_nearest[linear_idx])
        if len(winner_candidates) == 0:
            return

        _, first_indices = np.unique(linear_idx[winner_candidates], return_index=True)
        selected = winner_candidates[first_indices]
        selected_linear = linear_idx[selected]
        selected_radius = radius_sq[selected]
        update_mask = selected_radius < self.nearest_radius[selected_linear]
        if not np.any(update_mask):
            return

        target_linear = selected_linear[update_mask]
        self.nearest_radius[target_linear] = selected_radius[update_mask]
        if rgb is None:
            self.canvas[target_linear] = DEFAULT_RGB
        else:
            self.canvas[target_linear] = rgb[selected][update_mask]
        self.has_points = True

    def image_canvas(self):
        return self.canvas.reshape(self.height, self.width, 3)


def build_image_export_tasks(
    pointcloud_path: str,
    chunks,
    output_directory: str,
    prefix: str = '',
    training_mode: bool = False,
    pointcloud_name: str | None = None,
):
    tasks = []
    resolved_pointcloud_name = pointcloud_name or os.path.basename(pointcloud_path) or 'pointcloud'
    for chunk in chunks:
        items = tuple(
            ImageExportChunkItem(
                feature_id=item.feature_id,
                export_object=item.export_object,
                export_id=getattr(item, 'export_id', 0),
                object_key=getattr(item, 'object_key', ''),
            )
            for item in chunk.items
        )
        bounds = None
        if chunk.bounds is not None:
            bounds = (
                tuple(float(v) for v in chunk.bounds[0]),
                tuple(float(v) for v in chunk.bounds[1]),
            )
        tasks.append(
            ImageExportChunkTask(
                pointcloud_path=pointcloud_path,
                pointcloud_name=resolved_pointcloud_name,
                bounds=bounds,
                output_directory=output_directory,
                items=items,
                prefix=prefix,
                training_mode=training_mode,
            )
        )
    return tasks


def run_image_export_tasks(tasks, feedback, max_workers: int | None = None):
    if not tasks:
        return []

    if _feedback_is_canceled(feedback):
        return []

    results = []
    for plan in _group_tasks_by_plan(tasks):
        if _feedback_is_canceled(feedback):
            break
        try:
            results.append(_run_image_export_plan(plan, feedback))
        except Exception as exc:
            raise ImageExportProcessError(str(exc)) from exc
    return results


def _feedback_is_canceled(feedback) -> bool:
    return bool(feedback is not None and feedback.isCanceled())


def _push_info(feedback, message: str):
    if feedback is not None:
        feedback.pushInfo(message)


def _set_progress(feedback, value: int):
    if feedback is not None:
        feedback.setProgress(value)


def _group_tasks_by_plan(tasks):
    grouped = {}
    order = []
    for task in tasks:
        key = (
            task.pointcloud_path,
            task.pointcloud_name,
            task.output_directory,
            task.prefix,
            bool(task.training_mode),
        )
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].extend(task.items)

    plans = []
    for key in order:
        pointcloud_path, pointcloud_name, output_directory, prefix, training_mode = key
        plans.append(
            _ImageExportPlan(
                pointcloud_path=pointcloud_path,
                pointcloud_name=pointcloud_name,
                output_directory=output_directory,
                prefix=prefix,
                training_mode=training_mode,
                items=tuple(grouped[key]),
            )
        )
    return plans


def _run_image_export_plan(plan: _ImageExportPlan, feedback) -> ImageExportChunkResult:
    if not plan.items:
        return ImageExportChunkResult(0, {}, {}, PointCloudLoadInfo(mode='empty'))

    os.makedirs(plan.output_directory, exist_ok=True)
    if _can_query_copc(plan.pointcloud_path):
        _push_info(feedback, 'Verwende COPC-Tile-Export fuer Objektprojektionen.')
        return _run_copc_tile_export(plan, feedback)

    _push_info(feedback, 'Verwende Streaming-Export fuer Objektprojektionen.')
    return _run_streaming_export(plan, feedback)


def _can_query_copc(pointcloud_path: str) -> bool:
    try:
        import laspy
        CopcReader = getattr(laspy, 'CopcReader', None)
        if CopcReader is None:
            from laspy.copc import CopcReader  # type: ignore
        with CopcReader.open(pointcloud_path):
            return True
    except Exception:
        return False


def _run_copc_tile_export(plan: _ImageExportPlan, feedback) -> ImageExportChunkResult:
    tiles = _build_xy_tiles(plan.items, tile_size=COPC_TILE_SIZE)
    attachment_paths = {}
    object_images = {}
    total_count = 0
    total_loaded_points = 0

    for tile_index, tile in enumerate(tiles, start=1):
        if _feedback_is_canceled(feedback):
            break

        pointcloud_data, load_info = PointCloudSource.load_xyz_rgb(plan.pointcloud_path, bounds=tile.bounds)
        if load_info.mode != 'copc_subset':
            _push_info(
                feedback,
                'COPC-Tile-Laden ist nicht verfuegbar; wechsle auf Streaming-Export.',
            )
            return _run_streaming_export(plan, feedback)

        loaded_points = int(pointcloud_data.point_count if pointcloud_data.point_count is not None else len(pointcloud_data.xyz))
        total_loaded_points += loaded_points
        if len(pointcloud_data.xyz) == 0:
            _set_progress(feedback, int(tile_index * 100 / max(len(tiles), 1)))
            continue

        tile_result = _render_items_from_arrays(
            tile.items,
            pointcloud_data.xyz[:, 0],
            pointcloud_data.xyz[:, 1],
            pointcloud_data.xyz[:, 2],
            pointcloud_data.rgb,
            plan,
        )
        total_count += tile_result.count
        attachment_paths.update(tile_result.attachment_paths)
        object_images.update(tile_result.object_images)
        _set_progress(feedback, int(tile_index * 100 / max(len(tiles), 1)))

    _push_info(feedback, f'COPC-Tile-Export: {len(tiles)} Tile(s), {total_loaded_points} geladene Punkt(e).')
    return ImageExportChunkResult(
        count=total_count,
        attachment_paths=attachment_paths,
        object_images=object_images,
        load_info=PointCloudLoadInfo(mode='copc_tile'),
    )


def _run_streaming_export(plan: _ImageExportPlan, feedback) -> ImageExportChunkResult:
    batches = _build_streaming_batches(plan.items)
    attachment_paths = {}
    object_images = {}
    total_count = 0
    total_loaded_points = 0

    if len(batches) > 1:
        _push_info(
            feedback,
            f'Verarbeite {len(plan.items)} Objekt(e) in {len(batches)} Streaming-Batch(es), um Speicher zu begrenzen.',
        )

    for batch_index, batch_items in enumerate(batches, start=1):
        if _feedback_is_canceled(feedback):
            break

        states = {item.feature_id: _ObjectProjectionState(item) for item in batch_items}
        bounds = _build_items_bounds(batch_items)
        for chunk_data in PointCloudSource.iter_xyz_rgb_chunks(plan.pointcloud_path, bounds=bounds):
            if _feedback_is_canceled(feedback):
                break
            total_loaded_points += chunk_data.point_count
            _consume_items_from_arrays(
                batch_items,
                states,
                chunk_data.x,
                chunk_data.y,
                chunk_data.z,
                chunk_data.rgb,
            )

        batch_result = _write_render_states(states.values(), plan)
        total_count += batch_result.count
        attachment_paths.update(batch_result.attachment_paths)
        object_images.update(batch_result.object_images)
        _set_progress(feedback, int(batch_index * 100 / max(len(batches), 1)))

    _push_info(feedback, f'Streaming-Export: {total_loaded_points} relevante Punkt(e) verarbeitet.')
    return ImageExportChunkResult(
        count=total_count,
        attachment_paths=attachment_paths,
        object_images=object_images,
        load_info=PointCloudLoadInfo(mode='streaming'),
    )


def _render_items_from_arrays(items, x, y, z, rgb, plan: _ImageExportPlan) -> ImageExportChunkResult:
    states = {item.feature_id: _ObjectProjectionState(item) for item in items}
    _consume_items_from_arrays(items, states, x, y, z, rgb)
    return _write_render_states(states.values(), plan)


def _consume_items_from_arrays(items, states, x, y, z, rgb):
    for item in items:
        box = item.export_object.box
        mask = (
            (x >= float(box.min.x)) & (x <= float(box.max.x)) &
            (y >= float(box.min.y)) & (y <= float(box.max.y)) &
            (z >= float(box.min.z)) & (z <= float(box.max.z))
        )
        if not np.any(mask):
            continue

        item_rgb = rgb[mask] if rgb is not None else None
        states[item.feature_id].consume(
            x[mask],
            y[mask],
            z[mask],
            rgb=item_rgb,
        )


def _write_render_states(states, plan: _ImageExportPlan) -> ImageExportChunkResult:
    attachment_paths = {}
    object_images = {}
    count = 0

    for state in states:
        if not state.has_points:
            continue
        _attach_item_export_identity(state.item)

        if plan.training_mode:
            image_name = build_object_export_file_name(
                state.export_object,
                EXPORT_KIND_TRAINING_2D_PROJECTION,
                'png',
            )
        else:
            image_name = build_object_image_name(
                state.export_object,
                plan.pointcloud_name,
                prefix=plan.prefix,
            )
        file_path = os.path.join(plan.output_directory, image_name)
        if not save_png_image(state.image_canvas(), file_path):
            continue
        count += 1
        attachment_paths[int(state.item.feature_id)] = file_path
        object_images[int(state.item.feature_id)] = image_name

    return ImageExportChunkResult(
        count=count,
        attachment_paths=attachment_paths,
        object_images=object_images,
        load_info=PointCloudLoadInfo(mode='rendered'),
    )


def _attach_item_export_identity(item: ImageExportChunkItem):
    if item.export_id:
        try:
            setattr(item.export_object, 'export_id', int(item.export_id))
        except Exception:
            pass
    if item.object_key:
        try:
            setattr(item.export_object, 'object_key', str(item.object_key))
        except Exception:
            pass


def _build_xy_tiles(items, tile_size: float = COPC_TILE_SIZE):
    grouped = {}
    for item in items:
        box = item.export_object.box
        center_x = (float(box.min.x) + float(box.max.x)) / 2.0
        center_y = (float(box.min.y) + float(box.max.y)) / 2.0
        key = (
            int(math.floor(center_x / tile_size)),
            int(math.floor(center_y / tile_size)),
        )
        grouped.setdefault(key, []).append(item)

    tiles = []
    for key in sorted(grouped):
        tile_items = tuple(grouped[key])
        tiles.append(_ImageExportTile(tile_id=key, items=tile_items, bounds=_build_items_bounds(tile_items)))
    return tiles


def _build_streaming_batches(items, max_items: int = STREAMING_BATCH_ITEM_LIMIT):
    if len(items) <= max_items:
        return [tuple(items)]

    tiles = _build_xy_tiles(items, tile_size=COPC_TILE_SIZE)
    batches = []
    current = []
    for tile in tiles:
        if current and len(current) + len(tile.items) > max_items:
            batches.append(tuple(current))
            current = []
        current.extend(tile.items)
    if current:
        batches.append(tuple(current))
    return batches


def _build_items_bounds(items):
    min_x = min(float(item.export_object.box.min.x) for item in items)
    min_y = min(float(item.export_object.box.min.y) for item in items)
    min_z = min(float(item.export_object.box.min.z) for item in items)
    max_x = max(float(item.export_object.box.max.x) for item in items)
    max_y = max(float(item.export_object.box.max.y) for item in items)
    max_z = max(float(item.export_object.box.max.z) for item in items)
    return (min_x, min_y, min_z), (max_x, max_y, max_z)
