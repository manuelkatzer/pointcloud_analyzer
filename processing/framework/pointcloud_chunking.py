# -*- coding: utf-8 -*-
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import os

import numpy as np

from ...export.xyz import PointCloudBoxIndex
from .pointcloud_source import PointCloudLoadInfo


@dataclass(frozen=True)
class PointCloudExportChunk:
    chunk_id: int
    items: tuple
    bounds: tuple[np.ndarray, np.ndarray] | None


@dataclass(frozen=True)
class ChunkExecutionResult:
    chunk_id: int
    value: object
    load_info: PointCloudLoadInfo | None = None


def build_export_bounds(items) -> tuple[np.ndarray, np.ndarray] | None:
    if not items:
        return None

    mins = np.array([
        min(item.export_object.box.min.x for item in items),
        min(item.export_object.box.min.y for item in items),
        min(item.export_object.box.min.z for item in items),
    ], dtype=np.float64)
    maxs = np.array([
        max(item.export_object.box.max.x for item in items),
        max(item.export_object.box.max.y for item in items),
        max(item.export_object.box.max.z for item in items),
    ], dtype=np.float64)
    return mins, maxs


def build_spatial_chunks(items, max_chunk_items: int = 32):
    if not items:
        return []

    normalized_max_chunk_items = max(int(max_chunk_items), 1)
    chunks = []
    _append_chunks(tuple(items), normalized_max_chunk_items, chunks, next_chunk_id=0)
    return chunks


def _append_chunks(items, max_chunk_items: int, chunks: list[PointCloudExportChunk], next_chunk_id: int) -> int:
    if len(items) <= max_chunk_items:
        chunks.append(
            PointCloudExportChunk(
                chunk_id=next_chunk_id,
                items=items,
                bounds=build_export_bounds(items),
            )
        )
        return next_chunk_id + 1

    centers = np.array([_item_center(item) for item in items], dtype=np.float64)
    spread = np.ptp(centers, axis=0)
    split_axis = int(np.argmax(spread))
    order = np.argsort(centers[:, split_axis], kind='stable')
    sorted_items = tuple(items[idx] for idx in order)
    split_index = len(sorted_items) // 2
    if split_index <= 0 or split_index >= len(sorted_items):
        chunks.append(
            PointCloudExportChunk(
                chunk_id=next_chunk_id,
                items=items,
                bounds=build_export_bounds(items),
            )
        )
        return next_chunk_id + 1

    next_chunk_id = _append_chunks(sorted_items[:split_index], max_chunk_items, chunks, next_chunk_id)
    return _append_chunks(sorted_items[split_index:], max_chunk_items, chunks, next_chunk_id)


def _item_center(item) -> tuple[float, float, float]:
    box = item.export_object.box
    return (
        (box.min.x + box.max.x) / 2.0,
        (box.min.y + box.max.y) / 2.0,
        (box.min.z + box.max.z) / 2.0,
    )


class PointCloudChunkExecutor:
    def __init__(
        self,
        feedback,
        include_rgb: bool,
        load_initial_chunk,
        load_chunk_silently,
        max_chunk_items: int = 32,
        max_workers: int | None = None,
    ):
        self.feedback = feedback
        self.include_rgb = include_rgb
        self.load_initial_chunk = load_initial_chunk
        self.load_chunk_silently = load_chunk_silently
        self.max_chunk_items = max(int(max_chunk_items), 1)
        self.max_workers = max_workers if max_workers is not None else min(max(os.cpu_count() or 1, 1), 8)

    def execute(self, items, worker):
        chunks = build_spatial_chunks(items, max_chunk_items=self.max_chunk_items)
        if not chunks:
            return []

        if len(chunks) == 1:
            pointcloud_data, _load_info = self.load_initial_chunk(chunks[0].bounds)
            point_index = self._build_index(pointcloud_data)
            result = worker(chunks[0], pointcloud_data, point_index)
            self.feedback.setProgress(100)
            return [result]

        self.feedback.pushInfo(
            f'Verarbeite {len(chunks)} raeumliche Chunks mit bis zu {min(self.max_workers, len(chunks))} Worker(s).'
        )
        first_data, first_load_info = self.load_initial_chunk(chunks[0].bounds)
        if first_load_info.mode in ('copc_subset', 'chunk_subset'):
            return self._execute_isolated_chunks(chunks, worker, first_data, first_load_info.mode)
        return self._execute_shared_dataset(chunks, worker, first_data)

    def _execute_shared_dataset(self, chunks, worker, pointcloud_data):
        self.feedback.pushInfo('Verwende eine gemeinsam geladene Punktwolke fuer alle Chunks.')
        point_index = self._build_index(pointcloud_data)

        def chunk_runner(chunk):
            return worker(chunk, pointcloud_data, point_index)

        return self._run_parallel(chunks, chunk_runner)

    def _execute_isolated_chunks(self, chunks, worker, first_pointcloud_data, first_mode: str):
        expected_subset_modes = {'copc_subset'} if first_mode == 'copc_subset' else {'copc_subset', 'chunk_subset'}
        if first_mode == 'copc_subset':
            self.feedback.pushInfo('Verwende COPC-Teilladungen pro Chunk.')
        else:
            self.feedback.pushInfo('Verwende chunkweises Laden aus der Quelldatei pro Chunk.')
        fallback_count = 0
        first_chunk_id = chunks[0].chunk_id

        def run_chunk(chunk):
            if chunk.chunk_id == first_chunk_id:
                pointcloud_data = first_pointcloud_data
                load_info = PointCloudLoadInfo(mode=first_mode)
            else:
                pointcloud_data, load_info = self.load_chunk_silently(chunk.bounds)
            point_index = self._build_index(pointcloud_data)
            return ChunkExecutionResult(
                chunk_id=chunk.chunk_id,
                value=worker(chunk, pointcloud_data, point_index),
                load_info=load_info,
            )

        ordered_results = self._run_parallel(chunks, run_chunk)
        values = []
        for result in ordered_results:
            if result.load_info is not None and result.load_info.mode not in expected_subset_modes:
                fallback_count += 1
            values.append(result.value)

        if fallback_count:
            if first_mode == 'copc_subset':
                self.feedback.pushWarning(
                    f'Bei {fallback_count} Chunk(s) war kein COPC-Teilladen moeglich; diese wurden langsamer verarbeitet.'
                )
            else:
                self.feedback.pushWarning(
                    f'Bei {fallback_count} Chunk(s) war kein Teilladen moeglich; diese wurden langsamer verarbeitet.'
                )
        return values

    def _run_parallel(self, chunks, chunk_runner):
        if len(chunks) <= 1 or self.max_workers <= 1:
            ordered = []
            for index, chunk in enumerate(chunks, start=1):
                if self.feedback.isCanceled():
                    break
                ordered.append((chunk.chunk_id, chunk_runner(chunk)))
                self.feedback.setProgress(int(index * 100 / max(len(chunks), 1)))
            ordered.sort(key=lambda item: item[0])
            return [result for _, result in ordered]

        ordered = []
        max_workers = min(self.max_workers, len(chunks))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(chunk_runner, chunk): chunk for chunk in chunks}
            completed = 0
            try:
                for future in as_completed(futures):
                    chunk = futures[future]
                    if self.feedback.isCanceled():
                        for pending in futures:
                            pending.cancel()
                        break
                    ordered.append((chunk.chunk_id, future.result()))
                    completed += 1
                    self.feedback.setProgress(int(completed * 100 / max(len(chunks), 1)))
            finally:
                for future in futures:
                    future.cancel()

        ordered.sort(key=lambda item: item[0])
        return [result for _, result in ordered]

    def _build_index(self, pointcloud_data):
        return PointCloudBoxIndex.build(
            pointcloud_data.xyz,
            rgb=pointcloud_data.rgb if self.include_rgb else None,
        )
