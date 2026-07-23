# -*- coding: utf-8 -*-
from concurrent.futures import ThreadPoolExecutor
import math
import os
import time

import numpy as np

from ...base import BaseGridDetector
from ...grid import PointCloudGrid
from ...cell_analyzer import CellAnalyzer
from ...result import DetectionResult
from .column_attributes import ColumnDetectionAttributes
from .column_options import ColumnDetectorOptions


class ColumnDetector(BaseGridDetector[ColumnDetectionAttributes]):
    """Detects vertical column-like structures (poles, masts) in point clouds."""

    _EPSILON = 1e-9
    _PARALLEL_POINT_THRESHOLD = 8_000_000

    def __init__(self, options: ColumnDetectorOptions | None = None, enable_parallel_chunks: bool = True):
        self.options = options or ColumnDetectorOptions()
        self.enable_parallel_chunks = enable_parallel_chunks

    @property
    def cell_size(self) -> float:
        return self.options.grid_size

    @property
    def object_type(self) -> str:
        return 'column'

    def detect(self, xyz: np.ndarray) -> list[DetectionResult[ColumnDetectionAttributes]]:
        prepare_started = time.perf_counter()
        prepared_xyz = self._prepare_xyz(xyz)
        prepare_elapsed = time.perf_counter() - prepare_started

        if len(prepared_xyz) == 0:
            self.last_run_stats = {
                'execution_mode': 'single',
                'input_points': int(len(xyz)),
                'prepared_points': 0,
                'grid_cells': 0,
                'candidate_cells': 0,
                'boosted_cells': 0,
                'clusters': 0,
                'results': 0,
                'prepare_seconds': prepare_elapsed,
                'grid_seconds': 0.0,
                'analyze_seconds': 0.0,
                'boost_seconds': 0.0,
                'cluster_seconds': 0.0,
                'validate_seconds': 0.0,
            }
            return []

        chunks = self._build_parallel_chunks(prepared_xyz)
        if len(chunks) <= 1:
            results = BaseGridDetector.detect(self, prepared_xyz)
            if hasattr(self, 'last_run_stats'):
                self.last_run_stats['input_points'] = int(len(xyz))
                self.last_run_stats['prepare_seconds'] += prepare_elapsed
            return results

        results, stats = self._detect_parallel_chunks(prepared_xyz, chunks)
        stats['input_points'] = int(len(xyz))
        stats['prepared_points'] = int(len(prepared_xyz))
        stats['prepare_seconds'] = prepare_elapsed
        self.last_run_stats = stats

        for index, result in enumerate(results, start=1):
            result.object_id = index
        return results

    def _analyze_cells(self, grid: PointCloudGrid) -> dict[tuple[int, int], dict]:
        n_cells = grid.n_cells
        if n_cells == 0:
            return {}

        opts = self.options
        offsets = grid._offsets
        sorted_idx = grid._sorted_indices

        # --- Vectorized pre-filter using reduceat (no Python loops) ---
        counts = grid.cell_counts
        z_grouped = grid._z_grouped
        cell_starts = offsets[:n_cells]
        min_z_per_cell = np.minimum.reduceat(z_grouped, cell_starts)
        max_z_per_cell = np.maximum.reduceat(z_grouped, cell_starts)
        heights = max_z_per_cell - min_z_per_cell

        mask = (counts >= opts.min_point_count) & (heights >= opts.min_height)
        surviving_indices = np.flatnonzero(mask)

        # --- Per-surviving-cell detailed analysis ---
        xyz = grid.xyz
        candidates = {}
        for ci in surviving_indices:
            cell_xyz = xyz[sorted_idx[offsets[ci]:offsets[ci + 1]]]
            metrics = self._evaluate_single_cell(cell_xyz)
            if metrics is not None:
                candidates[grid.cell_key(ci)] = metrics

        return candidates

    def _evaluate_single_cell(self, xyz: np.ndarray, z_sorted: np.ndarray | None = None) -> dict | None:
        """Evaluate a point set against all cell-level column filters."""
        opts = self.options

        if len(xyz) < opts.min_point_count:
            return None

        z = xyz[:, 2]
        if z_sorted is None:
            height = float(z.max() - z.min())
        else:
            height = float(z_sorted[-1] - z_sorted[0])
        if height < opts.min_height:
            return None

        cx, cy = CellAnalyzer.centroid_xy(xyz)
        diameter = CellAnalyzer.diameter_p95(xyz, cx, cy)
        if diameter > opts.max_diameter:
            return None

        slender = CellAnalyzer.slenderness(height, diameter)
        if slender < opts.min_slenderness:
            return None
        if opts.max_slenderness > 0 and slender > opts.max_slenderness:
            return None

        if z_sorted is None:
            z_sorted = np.sort(z)
        z_gap = CellAnalyzer.max_z_gap_sorted(z_sorted)
        if z_gap > opts.max_z_gap:
            return None

        return {
            'height': height,
            'diameter': diameter,
            'slenderness': slender,
            'max_z_gap': z_gap,
            'center_x': cx,
            'center_y': cy,
        }

    def _validate_clusters(
        self,
        clusters: list[list[tuple[int, int]]],
        grid: PointCloudGrid,
        xyz: np.ndarray,
    ) -> list[DetectionResult[ColumnDetectionAttributes]]:
        results = []
        for cluster_keys in clusters:
            result = self._validate_single_cluster(cluster_keys, grid, xyz)
            if result is not None:
                results.append(result)
        return results

    def _validate_single_cluster(
        self,
        cluster_keys: list[tuple[int, int]],
        grid: PointCloudGrid,
        xyz: np.ndarray,
    ) -> DetectionResult[ColumnDetectionAttributes] | None:
        opts = self.options

        indices = grid.get_combined_indices(cluster_keys)
        if len(indices) == 0:
            return None
        cluster_xyz = xyz[indices]
        cluster_z = cluster_xyz[:, 2]

        min_x, min_y, min_z, max_x, max_y, max_z = CellAnalyzer.bounding_box(cluster_xyz)
        cluster_width = max(max_x - min_x, max_y - min_y)
        if cluster_width > opts.max_cluster_width:
            return None

        height = max_z - min_z
        if height < opts.min_height:
            return None

        cx, cy = CellAnalyzer.centroid_xy(cluster_xyz)
        diameter = CellAnalyzer.diameter_p95(cluster_xyz, cx, cy)
        slender = CellAnalyzer.slenderness(height, diameter)
        if slender < opts.min_slenderness:
            return None

        axis_drift, radius_var = self._slice_analysis(cluster_xyz, cx, cy, min_z, height)
        if axis_drift > opts.max_center_drift:
            return None
        if radius_var > opts.max_radius_variation:
            return None

        surrounding_occupancy = -1.0
        if opts.max_surrounding_occupancy > 0:
            bbox_center_x = (min_x + max_x) / 2.0
            bbox_center_y = (min_y + max_y) / 2.0
            inner_radius = diameter / 2.0
            outer_radius = inner_radius * max(1.01, opts.surrounding_radius_factor)
            surrounding_occupancy = self._compute_surrounding_occupancy(
                grid=grid,
                cluster_keys=set(cluster_keys),
                center_x=bbox_center_x,
                center_y=bbox_center_y,
                min_z=min_z,
                max_z=max_z,
                inner_radius=inner_radius,
                outer_radius=outer_radius,
            )
            if surrounding_occupancy > opts.max_surrounding_occupancy:
                return None

        return DetectionResult(
            object_type=self.object_type,
            object_id=0,
            center_x=cx,
            center_y=cy,
            min_z=min_z - opts.z_margin,
            max_z=max_z + opts.z_margin,
            bbox_width=diameter + 2 * opts.xy_margin,
            bbox_depth=diameter + 2 * opts.xy_margin,
            point_count=len(indices),
            point_indices=indices,
            attributes=ColumnDetectionAttributes(
                diameter=diameter,
                slenderness=slender,
                max_z_gap=CellAnalyzer.max_z_gap(cluster_z),
                axis_drift=axis_drift,
                radius_variation=radius_var,
                surrounding_occupancy=surrounding_occupancy,
            ),
        )

    def _compute_surrounding_occupancy(
        self,
        grid: PointCloudGrid,
        cluster_keys: set[tuple[int, int]],
        center_x: float,
        center_y: float,
        min_z: float,
        max_z: float,
        inner_radius: float,
        outer_radius: float,
    ) -> float:
        """Measure occupancy in a ring around the object across vertical slices."""
        height = max_z - min_z
        if height < 0.5 or inner_radius < 1e-6:
            return 0.0

        cell_size = grid.cell_size
        outer_cells = int(outer_radius / cell_size) + 1
        center_key_x = math.floor(center_x / cell_size)
        center_key_y = math.floor(center_y / cell_size)

        frac_x = center_x - center_key_x * cell_size
        frac_y = center_y - center_key_y * cell_size

        ring_keys = []
        inner_radius_sq = inner_radius * inner_radius
        outer_radius_sq = outer_radius * outer_radius
        for dy in range(-outer_cells, outer_cells + 1):
            for dx in range(-outer_cells, outer_cells + 1):
                dist_x = dx * cell_size - frac_x
                dist_y = dy * cell_size - frac_y
                dist_sq = dist_x * dist_x + dist_y * dist_y
                if dist_sq < inner_radius_sq or dist_sq > outer_radius_sq:
                    continue

                ring_key = (center_key_x + dx, center_key_y + dy)
                if ring_key in cluster_keys:
                    continue
                ring_keys.append(ring_key)

        if not ring_keys:
            return 0.0

        slice_height = max(self.options.slice_height, 1e-6)
        slice_count = max(2, math.floor(height / slice_height))
        if slice_count <= 0:
            return 0.0

        filled_per_slice = np.zeros(slice_count, dtype=np.int32)
        slice_scale = slice_count / max(height, self._EPSILON)
        z_upper = max_z + 0.001

        for ring_key in ring_keys:
            cell_indices = grid.get_cell_indices_sorted_by_z(ring_key)
            if len(cell_indices) == 0:
                continue

            z_values = grid.xyz[cell_indices, 2]
            start = np.searchsorted(z_values, min_z, side='left')
            end = np.searchsorted(z_values, z_upper, side='left')
            if end <= start:
                continue

            slice_ids = np.floor((z_values[start:end] - min_z) * slice_scale).astype(np.int64)
            np.clip(slice_ids, 0, slice_count - 1, out=slice_ids)
            filled_per_slice[np.unique(slice_ids)] += 1

        return float(filled_per_slice.sum()) / float(len(ring_keys) * slice_count)

    def _slice_analysis(
        self,
        xyz: np.ndarray,
        total_cx: float,
        total_cy: float,
        min_z: float,
        height: float,
    ) -> tuple[float, float]:
        """Check vertical consistency via horizontal Z-slices.

        Returns (max_center_drift, max_radius_variation).
        """
        opts = self.options
        if len(xyz) < 2 or height <= self._EPSILON:
            return 0.0, 0.0

        slice_height = max(opts.slice_height, self._EPSILON)
        n_slices = max(opts.min_slices, math.floor(height / slice_height))
        if n_slices <= 0:
            return 0.0, 0.0

        z = xyz[:, 2]
        slice_ids = np.floor((z - min_z) * (n_slices / max(height, self._EPSILON))).astype(np.int64)
        np.clip(slice_ids, 0, n_slices - 1, out=slice_ids)

        counts = np.bincount(slice_ids, minlength=n_slices)
        valid_mask = counts >= 2
        if not np.any(valid_mask):
            return 0.0, 0.0

        x = xyz[:, 0]
        y = xyz[:, 1]
        sum_x = np.bincount(slice_ids, weights=x, minlength=n_slices)
        sum_y = np.bincount(slice_ids, weights=y, minlength=n_slices)

        slice_cx = np.zeros(n_slices, dtype=np.float64)
        slice_cy = np.zeros(n_slices, dtype=np.float64)
        np.divide(sum_x, counts, out=slice_cx, where=counts > 0)
        np.divide(sum_y, counts, out=slice_cy, where=counts > 0)

        drift_x = slice_cx[valid_mask] - total_cx
        drift_y = slice_cy[valid_mask] - total_cy
        max_drift = float(np.sqrt(drift_x * drift_x + drift_y * drift_y).max(initial=0.0))

        dx = x - slice_cx[slice_ids]
        dy = y - slice_cy[slice_ids]
        radii = np.sqrt(dx * dx + dy * dy)
        max_radii = np.zeros(n_slices, dtype=np.float64)
        np.maximum.at(max_radii, slice_ids, radii)
        valid_radii = max_radii[valid_mask]

        radius_var = 0.0
        if len(valid_radii) >= 2:
            radius_var = float(valid_radii.max() - valid_radii.min())

        return max_drift, radius_var

    def _build_parallel_chunks(self, xyz: np.ndarray) -> list[dict]:
        if not self.enable_parallel_chunks or len(xyz) < self._PARALLEL_POINT_THRESHOLD:
            return []

        spans = np.ptp(xyz[:, :2], axis=0)
        axis = int(np.argmax(spans))
        axis_span = float(spans[axis])
        if axis_span <= self._EPSILON:
            return []

        worker_count = min(max(os.cpu_count() or 1, 1), 4)
        chunk_count = min(worker_count, max(1, int(math.ceil(len(xyz) / self._PARALLEL_POINT_THRESHOLD))))
        if chunk_count <= 1:
            return []

        coords = xyz[:, axis]
        axis_min = float(coords.min())
        axis_max = float(coords.max())
        core_edges = np.linspace(axis_min, axis_max, num=chunk_count + 1, dtype=np.float64)
        overlap = self._parallel_overlap_margin()
        chunks = []

        for index in range(chunk_count):
            core_min = float(core_edges[index])
            core_max = float(core_edges[index + 1])
            if index == chunk_count - 1:
                core_max += self._EPSILON

            load_min = core_min - overlap if index > 0 else axis_min
            load_max = core_max + overlap if index < chunk_count - 1 else axis_max + self._EPSILON
            mask = (coords >= load_min) & (coords < load_max)
            if not np.any(mask):
                continue

            chunks.append(
                {
                    'axis': axis,
                    'core_min': core_min,
                    'core_max': core_max,
                    'xyz': xyz[mask],
                }
            )

        return chunks

    def _parallel_overlap_margin(self) -> float:
        opts = self.options
        outer_radius = 0.5 * opts.max_diameter * max(1.01, opts.surrounding_radius_factor)
        return max(opts.max_cluster_width, outer_radius) + opts.grid_size

    def _detect_parallel_chunks(
        self,
        xyz: np.ndarray,
        chunks: list[dict],
    ) -> tuple[list[DetectionResult[ColumnDetectionAttributes]], dict]:
        worker_count = min(max(os.cpu_count() or 1, 1), len(chunks), 4)

        def run_chunk(chunk: dict) -> tuple[int, list[DetectionResult[ColumnDetectionAttributes]], dict]:
            worker = ColumnDetector(self.options, enable_parallel_chunks=False)
            chunk_results = BaseGridDetector.detect(worker, chunk['xyz'])
            kept_results = self._filter_results_to_core(
                chunk_results,
                axis=chunk['axis'],
                core_min=chunk['core_min'],
                core_max=chunk['core_max'],
            )
            return chunk['axis'], kept_results, getattr(worker, 'last_run_stats', {})

        if worker_count <= 1:
            chunk_payloads = [run_chunk(chunk) for chunk in chunks]
        else:
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                chunk_payloads = list(executor.map(run_chunk, chunks))

        results = []
        aggregate_stats = {
            'execution_mode': 'parallel_chunks',
            'chunk_count': int(len(chunks)),
            'worker_count': int(worker_count),
            'grid_cells': 0,
            'candidate_cells': 0,
            'boosted_cells': 0,
            'clusters': 0,
            'results': 0,
            'prepare_seconds': 0.0,
            'grid_seconds': 0.0,
            'analyze_seconds': 0.0,
            'boost_seconds': 0.0,
            'cluster_seconds': 0.0,
            'validate_seconds': 0.0,
        }

        for _axis, chunk_results, chunk_stats in chunk_payloads:
            results.extend(chunk_results)
            aggregate_stats['grid_cells'] += int(chunk_stats.get('grid_cells', 0))
            aggregate_stats['candidate_cells'] += int(chunk_stats.get('candidate_cells', 0))
            aggregate_stats['boosted_cells'] += int(chunk_stats.get('boosted_cells', 0))
            aggregate_stats['clusters'] += int(chunk_stats.get('clusters', 0))
            aggregate_stats['grid_seconds'] += float(chunk_stats.get('grid_seconds', 0.0))
            aggregate_stats['analyze_seconds'] += float(chunk_stats.get('analyze_seconds', 0.0))
            aggregate_stats['boost_seconds'] += float(chunk_stats.get('boost_seconds', 0.0))
            aggregate_stats['cluster_seconds'] += float(chunk_stats.get('cluster_seconds', 0.0))
            aggregate_stats['validate_seconds'] += float(chunk_stats.get('validate_seconds', 0.0))

        aggregate_stats['results'] = int(len(results))
        return results, aggregate_stats

    def _filter_results_to_core(
        self,
        results: list[DetectionResult[ColumnDetectionAttributes]],
        axis: int,
        core_min: float,
        core_max: float,
    ) -> list[DetectionResult[ColumnDetectionAttributes]]:
        filtered = []
        for result in results:
            center = result.center_x if axis == 0 else result.center_y
            if center < core_min:
                continue
            if center >= core_max:
                continue
            filtered.append(result)
        return filtered
