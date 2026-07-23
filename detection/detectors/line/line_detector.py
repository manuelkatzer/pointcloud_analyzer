# -*- coding: utf-8 -*-
import numpy as np

from ...grid import PointCloudGrid
from ...result import DetectionResult
from .line_attributes import LineDetectionAttributes
from .line_options import LineDetectorOptions


class LineDetector:
    """Detects single line segments per cell and Z band."""

    _EPSILON = 1e-9
    _MIN_BAND_POINT_COUNT = 3

    def __init__(self, options: LineDetectorOptions | None = None):
        self.options = options or LineDetectorOptions()

    def detect(self, xyz: np.ndarray) -> list[DetectionResult[LineDetectionAttributes]]:
        prepared_xyz = self._prepare_xyz(xyz)
        if len(prepared_xyz) == 0:
            return []

        grid = PointCloudGrid(prepared_xyz, self.cell_size)
        results = []

        for key in grid.keys:
            cell_results = self._build_cell_lines(key, grid)
            results.extend(cell_results)

        for index, result in enumerate(results, start=1):
            result.object_id = index
        return results

    @property
    def cell_size(self) -> float:
        return max(self.options.radius * 2.0, self._EPSILON)

    def _prepare_xyz(self, xyz: np.ndarray) -> np.ndarray:
        opts = self.options
        if opts.min_z <= 0.0 and opts.max_z <= 0.0:
            return xyz

        relative_z = self._compute_relative_height(xyz)
        mask = np.ones(len(xyz), dtype=bool)

        if opts.min_z > 0.0:
            mask &= relative_z >= opts.min_z
        if opts.max_z > 0.0:
            mask &= relative_z <= opts.max_z

        return xyz[mask]

    def _compute_relative_height(self, xyz: np.ndarray) -> np.ndarray:
        if len(xyz) == 0:
            return np.empty(0, dtype=float)

        grid = PointCloudGrid(xyz, self.cell_size)
        ground_by_key = {}
        for key in grid.keys:
            neighbor_keys = [key] + grid.get_neighbors(key)
            ground_z = min(
                float(xyz[grid.get_cell_indices_sorted_by_z(neighbor_key)[0], 2])
                for neighbor_key in neighbor_keys
                if len(grid.get_cell_indices_sorted_by_z(neighbor_key)) > 0
            )
            ground_by_key[key] = ground_z

        relative_z = np.empty(len(xyz), dtype=float)
        for key in grid.keys:
            indices = grid.get_cell_index_array(key)
            relative_z[indices] = xyz[indices, 2] - ground_by_key[key]

        return relative_z

    def _build_cell_lines(
        self,
        key: tuple[int, int],
        grid: PointCloudGrid,
    ) -> list[DetectionResult[LineDetectionAttributes]]:
        sorted_indices = grid.get_cell_indices_sorted_by_z(key)
        if len(sorted_indices) < self._MIN_BAND_POINT_COUNT:
            return []

        sorted_xyz = grid.xyz[sorted_indices]
        z_values = sorted_xyz[:, 2]

        results = []
        start = 0
        band_index = 0
        bias = float(z_values[0] + self.options.band_height)

        for pos in range(1, len(sorted_xyz)):
            if z_values[pos] > bias:
                result = self._fit_band_result(key, sorted_xyz[start:pos], band_index)
                if result is not None:
                    results.append(result)
                start = pos
                band_index += 1
                bias = float(z_values[pos] + self.options.band_height)

        final_result = self._fit_band_result(key, sorted_xyz[start:], band_index)
        if final_result is not None:
            results.append(final_result)
        return results

    def _fit_band_result(
        self,
        key: tuple[int, int],
        band_xyz: np.ndarray,
        band_index: int,
    ) -> DetectionResult[LineDetectionAttributes] | None:
        if len(band_xyz) < self._MIN_BAND_POINT_COUNT:
            return None

        metrics = self._fit_line_metrics(band_xyz)
        if metrics is None:
            return None
        if metrics['linearity'] < self.options.min_linearity:
            return None

        start_xyz = metrics['start_xyz']
        end_xyz = metrics['end_xyz']
        midpoint = (start_xyz + end_xyz) / 2.0
        length = float(np.linalg.norm(end_xyz - start_xyz))
        cell_x, cell_y = key

        return DetectionResult(
            object_type='line',
            object_id=0,
            center_x=float(midpoint[0]),
            center_y=float(midpoint[1]),
            min_z=float(min(start_xyz[2], end_xyz[2])),
            max_z=float(max(start_xyz[2], end_xyz[2])),
            bbox_width=0.0,
            bbox_depth=0.0,
            point_count=len(band_xyz),
            point_indices=[],
            attributes=LineDetectionAttributes(
                length=length,
                linearity=float(metrics['linearity']),
                band_index=band_index,
                cell_x=int(cell_x),
                cell_y=int(cell_y),
            ),
            geometry_points=[
                (float(start_xyz[0]), float(start_xyz[1]), float(start_xyz[2])),
                (float(end_xyz[0]), float(end_xyz[1]), float(end_xyz[2])),
            ],
        )

    def _fit_line_metrics(self, xyz: np.ndarray) -> dict | None:
        if len(xyz) < self._MIN_BAND_POINT_COUNT:
            return None

        centroid = xyz.mean(axis=0)
        centered = xyz - centroid
        covariance = centered.T @ centered
        if covariance.shape != (3, 3):
            return None

        _, _, vh = np.linalg.svd(covariance, full_matrices=False)
        direction = vh[0]
        norm = np.linalg.norm(direction)
        if norm <= self._EPSILON:
            return None
        direction = direction / norm

        projections = centered @ direction
        residuals = centered - np.outer(projections, direction)
        squared_distances = np.einsum('ij,ij->i', residuals, residuals)
        rms = float(np.sqrt(np.mean(squared_distances)))
        radius = max(self.options.radius, self._EPSILON)
        rms_norm = rms / radius
        linearity = float(1.0 / (1.0 + rms_norm * rms_norm))
        linearity = max(0.0, min(1.0, linearity))

        min_index = int(np.argmin(projections))
        max_index = int(np.argmax(projections))
        t_min = float(projections[min_index])
        t_max = float(projections[max_index])
        if not np.isfinite(t_min) or not np.isfinite(t_max) or t_max <= t_min:
            return None

        start_xyz = xyz[min_index].astype(float, copy=True)
        end_xyz = xyz[max_index].astype(float, copy=True)
        return {
            'linearity': linearity,
            'start_xyz': start_xyz,
            'end_xyz': end_xyz,
        }
