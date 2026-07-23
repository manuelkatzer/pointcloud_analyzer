# -*- coding: utf-8 -*-
from collections import deque
import math

import numpy as np

from ...base import BaseGridDetector
from ...cell_analyzer import CellAnalyzer
from ...grid import PointCloudGrid
from ...result import DetectionResult
from .plane_attributes import PlaneDetectionAttributes
from .plane_options import PlaneDetectorOptions


class PlaneDetector(BaseGridDetector[PlaneDetectionAttributes]):
    """Detects planar, area-like structures in point clouds."""

    _EPSILON = 1e-9
    ORIENTATION_HORIZONTAL = 'horizontal'
    ORIENTATION_VERTICAL = 'vertical'
    ORIENTATION_INCLINED = 'inclined'

    def __init__(self, options: PlaneDetectorOptions | None = None):
        self.options = options or PlaneDetectorOptions()

    @property
    def cell_size(self) -> float:
        return self.options.grid_size

    @property
    def object_type(self) -> str:
        return 'plane'

    def _analyze_cells(self, grid: PointCloudGrid) -> dict[tuple[int, int], dict]:
        opts = self.options
        candidates = {}
        for key in grid.keys:
            cell_xyz = grid.get_cell_points(key)
            if len(cell_xyz) < opts.min_point_count:
                continue
            metrics = self._evaluate_single_cell(cell_xyz)
            if metrics is not None:
                candidates[key] = metrics
        return candidates

    def _evaluate_single_cell(self, xyz: np.ndarray) -> dict | None:
        opts = self.options
        if len(xyz) < max(3, opts.min_point_count):
            return None

        metrics = self._fit_plane_metrics(xyz)
        if metrics is None:
            return None

        if metrics['planarity'] < opts.min_planarity:
            return None
        if metrics['plane_rms'] > opts.max_plane_rms:
            return None
        if metrics['thickness'] > opts.max_thickness:
            return None
        if metrics['span_major'] < opts.min_span_major:
            return None
        if metrics['span_minor'] < opts.min_span_minor:
            return None
        if metrics['area'] < opts.min_area:
            return None
        if not self._is_orientation_allowed(metrics['tilt_deg']):
            return None

        metrics['orientation'] = self._classify_orientation(metrics['tilt_deg'])

        return metrics

    def _build_clusters(
        self,
        candidates: dict[tuple[int, int], dict],
        grid: PointCloudGrid,
    ) -> list[list[tuple[int, int]]]:
        if not candidates:
            return []

        visited = set()
        clusters = []
        cos_threshold = math.cos(math.radians(self.options.max_normal_angle_deg))

        for key in candidates:
            if key in visited:
                continue

            queue = deque([key])
            visited.add(key)
            cluster = []

            while queue:
                current = queue.popleft()
                cluster.append(current)
                current_metrics = candidates[current]

                for neighbor in grid.get_neighbors(current):
                    if neighbor in visited or neighbor not in candidates:
                        continue
                    if not self._cells_are_compatible(
                        current_metrics,
                        candidates[neighbor],
                        cos_threshold,
                    ):
                        continue
                    visited.add(neighbor)
                    queue.append(neighbor)

            clusters.append(cluster)

        return clusters

    def _validate_clusters(
        self,
        clusters: list[list[tuple[int, int]]],
        grid: PointCloudGrid,
        xyz: np.ndarray,
    ) -> list[DetectionResult[PlaneDetectionAttributes]]:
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
    ) -> DetectionResult[PlaneDetectionAttributes] | None:
        indices = grid.get_combined_indices(cluster_keys)
        if len(indices) < max(3, self.options.min_point_count):
            return None

        cluster_xyz = xyz[indices]
        metrics = self._evaluate_single_cell(cluster_xyz)
        if metrics is None:
            return None
        if metrics['area'] < self.options.min_cluster_area:
            return None

        min_x, min_y, min_z, max_x, max_y, max_z = CellAnalyzer.bounding_box(cluster_xyz)
        width = max(max_x - min_x, self._EPSILON)
        depth = max(max_y - min_y, self._EPSILON)
        diameter = max(width, depth)
        centroid = metrics['centroid']

        return DetectionResult(
            object_type=self.object_type,
            object_id=0,
            center_x=float(centroid[0]),
            center_y=float(centroid[1]),
            min_z=float(min_z - self.options.z_margin),
            max_z=float(max_z + self.options.z_margin),
            bbox_width=float(width + 2.0 * self.options.xy_margin),
            bbox_depth=float(depth + 2.0 * self.options.xy_margin),
            point_count=int(len(indices)),
            point_indices=indices,
            attributes=PlaneDetectionAttributes(
                area=float(metrics['area']),
                planarity=float(metrics['planarity']),
                plane_rms=float(metrics['plane_rms']),
                thickness=float(metrics['thickness']),
                span_major=float(metrics['span_major']),
                span_minor=float(metrics['span_minor']),
                tilt_deg=float(metrics['tilt_deg']),
                orientation=str(metrics['orientation']),
                normal_x=float(metrics['normal'][0]),
                normal_y=float(metrics['normal'][1]),
                normal_z=float(metrics['normal'][2]),
            ),
        )

    def _cells_are_compatible(self, first: dict, second: dict, cos_threshold: float) -> bool:
        first_normal = first['normal']
        second_normal = second['normal']
        cosine = abs(float(np.dot(first_normal, second_normal)))
        if cosine < cos_threshold:
            return False

        first_to_second = abs(float(np.dot(first_normal, second['centroid']) + first['plane_offset']))
        second_to_first = abs(float(np.dot(second_normal, first['centroid']) + second['plane_offset']))
        if first_to_second > self.options.max_plane_offset:
            return False
        if second_to_first > self.options.max_plane_offset:
            return False
        return True

    def _fit_plane_metrics(self, xyz: np.ndarray) -> dict | None:
        if len(xyz) < 3:
            return None

        centroid = xyz.mean(axis=0)
        centered = xyz - centroid
        covariance = centered.T @ centered
        if covariance.shape != (3, 3):
            return None

        _, singular_values, vh = np.linalg.svd(covariance, full_matrices=False)
        if len(singular_values) < 3:
            return None

        major_axis = vh[0]
        minor_axis = vh[1]
        normal = vh[2]
        normal_norm = float(np.linalg.norm(normal))
        if normal_norm <= self._EPSILON:
            return None
        normal = normal / normal_norm
        if normal[2] < 0.0:
            normal = -normal
            major_axis = -major_axis

        major_proj = centered @ major_axis
        minor_proj = centered @ minor_axis
        normal_proj = centered @ normal

        span_major = float(major_proj.max() - major_proj.min())
        span_minor = float(minor_proj.max() - minor_proj.min())
        area = float(span_major * span_minor)
        plane_rms = float(np.sqrt(np.mean(normal_proj * normal_proj)))
        thickness = float(normal_proj.max() - normal_proj.min()) if len(normal_proj) > 0 else 0.0

        denom = max(float(singular_values[0]), self._EPSILON)
        planarity = float((float(singular_values[1]) - float(singular_values[2])) / denom)
        planarity = max(0.0, min(1.0, planarity))

        tilt_rad = math.acos(max(-1.0, min(1.0, abs(float(normal[2])))))
        tilt_deg = math.degrees(tilt_rad)

        return {
            'centroid': centroid.astype(float, copy=True),
            'normal': normal.astype(float, copy=True),
            'plane_offset': float(-np.dot(normal, centroid)),
            'planarity': planarity,
            'plane_rms': plane_rms,
            'thickness': thickness,
            'span_major': span_major,
            'span_minor': span_minor,
            'area': area,
            'tilt_deg': float(tilt_deg),
        }

    def _classify_orientation(self, tilt_deg: float) -> str:
        opts = self.options
        if tilt_deg <= opts.max_horizontal_tilt_deg:
            return self.ORIENTATION_HORIZONTAL
        if tilt_deg >= opts.min_vertical_tilt_deg:
            return self.ORIENTATION_VERTICAL
        if opts.min_inclined_tilt_deg <= tilt_deg <= opts.max_inclined_tilt_deg:
            return self.ORIENTATION_INCLINED
        return ''

    def _is_orientation_allowed(self, tilt_deg: float) -> bool:
        opts = self.options
        if opts.detect_horizontal and tilt_deg <= opts.max_horizontal_tilt_deg:
            return True
        if opts.detect_vertical and tilt_deg >= opts.min_vertical_tilt_deg:
            return True
        if opts.detect_inclined and opts.min_inclined_tilt_deg <= tilt_deg <= opts.max_inclined_tilt_deg:
            return True
        return False
