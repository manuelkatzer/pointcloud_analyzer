# -*- coding: utf-8 -*-
from qgis.PyQt.QtCore import QThread, pyqtSignal
import numpy as np

from ..processing.framework.pointcloud_source import PointCloudSource, PointCloudSourceError


class PointcloudLoaderThread(QThread):
    """Loads LAS/LAZ files in a background thread using the shared point cloud loader."""

    progress = pyqtSignal(int)
    finished_loading = pyqtSignal(object)
    error_occurred = pyqtSignal(str)

    def __init__(
        self,
        file_path,
        max_points=None,
        bounds=None,
        include_rgb=True,
        layer_id=None,
        parent=None,
    ):
        super().__init__(parent)
        self.file_path = file_path
        self.max_points = max_points
        self.bounds = bounds
        self.include_rgb = include_rgb
        self.layer_id = layer_id
        self._is_cancelled = False

    def cancel(self):
        self._is_cancelled = True

    def run(self):
        try:
            self.progress.emit(10)
            if self.include_rgb:
                data, load_info = PointCloudSource.load_xyz_rgb(
                    self.file_path,
                    bounds=self.bounds,
                    max_points=self.max_points,
                )
            else:
                data, load_info = PointCloudSource.load_xyz(
                    self.file_path,
                    bounds=self.bounds,
                    max_points=self.max_points,
                )

            if self._is_cancelled:
                return

            self.progress.emit(90)
            xyz = data.xyz
            rgb = data.rgb
            if rgb is not None:
                rgb = rgb.astype(np.float32, copy=False)
                if rgb.size and float(np.max(rgb)) > 1.0:
                    rgb /= 255.0

            original_count = int(data.point_count or len(xyz))
            xyz, rgb = self._sample_to_target(xyz, rgb)

            result = {
                'xyz': xyz,
                'rgb': rgb,
                'has_rgb': rgb is not None,
                'point_count': original_count,
                'file_path': self.file_path,
                'sampled_for_display': original_count > len(xyz),
                'layer_id': self.layer_id,
                'load_mode': load_info.mode,
            }
            self.progress.emit(100)
            self.finished_loading.emit(result)
        except PointCloudSourceError as exc:
            self.error_occurred.emit(str(exc))
        except Exception as exc:
            self.error_occurred.emit(str(exc))

    def _target_points(self, total_points):
        if self.max_points is None or self.max_points <= 0:
            return None
        if total_points > 0:
            return min(int(self.max_points), total_points)
        return int(self.max_points)

    def _sample_to_target(self, xyz, rgb):
        target_points = self._target_points(len(xyz))
        if target_points is None or len(xyz) <= target_points:
            return xyz, rgb

        # Use a deterministic spread over the full point set instead of taking
        # the first N points; LAS/LAZ files are often spatially ordered.
        indices = np.linspace(0, len(xyz) - 1, num=target_points, dtype=np.int64)
        sampled_xyz = xyz[indices]
        sampled_rgb = rgb[indices] if rgb is not None else None
        return sampled_xyz, sampled_rgb
