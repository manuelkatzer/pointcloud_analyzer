# -*- coding: utf-8 -*-
import numpy as np


class CellAnalyzer:
    """Shared geometric metrics for point sets within grid cells.

    All methods are static and operate on numpy arrays.
    Reusable across all detector types.
    """

    @staticmethod
    def height(z: np.ndarray) -> float:
        """Vertical extent (max - min)."""
        return float(z.max() - z.min())

    @staticmethod
    def centroid_xy(xyz: np.ndarray) -> tuple[float, float]:
        """Mean X, Y position."""
        return float(xyz[:, 0].mean()), float(xyz[:, 1].mean())

    @staticmethod
    def diameter_p95(xyz: np.ndarray, cx: float, cy: float) -> float:
        """Diameter based on 95th percentile distance from centroid.

        Robust to outliers (top 5% ignored).
        """
        dx = xyz[:, 0] - cx
        dy = xyz[:, 1] - cy
        distances = np.sqrt(dx * dx + dy * dy)
        radius_p95 = np.percentile(distances, 95)
        return float(2.0 * radius_p95)

    @staticmethod
    def max_z_gap(z: np.ndarray) -> float:
        """Largest vertical gap between consecutive sorted Z values."""
        z_sorted = np.sort(z)
        return CellAnalyzer.max_z_gap_sorted(z_sorted)

    @staticmethod
    def max_z_gap_sorted(z_sorted: np.ndarray) -> float:
        """Largest vertical gap for an already sorted Z array."""
        if len(z_sorted) < 2:
            return 0.0
        gaps = np.diff(z_sorted)
        return float(gaps.max())

    @staticmethod
    def slenderness(height: float, diameter: float) -> float:
        """Aspect ratio: height / diameter. Higher = more column-like."""
        if diameter < 1e-9:
            return 0.0
        return height / diameter

    @staticmethod
    def bounding_box(xyz: np.ndarray) -> tuple[float, float, float, float, float, float]:
        """Returns (min_x, min_y, min_z, max_x, max_y, max_z)."""
        mins = xyz.min(axis=0)
        maxs = xyz.max(axis=0)
        return float(mins[0]), float(mins[1]), float(mins[2]), float(maxs[0]), float(maxs[1]), float(maxs[2])
