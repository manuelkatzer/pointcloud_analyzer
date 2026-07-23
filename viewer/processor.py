# -*- coding: utf-8 -*-
import numpy as np


class PointcloudProcessor:
    """Processes raw point cloud data for efficient 3D rendering."""

    MAX_DISPLAY_POINTS = 2_000_000

    @staticmethod
    def display_point_budget(layer_count=None, max_points=None):
        """Return the fixed display budget to apply to each layer."""
        if max_points is None:
            max_points = PointcloudProcessor.MAX_DISPLAY_POINTS
        return max(1, int(max_points))

    @staticmethod
    def downsample_if_needed(xyz, rgb=None, max_points=None):
        """Trim the display set to max_points using deterministic sampling.

        Returns (xyz_out, rgb_out, was_downsampled, original_count).
        """
        if max_points is None:
            return xyz, rgb, False, len(xyz)

        original_count = len(xyz)
        if original_count <= max_points:
            return xyz, rgb, False, original_count

        indices = np.linspace(0, original_count - 1, num=int(max_points), dtype=np.int64)
        xyz_out = xyz[indices]
        rgb_out = rgb[indices] if rgb is not None else None
        return xyz_out, rgb_out, True, original_count

    #: Layers below this size are never decimated for interaction LOD —
    #: drawing them in full is cheaper than maintaining an extra GL item.
    LOD_MIN_LAYER_POINTS = 10_000

    @classmethod
    def build_lod_indices(cls, layer_point_counts, budget):
        """Distribute an interaction budget across layers for LOD rendering.

        Returns a dict ``layer_id -> index array`` for every layer that has
        to be decimated; layers already at or under their proportional share
        (and very small layers) are omitted — they render their full item
        during interaction. Returns an empty dict when the total point count
        fits the budget.
        """
        total = sum(layer_point_counts.values())
        if budget is None or total <= budget:
            return {}

        indices_per_layer = {}
        for layer_id, count in layer_point_counts.items():
            if count <= cls.LOD_MIN_LAYER_POINTS:
                continue
            share = max(1, int(round(budget * count / total)))
            if share >= count:
                continue
            indices_per_layer[layer_id] = np.linspace(
                0, count - 1, num=share, dtype=np.int64,
            )
        return indices_per_layer

    @staticmethod
    def center_points(xyz):
        """Translate points so centroid is at origin. Returns (centered_float32, centroid)."""
        centroid = xyz.mean(axis=0)
        centered = (xyz - centroid).astype(np.float32)
        return centered, centroid

    @staticmethod
    def compute_colors(xyz, rgb, mode, z_limits=None):
        """Compute RGBA color array for the given mode ('rgb', 'elevation', 'single').

        Returns (N, 4) float32 array.
        """
        n = len(xyz)
        colors = np.ones((n, 4), dtype=np.float32)

        if mode == 'rgb' and rgb is not None:
            # Direct assignment casts into the target buffer without an
            # intermediate astype copy of the full RGB array.
            colors[:, 0:3] = rgb

        elif mode == 'elevation':
            z = xyz[:, 2]
            if z_limits is None:
                z_min, z_max = z.min(), z.max()
            else:
                z_min, z_max = float(z_limits[0]), float(z_limits[1])
            z_range = z_max - z_min
            if z_range == 0:
                z_range = 1.0
            t2 = np.empty(n, dtype=np.float32)
            np.multiply(z, np.float32(2.0 / z_range), out=t2, casting='unsafe')
            t2 -= np.float32(2.0 * z_min / z_range)  # t2 = 2*t
            np.clip(t2 - 0.5, 0, 1, out=colors[:, 0])
            np.clip(1.0 - np.abs(t2 - 1.0), 0, 1, out=colors[:, 1])
            np.clip(1.0 - t2, 0, 1, out=colors[:, 2])

        elif mode == 'single':
            colors[:, 0] = 0.3
            colors[:, 1] = 0.6
            colors[:, 2] = 0.9

        else:
            # Fallback: if rgb mode but no data, use elevation
            return PointcloudProcessor.compute_colors(xyz, rgb, 'elevation', z_limits=z_limits)

        return colors
