# -*- coding: utf-8 -*-
from dataclasses import dataclass


@dataclass
class ColumnDetectorOptions:
    """Configuration for the ColumnDetector."""

    # Grid
    grid_size: float = 0.5

    # Cell-level filters
    min_point_count: int = 15
    min_height: float = 7.0
    max_diameter: float = 7.0
    min_slenderness: float = 3.5
    max_slenderness: float = 0.0  # 0 = disabled
    max_z_gap: float = 0.5

    # Cluster-level filters
    max_cluster_width: float = 5.5
    max_center_drift: float = 2.5
    max_radius_variation: float = 2.0

    # Surrounding occupancy filter
    max_surrounding_occupancy: float = 0.5  # 0 = disabled
    surrounding_radius_factor: float = 2.0

    # Bounding box margin
    xy_margin: float = 0.1
    z_margin: float = 0.05

    # Slice analysis
    slice_height: float = 1.0
    min_slices: int = 3

    @classmethod
    def strict(cls) -> "ColumnDetectorOptions":
        return cls(
            min_point_count=20,
            min_height=6.0,
            max_diameter=1.0,
            min_slenderness=5.0,
            max_z_gap=0.8,
            max_cluster_width=1.5,
            max_center_drift=0.4,
            max_radius_variation=0.4,
            max_surrounding_occupancy=0.0,
            surrounding_radius_factor=3.0,
        )

    @classmethod
    def sensitive(cls) -> "ColumnDetectorOptions":
        return cls(
            min_point_count=8,
            min_height=3.0,
            max_diameter=2.5,
            min_slenderness=2.5,
            max_z_gap=1.5,
            max_cluster_width=3.0,
            max_center_drift=0.8,
            max_radius_variation=0.8,
            max_surrounding_occupancy=0.0,
            surrounding_radius_factor=3.0,
        )
