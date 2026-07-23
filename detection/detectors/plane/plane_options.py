# -*- coding: utf-8 -*-
from dataclasses import dataclass


@dataclass
class PlaneDetectorOptions:
    """Configuration for planar surface detection."""

    grid_size: float = 1.0

    # Orientation filtering
    detect_horizontal: bool = True
    detect_vertical: bool = True
    detect_inclined: bool = True
    max_horizontal_tilt_deg: float = 20.0
    min_vertical_tilt_deg: float = 70.0
    min_inclined_tilt_deg: float = 20.0
    max_inclined_tilt_deg: float = 70.0

    # Cell-level filters
    min_point_count: int = 20
    min_planarity: float = 0.45
    max_plane_rms: float = 0.08
    max_thickness: float = 0.20
    min_span_major: float = 0.6
    min_span_minor: float = 0.3
    min_area: float = 0.3

    # Cluster compatibility
    max_normal_angle_deg: float = 12.0
    max_plane_offset: float = 0.25

    # Cluster-level filters
    min_cluster_area: float = 1.0

    # Bounding box margin
    xy_margin: float = 0.1
    z_margin: float = 0.05
