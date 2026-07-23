# -*- coding: utf-8 -*-
from dataclasses import dataclass


@dataclass(frozen=True)
class VoxelMastAttributes:
    """Per-object attributes of a voxel-CNN classified mast."""

    probability: float           # 1 - P(Hintergrund)
    p_winkelmast: float
    p_gittermast: float
    predicted_type: str          # 'Winkelmast' oder 'Gittermast'
    diameter: float
    occupied_bins: int
