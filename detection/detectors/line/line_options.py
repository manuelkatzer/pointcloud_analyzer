# -*- coding: utf-8 -*-
from dataclasses import dataclass


@dataclass
class LineDetectorOptions:
    """Configuration for the per-cell LineDetector."""

    radius: float = 0.2
    band_height: float = 0.2
    min_linearity: float = 0.7
    min_z: float = 0.0
    max_z: float = 0.0
