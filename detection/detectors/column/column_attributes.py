# -*- coding: utf-8 -*-
from dataclasses import dataclass


@dataclass(frozen=True)
class ColumnDetectionAttributes:
    diameter: float
    slenderness: float
    max_z_gap: float
    axis_drift: float
    radius_variation: float
    surrounding_occupancy: float
