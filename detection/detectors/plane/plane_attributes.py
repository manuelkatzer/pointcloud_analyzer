# -*- coding: utf-8 -*-
from dataclasses import dataclass


@dataclass(frozen=True)
class PlaneDetectionAttributes:
    area: float
    planarity: float
    plane_rms: float
    thickness: float
    span_major: float
    span_minor: float
    tilt_deg: float
    orientation: str
    normal_x: float
    normal_y: float
    normal_z: float
