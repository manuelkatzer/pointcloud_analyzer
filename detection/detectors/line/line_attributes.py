# -*- coding: utf-8 -*-
from dataclasses import dataclass


@dataclass
class LineDetectionAttributes:
    length: float
    linearity: float
    band_index: int
    cell_x: int
    cell_y: int
