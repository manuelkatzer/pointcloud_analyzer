# -*- coding: utf-8 -*-
from dataclasses import dataclass
from typing import Generic, TypeVar


TAttributes = TypeVar('TAttributes')


@dataclass
class DetectionResult(Generic[TAttributes]):
    """Unified output for all detectors."""

    object_type: str
    object_id: int
    center_x: float
    center_y: float
    min_z: float
    max_z: float
    bbox_width: float
    bbox_depth: float
    point_count: int
    point_indices: list
    attributes: TAttributes | None = None
    geometry_points: list[tuple[float, float, float]] | None = None

    @property
    def height(self) -> float:
        return self.max_z - self.min_z
