# -*- coding: utf-8 -*-
from abc import ABC, abstractmethod

from qgis.core import QgsProcessing, QgsWkbTypes


class DetectionSchema(ABC):
    """Maps domain detection results to QGIS layer output."""

    GEOMETRY_TYPE = QgsWkbTypes.PolygonZ
    VECTOR_OUTPUT_TYPE = QgsProcessing.TypeVectorPolygon

    def geometry_type(self):
        return self.GEOMETRY_TYPE

    def vector_output_type(self):
        return self.VECTOR_OUTPUT_TYPE

    @abstractmethod
    def create_fields(self):
        """Create output layer fields."""

    @abstractmethod
    def result_to_feature(self, result, fields):
        """Map a typed detection result to a QgsFeature."""

    def configure_loaded_layer(self, layer) -> None:
        """Hook for form setup and custom layer metadata."""


class DetectionDebugWriter(ABC):
    """Optional writer for detector-specific debug outputs."""

    GEOMETRY_TYPE = QgsWkbTypes.Polygon

    def geometry_type(self):
        return self.GEOMETRY_TYPE

    @abstractmethod
    def create_fields(self):
        """Create debug layer fields."""

    @abstractmethod
    def write(self, xyz, options, sink, fields, feedback):
        """Write debug output features."""
