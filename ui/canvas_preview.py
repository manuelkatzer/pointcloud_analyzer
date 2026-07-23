# -*- coding: utf-8 -*-
"""Temporary 2D preview overlays for fast object editing feedback."""

from qgis.PyQt.QtGui import QColor
from qgis.core import QgsGeometry, QgsWkbTypes
from qgis.gui import QgsRubberBand


class CanvasPreviewController:
    """Draw transient edit previews on the 2D map canvas."""

    def __init__(self, canvas):
        self._canvas = canvas
        self._polygon_band = None

        if canvas is not None:
            self._polygon_band = QgsRubberBand(canvas, QgsWkbTypes.PolygonGeometry)
            self._polygon_band.setStrokeColor(QColor(255, 215, 0, 220))
            self._polygon_band.setFillColor(QColor(255, 215, 0, 40))
            self._polygon_band.setWidth(2)
            self._polygon_band.hide()

    def clear(self):
        if self._polygon_band is None:
            return
        self._polygon_band.reset(QgsWkbTypes.PolygonGeometry)
        self._polygon_band.hide()

    def update_polygon_geometry(self, geometry: QgsGeometry | None):
        if self._polygon_band is None:
            return
        if geometry is None or geometry.isEmpty():
            self.clear()
            return
        self._polygon_band.setToGeometry(geometry, None)
        self._polygon_band.show()
