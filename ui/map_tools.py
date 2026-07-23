# -*- coding: utf-8 -*-
"""Map tools for interactive box placement and repositioning."""

from qgis.PyQt.QtCore import pyqtSignal, Qt
from qgis.PyQt.QtGui import QCursor
from qgis.core import QgsMessageLog, Qgis
from qgis.gui import QgsMapToolEmitPoint


class BoxPlacementMapTool(QgsMapToolEmitPoint):
    """Map tool for placing/repositioning boxes via 2D map click."""

    point_picked = pyqtSignal(object, str)

    def __init__(self, canvas):
        super().__init__(canvas)
        self._mode = 'add'
        self.setCursor(QCursor(Qt.CrossCursor))
        QgsMessageLog.logMessage(
            'BoxPlacementMapTool created', 'PointcloudAnalyzer', Qgis.Info,
        )

    @property
    def mode(self):
        return self._mode

    @mode.setter
    def mode(self, value):
        self._mode = value

    def activate(self):
        super().activate()
        QgsMessageLog.logMessage(
            f'BoxPlacementMapTool activated, isActive={self.isActive()}',
            'PointcloudAnalyzer', Qgis.Info,
        )

    def canvasPressEvent(self, e):
        QgsMessageLog.logMessage(
            f'canvasPressEvent! button={e.button()}',
            'PointcloudAnalyzer', Qgis.Info,
        )
        if e.button() == Qt.LeftButton:
            point = self.toMapCoordinates(e.pos())
            QgsMessageLog.logMessage(
                f'Emitting point_picked: {point.x():.1f},{point.y():.1f}',
                'PointcloudAnalyzer', Qgis.Info,
            )
            self.point_picked.emit(point, self._mode)

    def canvasReleaseEvent(self, e):
        QgsMessageLog.logMessage(
            f'canvasReleaseEvent! button={e.button()}',
            'PointcloudAnalyzer', Qgis.Info,
        )

    def canvasMoveEvent(self, e):
        pass  # just to confirm we receive ANY events
