# -*- coding: utf-8 -*-
from qgis.core import QgsProcessingProvider

from .framework.registry import iter_algorithm_classes


class PointcloudProvider(QgsProcessingProvider):
    """Processing provider with an explicit algorithm registry."""

    def loadAlgorithms(self):
        for algorithm_class in iter_algorithm_classes():
            self.addAlgorithm(algorithm_class())

    def id(self):
        return 'pointcloudanalyzer'

    def name(self):
        return self.tr('Pointcloud Analyzer')

    def longName(self):
        return self.name()
