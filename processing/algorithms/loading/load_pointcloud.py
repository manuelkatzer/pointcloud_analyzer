# -*- coding: utf-8 -*-
import os

from qgis.core import (
    QgsPointCloudLayer,
    QgsProcessingContext,
    QgsProcessingException,
    QgsProcessingOutputPointCloudLayer,
    QgsProcessingParameterFile,
)

from ...framework import groups
from ...framework.base_algorithm import BaseProcessingAlgorithm


class LoadPointcloudAlgorithm(BaseProcessingAlgorithm):
    ALGORITHM_ID = 'loadpointcloud'
    DISPLAY_NAME = 'LAS/LAZ Punktwolke laden'
    GROUP_ID, GROUP_NAME = groups.LOADING
    SHORT_HELP = (
        'Lädt eine LAS- oder LAZ-Punktwolkendatei und fügt sie '
        'als Punktwolken-Layer zum Projekt hinzu.'
    )

    INPUT = 'INPUT'
    OUTPUT = 'OUTPUT'

    def processAlgorithm(self, parameters, context, feedback):
        file_path = self.parameterAsString(parameters, self.INPUT, context)

        feedback.pushInfo(f'Lade Punktwolke: {file_path}')

        layer_name = os.path.basename(file_path)
        layer = QgsPointCloudLayer(file_path, layer_name, 'pdal')

        if not layer.isValid():
            raise QgsProcessingException(
                f'Punktwolke konnte nicht geladen werden: {file_path}'
            )

        context.temporaryLayerStore().addMapLayer(layer)
        context.addLayerToLoadOnCompletion(
            layer.id(),
            QgsProcessingContext.LayerDetails(
                layer_name,
                context.project(),
                self.OUTPUT,
            ),
        )

        try:
            feedback.pushInfo(
                f'Punktwolke erfolgreich geladen: {layer.pointCount()} Punkte'
            )
        except Exception:
            feedback.pushInfo('Punktwolke erfolgreich geladen.')

        return {self.OUTPUT: layer.id()}

    def initAlgorithm(self, config=None):
        self.addParameter(
            QgsProcessingParameterFile(
                self.INPUT,
                self.tr('LAS/LAZ Datei'),
                extension='las',
                fileFilter=self.tr('Punktwolken (*.las *.laz)')
            )
        )
        self.addOutput(
            QgsProcessingOutputPointCloudLayer(
                self.OUTPUT,
                self.tr('Geladene Punktwolke'),
            )
        )
