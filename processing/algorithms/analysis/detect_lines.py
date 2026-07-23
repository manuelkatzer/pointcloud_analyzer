# -*- coding: utf-8 -*-
from qgis.core import QgsProcessingParameterNumber

from ....detection.detectors.line.line_detector import LineDetector
from ....detection.detectors.line.line_options import LineDetectorOptions
from ...framework import groups
from ...framework.detection_algorithm import BaseDetectionAlgorithm, DetectionAlgorithmDefinition
from .line_schema import LineCandidateDebugWriter, LineDetectionSchema


class DetectLinesAlgorithm(BaseDetectionAlgorithm):
    ALGORITHM_ID = 'detectlines'
    DISPLAY_NAME = 'Linienartige Strukturen erkennen'
    GROUP_ID, GROUP_NAME = groups.DETECTION
    SHORT_HELP = (
        'Erkennt einzelne Liniensegmente pro Rasterzelle und Z-Band '
        'in einer LAS/LAZ-Punktwolke. Der Höhenfilter arbeitet auf relativer Höhe '
        'über lokal geschätztem Boden.'
    )

    RADIUS = 'RADIUS'
    BAND_HEIGHT = 'BAND_HEIGHT'
    MIN_LINEARITY = 'MIN_LINEARITY'
    MIN_Z = 'MIN_Z'
    MAX_Z = 'MAX_Z'

    _DEFINITION = DetectionAlgorithmDefinition(
        key='line',
        display_name='Linien-Erkennung',
        options_type=LineDetectorOptions,
        detector_factory=LineDetector,
        schema=LineDetectionSchema(),
        default_output_name='Linien',
        debug_enabled_by_default=False,
        debug_writer=LineCandidateDebugWriter(),
    )

    def definition(self) -> DetectionAlgorithmDefinition:
        return self._DEFINITION

    def build_parameters(self):
        defaults = self._default_options()

        self.addParameter(
            QgsProcessingParameterNumber(
                self.RADIUS,
                self.tr('Zell-Radius (m)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.radius,
                minValue=0.01,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.BAND_HEIGHT,
                self.tr('Z-Bandhöhe (m)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.band_height,
                minValue=0.01,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MIN_LINEARITY,
                self.tr('Minimale Linearität'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.min_linearity,
                minValue=0.0,
                maxValue=1.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MIN_Z,
                self.tr('Minimale relative Höhe über Boden (m, 0 = deaktiviert)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.min_z,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MAX_Z,
                self.tr('Maximale relative Höhe über Boden (m, 0 = deaktiviert)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.max_z,
            )
        )

    def options_from_parameters(self, parameters, context):
        return LineDetectorOptions(
            radius=self.parameterAsDouble(parameters, self.RADIUS, context),
            band_height=self.parameterAsDouble(parameters, self.BAND_HEIGHT, context),
            min_linearity=self.parameterAsDouble(parameters, self.MIN_LINEARITY, context),
            min_z=self.parameterAsDouble(parameters, self.MIN_Z, context),
            max_z=self.parameterAsDouble(parameters, self.MAX_Z, context),
        )

    def log_detection_start(self, options, feedback):
        feedback.pushInfo('Starte Linien-Erkennung pro Zelle/Z-Band...')
        if options.min_z > 0.0 or options.max_z > 0.0:
            z_min_label = options.min_z if options.min_z > 0.0 else '-inf'
            z_max_label = options.max_z if options.max_z > 0.0 else '+inf'
            feedback.pushInfo(
                f'  Relativer Höhenfilter aktiv: {z_min_label}m bis {z_max_label}m über lokalem Boden'
            )
        feedback.pushInfo(
            f'  Parameter: Radius={options.radius}m, '
            f'Bandhöhe={options.band_height}m, '
            f'MinLinearität={options.min_linearity}'
        )

    def log_detection_complete(self, results, feedback):
        feedback.pushInfo(f'{len(results)} Liniensegment(e) erkannt')

    @staticmethod
    def _default_options() -> LineDetectorOptions:
        return LineDetectorOptions(
            radius=0.2,
            band_height=0.2,
            min_linearity=0.7,
            min_z=0.0,
            max_z=0.0,
        )
