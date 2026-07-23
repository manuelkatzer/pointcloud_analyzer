# -*- coding: utf-8 -*-
from qgis.core import QgsProcessingParameterNumber

from ....detection.detectors.column.column_detector import ColumnDetector
from ....detection.detectors.column.column_options import ColumnDetectorOptions
from ...framework import groups
from ...framework.detection_algorithm import BaseDetectionAlgorithm, DetectionAlgorithmDefinition
from .column_schema import ColumnCandidateDebugWriter, ColumnDetectionSchema


class DetectColumnsAlgorithm(BaseDetectionAlgorithm):
    ALGORITHM_ID = 'detectcolumns'
    DISPLAY_NAME = 'Masten erkennen'
    GROUP_ID, GROUP_NAME = groups.DETECTION
    SHORT_HELP = (
        'Erkennt Masten, Pfosten und Lichtmasten '
        'in einer LAS/LAZ-Punktwolke mittels geometrischer Analyse.'
    )

    GRID_SIZE = 'GRID_SIZE'
    MIN_POINT_COUNT = 'MIN_POINT_COUNT'
    MIN_HEIGHT = 'MIN_HEIGHT'
    MAX_DIAMETER = 'MAX_DIAMETER'
    MIN_SLENDERNESS = 'MIN_SLENDERNESS'
    MAX_SLENDERNESS = 'MAX_SLENDERNESS'
    MAX_Z_GAP = 'MAX_Z_GAP'
    MAX_CLUSTER_WIDTH = 'MAX_CLUSTER_WIDTH'
    MAX_CENTER_DRIFT = 'MAX_CENTER_DRIFT'
    MAX_RADIUS_VARIATION = 'MAX_RADIUS_VARIATION'
    MAX_SURROUNDING_OCCUPANCY = 'MAX_SURROUNDING_OCCUPANCY'
    SURROUNDING_RADIUS_FACTOR = 'SURROUNDING_RADIUS_FACTOR'
    XY_MARGIN = 'XY_MARGIN'
    Z_MARGIN = 'Z_MARGIN'

    _DEFINITION = DetectionAlgorithmDefinition(
        key='column',
        display_name='Masten-Erkennung',
        options_type=ColumnDetectorOptions,
        detector_factory=ColumnDetector,
        schema=ColumnDetectionSchema(),
        default_output_name='Masten',
        debug_enabled_by_default=False,
        debug_writer=ColumnCandidateDebugWriter(),
    )

    def definition(self) -> DetectionAlgorithmDefinition:
        return self._DEFINITION

    def build_parameters(self):
        defaults = self._default_options()

        self.addParameter(
            QgsProcessingParameterNumber(
                self.GRID_SIZE,
                self.tr('Rastergröße (m)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.grid_size,
                minValue=0.01,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MIN_POINT_COUNT,
                self.tr('Minimale Punktanzahl'),
                type=QgsProcessingParameterNumber.Integer,
                defaultValue=defaults.min_point_count,
                minValue=1,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MIN_HEIGHT,
                self.tr('Minimale Höhe (m)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.min_height,
                minValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MAX_DIAMETER,
                self.tr('Maximaler Durchmesser (m)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.max_diameter,
                minValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MIN_SLENDERNESS,
                self.tr('Minimale Schlankheit'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.min_slenderness,
                minValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MAX_SLENDERNESS,
                self.tr('Maximale Schlankheit (0 = deaktiviert)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.max_slenderness,
                minValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MAX_Z_GAP,
                self.tr('Maximaler Z-Gap (m)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.max_z_gap,
                minValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MAX_CLUSTER_WIDTH,
                self.tr('Maximale Clusterbreite (m)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.max_cluster_width,
                minValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MAX_CENTER_DRIFT,
                self.tr('Maximale Achsabweichung (m)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.max_center_drift,
                minValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MAX_RADIUS_VARIATION,
                self.tr('Maximale Radiusvariation (m)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.max_radius_variation,
                minValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MAX_SURROUNDING_OCCUPANCY,
                self.tr('Maximale Umgebungsbelegung (0 = deaktiviert)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.max_surrounding_occupancy,
                minValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.SURROUNDING_RADIUS_FACTOR,
                self.tr('Umgebungsring-Faktor'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.surrounding_radius_factor,
                minValue=1.01,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.XY_MARGIN,
                self.tr('XY-Rand (m)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.xy_margin,
                minValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.Z_MARGIN,
                self.tr('Z-Rand (m)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.z_margin,
                minValue=0,
            )
        )

    def options_from_parameters(self, parameters, context):
        return ColumnDetectorOptions(
            grid_size=self.parameterAsDouble(parameters, self.GRID_SIZE, context),
            min_point_count=self.parameterAsInt(parameters, self.MIN_POINT_COUNT, context),
            min_height=self.parameterAsDouble(parameters, self.MIN_HEIGHT, context),
            max_diameter=self.parameterAsDouble(parameters, self.MAX_DIAMETER, context),
            min_slenderness=self.parameterAsDouble(parameters, self.MIN_SLENDERNESS, context),
            max_slenderness=self.parameterAsDouble(parameters, self.MAX_SLENDERNESS, context),
            max_z_gap=self.parameterAsDouble(parameters, self.MAX_Z_GAP, context),
            max_cluster_width=self.parameterAsDouble(parameters, self.MAX_CLUSTER_WIDTH, context),
            max_center_drift=self.parameterAsDouble(parameters, self.MAX_CENTER_DRIFT, context),
            max_radius_variation=self.parameterAsDouble(parameters, self.MAX_RADIUS_VARIATION, context),
            max_surrounding_occupancy=self.parameterAsDouble(parameters, self.MAX_SURROUNDING_OCCUPANCY, context),
            surrounding_radius_factor=self.parameterAsDouble(parameters, self.SURROUNDING_RADIUS_FACTOR, context),
            xy_margin=self.parameterAsDouble(parameters, self.XY_MARGIN, context),
            z_margin=self.parameterAsDouble(parameters, self.Z_MARGIN, context),
        )

    def log_detection_start(self, options, feedback):
        feedback.pushInfo('Starte Masten-Erkennung...')
        feedback.pushInfo(
            f'  Parameter: Höhe>={options.min_height}m, '
            f'Durchmesser<={options.max_diameter}m, '
            f'Schlankheit>={options.min_slenderness}, '
            f'Umgebung<={options.max_surrounding_occupancy if options.max_surrounding_occupancy > 0 else "deaktiviert"}'
        )
    def log_detection_complete(self, results, feedback):
        feedback.pushInfo(f'{len(results)} Masten erkannt')

    @staticmethod
    def _default_options() -> ColumnDetectorOptions:
        return ColumnDetectorOptions(
            grid_size=0.5,
            min_point_count=15,
            min_height=7.0,
            max_diameter=7.0,
            min_slenderness=3.5,
            max_slenderness=0.0,
            max_z_gap=1.0,
            max_cluster_width=5.5,
            max_center_drift=2.5,
            max_radius_variation=2.0,
            max_surrounding_occupancy=0.5,
            surrounding_radius_factor=2.0,
            xy_margin=0.1,
            z_margin=0.05,
        )
