# -*- coding: utf-8 -*-
from qgis.core import QgsProcessingParameterBoolean, QgsProcessingParameterNumber

from ....detection.detectors.plane.plane_detector import PlaneDetector
from ....detection.detectors.plane.plane_options import PlaneDetectorOptions
from ...framework import groups
from ...framework.detection_algorithm import BaseDetectionAlgorithm, DetectionAlgorithmDefinition
from .plane_schema import PlaneCandidateDebugWriter, PlaneDetectionSchema


class DetectPlanesAlgorithm(BaseDetectionAlgorithm):
    ALGORITHM_ID = 'detectplanes'
    DISPLAY_NAME = 'Flächen erkennen'
    GROUP_ID, GROUP_NAME = groups.DETECTION
    SHORT_HELP = (
        'Erkennt planare, flächenartige Strukturen in einer LAS/LAZ-Punktwolke '
        'über lokale Ebenenfits, Nachbarschafts-Clustering und Cluster-Validierung.'
    )

    GRID_SIZE = 'GRID_SIZE'
    DETECT_HORIZONTAL = 'DETECT_HORIZONTAL'
    DETECT_VERTICAL = 'DETECT_VERTICAL'
    DETECT_INCLINED = 'DETECT_INCLINED'
    MAX_HORIZONTAL_TILT_DEG = 'MAX_HORIZONTAL_TILT_DEG'
    MIN_VERTICAL_TILT_DEG = 'MIN_VERTICAL_TILT_DEG'
    MIN_INCLINED_TILT_DEG = 'MIN_INCLINED_TILT_DEG'
    MAX_INCLINED_TILT_DEG = 'MAX_INCLINED_TILT_DEG'
    MIN_POINT_COUNT = 'MIN_POINT_COUNT'
    MIN_PLANARITY = 'MIN_PLANARITY'
    MAX_PLANE_RMS = 'MAX_PLANE_RMS'
    MAX_THICKNESS = 'MAX_THICKNESS'
    MIN_SPAN_MAJOR = 'MIN_SPAN_MAJOR'
    MIN_SPAN_MINOR = 'MIN_SPAN_MINOR'
    MIN_AREA = 'MIN_AREA'
    MAX_NORMAL_ANGLE_DEG = 'MAX_NORMAL_ANGLE_DEG'
    MAX_PLANE_OFFSET = 'MAX_PLANE_OFFSET'
    MIN_CLUSTER_AREA = 'MIN_CLUSTER_AREA'
    XY_MARGIN = 'XY_MARGIN'
    Z_MARGIN = 'Z_MARGIN'

    _DEFINITION = DetectionAlgorithmDefinition(
        key='plane',
        display_name='Flächen-Erkennung',
        options_type=PlaneDetectorOptions,
        detector_factory=PlaneDetector,
        schema=PlaneDetectionSchema(),
        default_output_name='Flächen',
        debug_enabled_by_default=False,
        debug_writer=PlaneCandidateDebugWriter(),
        debug_output_name='Debug: Flächen-Kandidaten',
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
                minValue=0.05,
            )
        )
        self.addParameter(
            QgsProcessingParameterBoolean(
                self.DETECT_HORIZONTAL,
                self.tr('Horizontale Flächen erkennen'),
                defaultValue=defaults.detect_horizontal,
            )
        )
        self.addParameter(
            QgsProcessingParameterBoolean(
                self.DETECT_VERTICAL,
                self.tr('Vertikale Flächen erkennen'),
                defaultValue=defaults.detect_vertical,
            )
        )
        self.addParameter(
            QgsProcessingParameterBoolean(
                self.DETECT_INCLINED,
                self.tr('Geneigte Flächen erkennen'),
                defaultValue=defaults.detect_inclined,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MAX_HORIZONTAL_TILT_DEG,
                self.tr('Maximale Neigung für horizontale Flächen (Grad)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.max_horizontal_tilt_deg,
                minValue=0.0,
                maxValue=90.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MIN_VERTICAL_TILT_DEG,
                self.tr('Minimale Neigung für vertikale Flächen (Grad)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.min_vertical_tilt_deg,
                minValue=0.0,
                maxValue=90.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MIN_INCLINED_TILT_DEG,
                self.tr('Minimale Neigung für geneigte Flächen (Grad)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.min_inclined_tilt_deg,
                minValue=0.0,
                maxValue=90.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MAX_INCLINED_TILT_DEG,
                self.tr('Maximale Neigung für geneigte Flächen (Grad)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.max_inclined_tilt_deg,
                minValue=0.0,
                maxValue=90.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MIN_POINT_COUNT,
                self.tr('Minimale Punktanzahl'),
                type=QgsProcessingParameterNumber.Integer,
                defaultValue=defaults.min_point_count,
                minValue=3,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MIN_PLANARITY,
                self.tr('Minimale Planarität'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.min_planarity,
                minValue=0.0,
                maxValue=1.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MAX_PLANE_RMS,
                self.tr('Maximale RMS-Abweichung zur Ebene (m)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.max_plane_rms,
                minValue=0.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MAX_THICKNESS,
                self.tr('Maximale Schichtdicke (m)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.max_thickness,
                minValue=0.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MIN_SPAN_MAJOR,
                self.tr('Minimale Hauptausdehnung (m)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.min_span_major,
                minValue=0.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MIN_SPAN_MINOR,
                self.tr('Minimale Neben-Ausdehnung (m)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.min_span_minor,
                minValue=0.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MIN_AREA,
                self.tr('Minimale Flächenabschätzung pro Zelle (m2)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.min_area,
                minValue=0.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MAX_NORMAL_ANGLE_DEG,
                self.tr('Maximale Normalenabweichung zwischen Nachbarzellen (Grad)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.max_normal_angle_deg,
                minValue=0.0,
                maxValue=90.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MAX_PLANE_OFFSET,
                self.tr('Maximaler Ebenenversatz zwischen Nachbarzellen (m)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.max_plane_offset,
                minValue=0.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MIN_CLUSTER_AREA,
                self.tr('Minimale Flächenabschätzung pro Cluster (m2)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.min_cluster_area,
                minValue=0.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.XY_MARGIN,
                self.tr('XY-Rand (m)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.xy_margin,
                minValue=0.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.Z_MARGIN,
                self.tr('Z-Rand (m)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.z_margin,
                minValue=0.0,
            )
        )

    def options_from_parameters(self, parameters, context):
        return PlaneDetectorOptions(
            grid_size=self.parameterAsDouble(parameters, self.GRID_SIZE, context),
            detect_horizontal=self.parameterAsBool(parameters, self.DETECT_HORIZONTAL, context),
            detect_vertical=self.parameterAsBool(parameters, self.DETECT_VERTICAL, context),
            detect_inclined=self.parameterAsBool(parameters, self.DETECT_INCLINED, context),
            max_horizontal_tilt_deg=self.parameterAsDouble(parameters, self.MAX_HORIZONTAL_TILT_DEG, context),
            min_vertical_tilt_deg=self.parameterAsDouble(parameters, self.MIN_VERTICAL_TILT_DEG, context),
            min_inclined_tilt_deg=self.parameterAsDouble(parameters, self.MIN_INCLINED_TILT_DEG, context),
            max_inclined_tilt_deg=self.parameterAsDouble(parameters, self.MAX_INCLINED_TILT_DEG, context),
            min_point_count=self.parameterAsInt(parameters, self.MIN_POINT_COUNT, context),
            min_planarity=self.parameterAsDouble(parameters, self.MIN_PLANARITY, context),
            max_plane_rms=self.parameterAsDouble(parameters, self.MAX_PLANE_RMS, context),
            max_thickness=self.parameterAsDouble(parameters, self.MAX_THICKNESS, context),
            min_span_major=self.parameterAsDouble(parameters, self.MIN_SPAN_MAJOR, context),
            min_span_minor=self.parameterAsDouble(parameters, self.MIN_SPAN_MINOR, context),
            min_area=self.parameterAsDouble(parameters, self.MIN_AREA, context),
            max_normal_angle_deg=self.parameterAsDouble(parameters, self.MAX_NORMAL_ANGLE_DEG, context),
            max_plane_offset=self.parameterAsDouble(parameters, self.MAX_PLANE_OFFSET, context),
            min_cluster_area=self.parameterAsDouble(parameters, self.MIN_CLUSTER_AREA, context),
            xy_margin=self.parameterAsDouble(parameters, self.XY_MARGIN, context),
            z_margin=self.parameterAsDouble(parameters, self.Z_MARGIN, context),
        )

    def log_detection_start(self, options, feedback):
        feedback.pushInfo('Starte Flächen-Erkennung...')
        feedback.pushInfo(
            f'  Orientierung: horizontal={options.detect_horizontal}, '
            f'vertikal={options.detect_vertical}, '
            f'geneigt={options.detect_inclined}'
        )
        feedback.pushInfo(
            f'  Winkel: horizontal<={options.max_horizontal_tilt_deg}deg, '
            f'geneigt={options.min_inclined_tilt_deg}..{options.max_inclined_tilt_deg}deg, '
            f'vertikal>={options.min_vertical_tilt_deg}deg'
        )
        feedback.pushInfo(
            f'  Parameter: Planarität>={options.min_planarity}, '
            f'RMS<={options.max_plane_rms}m, '
            f'Dicke<={options.max_thickness}m, '
            f'Fläche/Zelle>={options.min_area}m2'
        )

    def log_detection_complete(self, results, feedback):
        feedback.pushInfo(f'{len(results)} Fläche(n) erkannt')

    @staticmethod
    def _default_options() -> PlaneDetectorOptions:
        return PlaneDetectorOptions()
