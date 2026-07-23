# -*- coding: utf-8 -*-
"""Processing algorithm: mast detection with the voxel 3D-CNN (ONNX)."""

from qgis.PyQt.QtCore import QVariant
from qgis.core import (
    QgsField,
    QgsFields,
    QgsFeature,
    QgsGeometry,
    QgsProcessing,
    QgsProcessingException,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterFile,
    QgsProcessingParameterNumber,
    QgsProcessingParameterVectorLayer,
)

from ....detection.categories import ObjectCategory
from ....detection.detectors.voxelmast.voxel_mast_detector import VoxelMastDetector
from ....detection.detectors.voxelmast.voxel_mast_options import VoxelMastOptions
from ....ui.detection_form import configure_detection_form
from ...framework import groups
from ...framework.bundled_models import bundled_model as _bundled_model
from ...framework.detection_algorithm import BaseDetectionAlgorithm, DetectionAlgorithmDefinition
from ...framework.detection_schema import DetectionSchema


class VoxelMastDetectionSchema(DetectionSchema):
    """Output layer schema for voxel-CNN classified masts."""

    def create_fields(self):
        fields = QgsFields()
        fields.append(QgsField('id', QVariant.Int))
        fields.append(QgsField('category', QVariant.String))
        fields.append(QgsField('type', QVariant.String))
        fields.append(QgsField('probability', QVariant.Double))
        fields.append(QgsField('p_winkelmast', QVariant.Double))
        fields.append(QgsField('p_gittermast', QVariant.Double))
        fields.append(QgsField('height', QVariant.Double))
        fields.append(QgsField('min_z', QVariant.Double))
        fields.append(QgsField('max_z', QVariant.Double))
        fields.append(QgsField('diameter', QVariant.Double))
        fields.append(QgsField('occupied_bins', QVariant.Int))
        fields.append(QgsField('point_count', QVariant.Int))
        return fields

    def result_to_feature(self, result, fields):
        attributes = result.attributes
        half_w = result.bbox_width / 2.0
        half_d = result.bbox_depth / 2.0
        cx, cy = result.center_x, result.center_y
        z = result.min_z

        wkt = (
            f'PolygonZ (('
            f'{cx - half_w} {cy - half_d} {z}, '
            f'{cx + half_w} {cy - half_d} {z}, '
            f'{cx + half_w} {cy + half_d} {z}, '
            f'{cx - half_w} {cy + half_d} {z}, '
            f'{cx - half_w} {cy - half_d} {z}'
            f'))'
        )

        feature = QgsFeature(fields)
        feature.setGeometry(QgsGeometry.fromWkt(wkt))
        feature.setAttribute('id', int(result.object_id))
        feature.setAttribute('category', ObjectCategory.OL_MASTEN)
        feature.setAttribute('type', attributes.predicted_type if attributes else '')
        feature.setAttribute('probability', float(attributes.probability if attributes else 0.0))
        feature.setAttribute('p_winkelmast', float(attributes.p_winkelmast if attributes else 0.0))
        feature.setAttribute('p_gittermast', float(attributes.p_gittermast if attributes else 0.0))
        feature.setAttribute('height', float(result.height))
        feature.setAttribute('min_z', float(result.min_z))
        feature.setAttribute('max_z', float(result.max_z))
        feature.setAttribute('diameter', float(attributes.diameter if attributes else 0.0))
        feature.setAttribute('occupied_bins', int(attributes.occupied_bins if attributes else 0))
        feature.setAttribute('point_count', int(result.point_count))
        return feature

    def configure_loaded_layer(self, layer) -> None:
        # Same layer conventions as the geometric column detection, so the
        # 3D viewer, edit panel and attribute form work unchanged.
        layer.setCustomProperty('detection_type', 'column')
        configure_detection_form(layer)


class DetectMastsVoxelOnnxAlgorithm(BaseDetectionAlgorithm):
    ALGORITHM_ID = 'detectmastsvoxelonnx'
    DISPLAY_NAME = 'Masten erkennen und klassifizieren (Voxel-CNN)'
    GROUP_ID, GROUP_NAME = groups.DETECTION
    SHORT_HELP = (
        'Erkennt und klassifiziert Masten in einer LAS/LAZ-Punktwolke mit dem '
        'trainierten Voxel-3D-CNN (ONNX). Stufe 1 schlägt vertikal durchgängige '
        'Säulen klassisch vor (hoher Recall), Stufe 2 klassifiziert jeden '
        'Kandidaten über ein 4 m x 4 m x 12 m Voxelgitter in Hintergrund, '
        'Winkelmast oder Gittermast. Ausgabe ist ein 3D-Objektlayer mit '
        'Klassenwahrscheinlichkeiten. Optional richtet ein Achsen-Linienlayer '
        '(z.B. Gleisachse) die Voxelfenster wie im Training aus; ohne Achse '
        'wird die Hauptrichtung der Punktwolke verwendet.'
    )

    MODEL_PATH = 'MODEL_PATH'
    PROBABILITY_THRESHOLD = 'PROBABILITY_THRESHOLD'
    AXIS_LAYER = 'AXIS_LAYER'
    MIN_POINTS = 'MIN_POINTS'
    MIN_OCCUPIED_BINS = 'MIN_OCCUPIED_BINS'
    CELL_SIZE = 'CELL_SIZE'
    SUPPRESSION_RADIUS = 'SUPPRESSION_RADIUS'
    BATCH_SIZE = 'BATCH_SIZE'
    STREAMING = 'STREAMING'
    DUPLICATE_DISTANCE = 'DUPLICATE_DISTANCE'

    _DEFINITION = DetectionAlgorithmDefinition(
        key='voxelmast',
        display_name='Voxel-CNN Masten-Erkennung',
        options_type=VoxelMastOptions,
        detector_factory=VoxelMastDetector,
        schema=VoxelMastDetectionSchema(),
        default_output_name='Masten (Voxel-CNN)',
    )

    def definition(self) -> DetectionAlgorithmDefinition:
        return self._DEFINITION

    def build_parameters(self):
        defaults = VoxelMastOptions()

        self.addParameter(
            QgsProcessingParameterFile(
                self.MODEL_PATH,
                self.tr('ONNX-Modelldatei (voxel_mast_classifier.onnx)'),
                fileFilter='ONNX-Modelle (*.onnx)',
                defaultValue=_bundled_model('voxel_mast_classifier.onnx') or None,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.PROBABILITY_THRESHOLD,
                self.tr('Mindest-Mastwahrscheinlichkeit (0-1)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.probability_threshold,
                minValue=0.0,
                maxValue=1.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterVectorLayer(
                self.AXIS_LAYER,
                self.tr('Achsen-Linienlayer für die Fensterausrichtung (optional)'),
                types=[QgsProcessing.TypeVectorLine],
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MIN_POINTS,
                self.tr('Minimale Punktanzahl pro Kandidat'),
                type=QgsProcessingParameterNumber.Integer,
                defaultValue=defaults.min_points,
                minValue=1,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MIN_OCCUPIED_BINS,
                self.tr('Minimal belegte Höhen-Bins (à 0,5 m)'),
                type=QgsProcessingParameterNumber.Integer,
                defaultValue=defaults.min_occupied_bins,
                minValue=1,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.CELL_SIZE,
                self.tr('Zellgröße der Kandidatensuche (m)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.cell_size,
                minValue=0.1,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.SUPPRESSION_RADIUS,
                self.tr('Unterdrückungsradius zwischen Kandidaten (m)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.suppression_radius,
                minValue=0.1,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.BATCH_SIZE,
                self.tr('Batchgröße der CNN-Inferenz'),
                type=QgsProcessingParameterNumber.Integer,
                defaultValue=defaults.batch_size,
                minValue=1,
            )
        )
        self.addParameter(
            QgsProcessingParameterBoolean(
                self.STREAMING,
                self.tr('Speicherschonend streamen (Punktwolke nie komplett laden)'),
                defaultValue=defaults.streaming,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.DUPLICATE_DISTANCE,
                self.tr('Duplikate unterdrücken innerhalb von (m, 0 = aus)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.duplicate_distance,
                minValue=0.0,
            )
        )

    def options_from_parameters(self, parameters, context):
        model_path = self.parameterAsFile(parameters, self.MODEL_PATH, context)
        if not model_path:
            raise QgsProcessingException(
                self.tr('Bitte eine ONNX-Modelldatei auswählen.')
            )

        axis = None
        axis_layer = self.parameterAsVectorLayer(parameters, self.AXIS_LAYER, context)
        if axis_layer is not None:
            axis = self._axis_from_line_layer(axis_layer)
            if axis is None:
                raise QgsProcessingException(
                    self.tr('Der Achsen-Layer enthält keine verwendbare Linie.')
                )

        return VoxelMastOptions(
            model_path=model_path,
            probability_threshold=float(
                self.parameterAsDouble(parameters, self.PROBABILITY_THRESHOLD, context)
            ),
            min_points=int(self.parameterAsInt(parameters, self.MIN_POINTS, context)),
            min_occupied_bins=int(
                self.parameterAsInt(parameters, self.MIN_OCCUPIED_BINS, context)
            ),
            cell_size=float(self.parameterAsDouble(parameters, self.CELL_SIZE, context)),
            suppression_radius=float(
                self.parameterAsDouble(parameters, self.SUPPRESSION_RADIUS, context)
            ),
            batch_size=int(self.parameterAsInt(parameters, self.BATCH_SIZE, context)),
            axis=axis,
            streaming=bool(self.parameterAsBool(parameters, self.STREAMING, context)),
            duplicate_distance=float(
                self.parameterAsDouble(parameters, self.DUPLICATE_DISTANCE, context)
            ),
        )

    @staticmethod
    def _axis_from_line_layer(layer):
        """First/last vertex of the longest line feature as straight axis."""
        best = None
        best_length = 0.0
        for feature in layer.getFeatures():
            geometry = feature.geometry()
            if geometry is None or geometry.isEmpty():
                continue
            try:
                length = float(geometry.length())
            except Exception:
                continue
            if length <= best_length:
                continue
            vertices = list(geometry.vertices())
            if len(vertices) < 2:
                continue
            best_length = length
            best = (
                (float(vertices[0].x()), float(vertices[0].y())),
                (float(vertices[-1].x()), float(vertices[-1].y())),
            )
        return best

    def log_detection_start(self, options, feedback):
        feedback.pushInfo(f'Starte {self.DISPLAY_NAME}...')
        feedback.pushInfo(f'  Modell: {options.model_path}')
        feedback.pushInfo(f'  Schwelle: {options.probability_threshold}')
        feedback.pushInfo(
            '  Achse: '
            + ('aus Linienlayer' if options.axis is not None else 'Hauptrichtung der Punktwolke')
        )
