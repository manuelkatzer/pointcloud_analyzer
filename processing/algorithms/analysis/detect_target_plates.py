# -*- coding: utf-8 -*-
"""Processing algorithm: target plate detection (Zieltafeln) with CNN + body fit."""


from qgis.PyQt.QtCore import QVariant
from qgis.core import (
    QgsField,
    QgsFields,
    QgsFeature,
    QgsGeometry,
    QgsProcessing,
    QgsProcessingException,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterFeatureSink,
    QgsProcessingParameterFile,
    QgsProcessingParameterMultipleLayers,
    QgsProcessingParameterNumber,
    QgsWkbTypes,
)

from ....detection.detectors.targetplate.target_plate_detector import (
    TargetPlateDetector,
    TargetPlateError,
)
from ....detection.detectors.targetplate.target_plate_options import TargetPlateOptions
from ...framework import groups
from ...framework.base_algorithm import BaseProcessingAlgorithm
from ...framework.bundled_models import bundled_model as _bundled_model
from ...framework.feature_source import require_pointcloud_layers


def _polygon_z_wkt(center, half, z) -> str:
    cx, cy = center[0], center[1]
    return (
        f'PolygonZ (('
        f'{cx - half} {cy - half} {z}, '
        f'{cx + half} {cy - half} {z}, '
        f'{cx + half} {cy + half} {z}, '
        f'{cx - half} {cy + half} {z}, '
        f'{cx - half} {cy - half} {z}'
        f'))'
    )


class DetectTargetPlatesAlgorithm(BaseProcessingAlgorithm):
    """Three-stage target plate pipeline: intensity proposal, voxel CNN, rigid-body fit."""

    ALGORITHM_ID = 'detecttargetplates'
    DISPLAY_NAME = 'Zieltafeln erkennen (Voxel-CNN + Modellkörper-Fit)'
    GROUP_ID, GROUP_NAME = groups.DETECTION
    SHORT_HELP = (
        'Erkennt Vermessungs-Zieltafeln (~15 cm x 20 cm, retroreflektierend) in '
        'einer LAS/LAZ-Punktwolke mit Intensitäten. Stufe 1 schlägt kompakte '
        'Cluster heller Punkte vor, Stufe 2 klassifiziert jeden Kandidaten über '
        'ein 2-Kanal-Voxelgitter (0,96 m Würfel, Punktzahl + Intensität) mit dem '
        'trainierten 3D-CNN (ONNX), Stufe 3 passt den starren Modellkörper '
        '(Wand- + Fußplatte + Passpunkt-Zylinder) per Nelder-Mead ein; die '
        'Startpose liefert der optionale ONNX-Pose-Kopf (empfohlen, rettet '
        'schwierige Fälle). Ausgaben: der detektierte 1-m-Bereich (Polygon), '
        'der eingepasste Körperumriss (3D-Linien) und die exakte '
        'Passpunkt-Spitze (3D-Punkt). Ampel: Widersprechen sich CNN-Vorhersage '
        'und Modellkörper-Fit um mehr als den Diskrepanz-Schwellwert, wird der '
        'Passpunkt mit review=1 zur manuellen Prüfung geflaggt.'
    )

    INPUT = 'INPUT'
    CLASSIFIER_PATH = 'CLASSIFIER_PATH'
    POSE_MODEL_PATH = 'POSE_MODEL_PATH'
    PROBABILITY_THRESHOLD = 'PROBABILITY_THRESHOLD'
    BRIGHT_THRESHOLD = 'BRIGHT_THRESHOLD'
    PEAK_THRESHOLD = 'PEAK_THRESHOLD'
    FIT_ENABLED = 'FIT_ENABLED'
    REVIEW_DISAGREE_CM = 'REVIEW_DISAGREE_CM'
    OUTPUT_REGIONS = 'OUTPUT_REGIONS'
    OUTPUT_BODIES = 'OUTPUT_BODIES'
    OUTPUT_PASSPOINTS = 'OUTPUT_PASSPOINTS'

    def initAlgorithm(self, config=None):
        defaults = TargetPlateOptions()
        self.addParameter(
            QgsProcessingParameterMultipleLayers(
                self.INPUT, self.tr('Punktwolken-Layer'), self.pointcloud_input_type(),
            )
        )
        self.addParameter(
            QgsProcessingParameterFile(
                self.CLASSIFIER_PATH,
                self.tr('ONNX-Klassifikator (target_classifier.onnx)'),
                fileFilter='ONNX-Modelle (*.onnx)',
                defaultValue=_bundled_model('target_classifier.onnx') or None,
            )
        )
        self.addParameter(
            QgsProcessingParameterFile(
                self.POSE_MODEL_PATH,
                self.tr('ONNX-Pose-Kopf (target_pose_head.onnx, optional)'),
                fileFilter='ONNX-Modelle (*.onnx)',
                optional=True,
                defaultValue=_bundled_model('target_pose_head.onnx') or None,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.PROBABILITY_THRESHOLD,
                self.tr('Mindest-Tafelwahrscheinlichkeit (0-1)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.probability_threshold,
                minValue=0.0, maxValue=1.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.BRIGHT_THRESHOLD,
                self.tr('Intensitäts-Schwellwert heller Punkte (Stufe 1)'),
                type=QgsProcessingParameterNumber.Integer,
                defaultValue=defaults.bright_threshold,
                minValue=0, maxValue=65535,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.PEAK_THRESHOLD,
                self.tr('Sättigungs-Schwellwert: Cluster braucht einen Punkt darüber'),
                type=QgsProcessingParameterNumber.Integer,
                defaultValue=defaults.peak_threshold,
                minValue=0, maxValue=65535,
            )
        )
        self.addParameter(
            QgsProcessingParameterBoolean(
                self.FIT_ENABLED,
                self.tr('Modellkörper einpassen (Stufe 3)'),
                defaultValue=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.REVIEW_DISAGREE_CM,
                self.tr('Prüf-Ampel: Flag ab CNN-vs-Fit-Diskrepanz in cm (0 = aus)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.review_disagree_cm,
                minValue=0.0, maxValue=50.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterFeatureSink(
                self.OUTPUT_REGIONS, self.tr('Zieltafeln: 1-m-Bereiche'),
                QgsProcessing.TypeVectorPolygon,
            )
        )
        self.addParameter(
            QgsProcessingParameterFeatureSink(
                self.OUTPUT_BODIES, self.tr('Zieltafeln: gefittete Körper'),
                QgsProcessing.TypeVectorLine, optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterFeatureSink(
                self.OUTPUT_PASSPOINTS, self.tr('Zieltafeln: Passpunkte'),
                QgsProcessing.TypeVectorPoint, optional=True,
            )
        )

    # -- Schemata ----------------------------------------------------------------

    @staticmethod
    def _region_fields():
        fields = QgsFields()
        fields.append(QgsField('id', QVariant.Int))
        fields.append(QgsField('probability', QVariant.Double))
        fields.append(QgsField('center_x', QVariant.Double))
        fields.append(QgsField('center_y', QVariant.Double))
        fields.append(QgsField('center_z', QVariant.Double))
        fields.append(QgsField('min_z', QVariant.Double))
        fields.append(QgsField('max_z', QVariant.Double))
        fields.append(QgsField('bright_points', QVariant.Int))
        fields.append(QgsField('crop_points', QVariant.Int))
        fields.append(QgsField('intensity_max', QVariant.Int))
        fields.append(QgsField('extent_x', QVariant.Double))
        fields.append(QgsField('extent_y', QVariant.Double))
        fields.append(QgsField('extent_z', QVariant.Double))
        return fields

    @staticmethod
    def _body_fields():
        fields = QgsFields()
        fields.append(QgsField('id', QVariant.Int))
        fields.append(QgsField('part', QVariant.String))
        fields.append(QgsField('probability', QVariant.Double))
        fields.append(QgsField('alpha_deg', QVariant.Double))
        fields.append(QgsField('inside_count', QVariant.Int))
        fields.append(QgsField('inside_ratio', QVariant.Double))
        return fields

    @staticmethod
    def _passpoint_fields():
        fields = QgsFields()
        fields.append(QgsField('id', QVariant.Int))
        fields.append(QgsField('probability', QVariant.Double))
        fields.append(QgsField('alpha_deg', QVariant.Double))
        fields.append(QgsField('inside_ratio', QVariant.Double))
        fields.append(QgsField('disagree_cm', QVariant.Double))
        fields.append(QgsField('review', QVariant.Int))
        fields.append(QgsField('x', QVariant.Double))
        fields.append(QgsField('y', QVariant.Double))
        fields.append(QgsField('z', QVariant.Double))
        return fields

    # -- Ausfuehrung ---------------------------------------------------------------

    def processAlgorithm(self, parameters, context, feedback):
        self._registered_output_layers = []
        layers = require_pointcloud_layers(self, parameters, context, self.INPUT, 'Quell-Punktwolke')
        crs = layers[0].crs()

        options = TargetPlateOptions(
            classifier_path=self.parameterAsFile(parameters, self.CLASSIFIER_PATH, context),
            pose_model_path=self.parameterAsFile(parameters, self.POSE_MODEL_PATH, context) or '',
            probability_threshold=float(self.parameterAsDouble(parameters, self.PROBABILITY_THRESHOLD, context)),
            bright_threshold=int(self.parameterAsInt(parameters, self.BRIGHT_THRESHOLD, context)),
            peak_threshold=int(self.parameterAsInt(parameters, self.PEAK_THRESHOLD, context)),
            fit_enabled=bool(self.parameterAsBool(parameters, self.FIT_ENABLED, context)),
            review_disagree_cm=float(self.parameterAsDouble(parameters, self.REVIEW_DISAGREE_CM, context)),
        )
        try:
            detector = TargetPlateDetector(options)
        except TargetPlateError as exc:
            raise QgsProcessingException(str(exc))

        region_sink, region_id = self.create_feature_sink(
            parameters, context, self.OUTPUT_REGIONS, self._region_fields(),
            QgsWkbTypes.PolygonZ, crs,
            default_layer_name='Zieltafeln: 1-m-Bereiche', feedback=feedback,
            suppress_child_loading=True,
            configure_layer=lambda layer: layer.setCustomProperty('detection_type', 'box'),
        )
        body_sink = body_id = None
        passpoint_sink = passpoint_id = None
        if options.fit_enabled:
            body_sink, body_id = self.create_feature_sink(
                parameters, context, self.OUTPUT_BODIES, self._body_fields(),
                QgsWkbTypes.LineStringZ, crs,
                default_layer_name='Zieltafeln: gefittete Körper', feedback=feedback,
                suppress_child_loading=True,
                configure_layer=lambda layer: layer.setCustomProperty('detection_type', 'line'),
            )
            passpoint_sink, passpoint_id = self.create_feature_sink(
                parameters, context, self.OUTPUT_PASSPOINTS, self._passpoint_fields(),
                QgsWkbTypes.PointZ, crs,
                default_layer_name='Zieltafeln: Passpunkte', feedback=feedback,
                suppress_child_loading=True,
                configure_layer=lambda layer: layer.setCustomProperty('detection_type', 'point'),
            )

        feedback.pushInfo(f'Starte {self.DISPLAY_NAME}...')
        feedback.pushInfo(f'  Klassifikator: {options.classifier_path}')
        feedback.pushInfo('  Pose-Kopf: ' + (options.pose_model_path or 'keiner (PCA-Initialisierung)'))

        next_id = 1
        total = 0
        for layer_index, layer in enumerate(layers, start=1):
            if feedback.isCanceled():
                break
            feedback.pushInfo(f'Streame Punktwolke {layer_index}/{len(layers)}: {layer.source()}')
            try:
                results = detector.detect_file(layer.source(), feedback=feedback)
            except TargetPlateError as exc:
                feedback.reportError(str(exc))
                continue

            for result in results:
                result_id = next_id
                next_id += 1
                self._write_region(region_sink, result, result_id)
                if body_sink is not None and result.fitted:
                    self._write_body(body_sink, result, result_id)
                if passpoint_sink is not None and result.fitted:
                    self._write_passpoint(passpoint_sink, result, result_id)
            total += len(results)
            feedback.setProgress(int(layer_index * 100 / max(len(layers), 1)))

        feedback.pushInfo(f'{total} Zieltafel(n) erkannt')
        output = {self.OUTPUT_REGIONS: region_id}
        if body_id is not None:
            output[self.OUTPUT_BODIES] = body_id
        if passpoint_id is not None:
            output[self.OUTPUT_PASSPOINTS] = passpoint_id
        return output

    def _write_region(self, sink, result, result_id):
        feature = QgsFeature(self._region_fields())
        feature.setGeometry(QgsGeometry.fromWkt(
            _polygon_z_wkt(result.center, 0.5, result.center[2])
        ))
        feature.setAttribute('id', result_id)
        feature.setAttribute('probability', round(result.probability, 4))
        feature.setAttribute('center_x', float(result.center[0]))
        feature.setAttribute('center_y', float(result.center[1]))
        feature.setAttribute('center_z', float(result.center[2]))
        feature.setAttribute('min_z', float(result.center[2]) - 0.5)
        feature.setAttribute('max_z', float(result.center[2]) + 0.5)
        feature.setAttribute('bright_points', result.n_bright_points)
        feature.setAttribute('crop_points', result.n_crop_points)
        feature.setAttribute('intensity_max', result.intensity_max)
        feature.setAttribute('extent_x', round(result.extent[0], 3))
        feature.setAttribute('extent_y', round(result.extent[1], 3))
        feature.setAttribute('extent_z', round(result.extent[2], 3))
        sink.addFeature(feature)

    _BODY_PART_NAMES = ('Wand vorn', 'Wand hinten', 'Fuss unten', 'Fuss oben')

    def _write_body(self, sink, result, result_id):
        # Ein Feature je Umriss-Polylinie: der 3D-Viewer rendert die Vertices
        # eines Features als EINEN Linienzug, MultiLineStrings wuerden die
        # Teile faelschlich verbinden.
        for part_name, line in zip(self._BODY_PART_NAMES, result.body_outlines):
            coordinates = ', '.join(f'{p[0]} {p[1]} {p[2]}' for p in line)
            feature = QgsFeature(self._body_fields())
            feature.setGeometry(QgsGeometry.fromWkt(f'LineStringZ ({coordinates})'))
            feature.setAttribute('id', result_id)
            feature.setAttribute('part', part_name)
            feature.setAttribute('probability', round(result.probability, 4))
            feature.setAttribute('alpha_deg', round(result.alpha_deg, 1))
            feature.setAttribute('inside_count', result.inside_count)
            feature.setAttribute('inside_ratio', round(result.inside_ratio, 3))
            sink.addFeature(feature)

    def _write_passpoint(self, sink, result, result_id):
        feature = QgsFeature(self._passpoint_fields())
        point = result.passpoint
        feature.setGeometry(QgsGeometry.fromWkt(f'PointZ ({point[0]} {point[1]} {point[2]})'))
        feature.setAttribute('id', result_id)
        feature.setAttribute('probability', round(result.probability, 4))
        feature.setAttribute('alpha_deg', round(result.alpha_deg, 1))
        feature.setAttribute('inside_ratio', round(result.inside_ratio, 3))
        if result.cnn_fit_disagree_cm is not None:
            feature.setAttribute('disagree_cm', round(result.cnn_fit_disagree_cm, 2))
        feature.setAttribute('review', int(result.needs_review))
        feature.setAttribute('x', float(point[0]))
        feature.setAttribute('y', float(point[1]))
        feature.setAttribute('z', float(point[2]))
        sink.addFeature(feature)
