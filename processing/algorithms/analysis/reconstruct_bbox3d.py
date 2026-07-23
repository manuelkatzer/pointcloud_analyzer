# -*- coding: utf-8 -*-
import json

from qgis.PyQt.QtCore import QVariant
from qgis.core import (
    QgsCoordinateReferenceSystem,
    QgsFeature,
    QgsField,
    QgsFields,
    QgsGeometry,
    QgsProcessing,
    QgsProcessingException,
    QgsProcessingParameterFeatureSink,
    QgsProcessingParameterFile,
    QgsProcessingParameterNumber,
    QgsProject,
    QgsWkbTypes,
)

from ....reconstruction.bbox3d import (
    ReconstructionOptions,
    load_coco_document,
    read_reference_csv,
    reconstruct_boxes_from_coco,
)
from ....ui.detection_form import configure_detection_form
from ...framework import groups
from ...framework.base_algorithm import BaseProcessingAlgorithm


class ReconstructBbox3DAlgorithm(BaseProcessingAlgorithm):
    ALGORITHM_ID = 'reconstructbbox3d'
    DISPLAY_NAME = '3D-Objekte aus Panorama-Bounding-Boxes rekonstruieren'
    GROUP_ID, GROUP_NAME = groups.STRUCTURES
    SHORT_HELP = (
        'Rekonstruiert allgemeine axis-aligned 3D-Bounding-Boxes aus COCO-2D-Boxen '
        'und einer Panorama-reference.csv. Die Panorama-Bilder selbst werden nicht benötigt.'
    )

    COCO_JSON = 'COCO_JSON'
    REFERENCE_CSV = 'REFERENCE_CSV'
    OUTPUT = 'OUTPUT'
    MIN_OBSERVATIONS = 'MIN_OBSERVATIONS'

    DEFAULT_OUTPUT_NAME = 'Rekonstruierte 3D-Objekte'

    def initAlgorithm(self, config=None):
        self.addParameter(
            QgsProcessingParameterFile(
                self.COCO_JSON,
                self.tr('COCO-Annotationen (JSON)'),
                fileFilter=self.tr('JSON Dateien (*.json);;Alle Dateien (*.*)'),
            )
        )
        self.addParameter(
            QgsProcessingParameterFile(
                self.REFERENCE_CSV,
                self.tr('Panorama reference.csv'),
                fileFilter=self.tr('CSV Dateien (*.csv);;Alle Dateien (*.*)'),
            )
        )
        defaults = ReconstructionOptions()
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MIN_OBSERVATIONS,
                self.tr('Minimale Beobachtungen pro Objekt'),
                type=QgsProcessingParameterNumber.Integer,
                defaultValue=defaults.min_observations,
                minValue=2,
            )
        )
        self.addParameter(
            QgsProcessingParameterFeatureSink(
                self.OUTPUT,
                self.tr(self.DEFAULT_OUTPUT_NAME),
                QgsProcessing.TypeVectorPolygon,
            )
        )

    def processAlgorithm(self, parameters, context, feedback):
        coco_path = self.parameterAsString(parameters, self.COCO_JSON, context)
        reference_csv = self.parameterAsString(parameters, self.REFERENCE_CSV, context)
        if not coco_path:
            raise QgsProcessingException(self.tr('COCO-JSON ist erforderlich.'))
        if not reference_csv:
            raise QgsProcessingException(self.tr('reference.csv ist erforderlich.'))

        options = ReconstructionOptions(
            min_observations=self.parameterAsInt(parameters, self.MIN_OBSERVATIONS, context),
        )

        try:
            coco = load_coco_document(coco_path)
            references = read_reference_csv(reference_csv)
            boxes = reconstruct_boxes_from_coco(coco, references, options)
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            raise QgsProcessingException(f'Bounding-Box-Rekonstruktion fehlgeschlagen: {exc}') from exc

        fields = self._create_fields()
        self._registered_output_layers = []
        sink, dest_id = self.create_feature_sink(
            parameters,
            context,
            self.OUTPUT,
            fields,
            QgsWkbTypes.PolygonZ,
            self._output_crs(context),
            default_layer_name=self.DEFAULT_OUTPUT_NAME,
            error_message='Ausgabe-Layer konnte nicht erstellt werden.',
            feedback=feedback,
            configure_layer=self._configure_loaded_layer,
        )

        feedback.pushInfo(f'{len(references)} Panorama-Referenz(en) gelesen.')
        feedback.pushInfo(f'{len(boxes)} 3D-Objekt(e) rekonstruiert.')
        total = max(len(boxes), 1)
        for index, box in enumerate(boxes, start=1):
            if feedback.isCanceled():
                break
            sink.addFeature(self._box_to_feature(box, fields))
            feedback.setProgress(int(index * 100 / total))

        if not boxes:
            feedback.pushWarning(
                self.tr('Keine 3D-Objekte rekonstruiert. Parameter oder COCO/reference-Zuordnung prüfen.')
            )

        return {self.OUTPUT: dest_id}

    @staticmethod
    def _create_fields():
        fields = QgsFields()
        fields.append(QgsField('id', QVariant.Int))
        fields.append(QgsField('category', QVariant.String))
        fields.append(QgsField('type', QVariant.String))
        fields.append(QgsField('height', QVariant.Double))
        fields.append(QgsField('min_z', QVariant.Double))
        fields.append(QgsField('max_z', QVariant.Double))
        fields.append(QgsField('diameter', QVariant.Double))
        fields.append(QgsField('width', QVariant.Double))
        fields.append(QgsField('depth', QVariant.Double))
        fields.append(QgsField('category_id', QVariant.Int))
        fields.append(QgsField('observation_count', QVariant.Int))
        fields.append(QgsField('reprojection_error', QVariant.Double))
        fields.append(QgsField('confidence', QVariant.Double))
        fields.append(QgsField('slenderness', QVariant.Double))
        fields.append(QgsField('max_z_gap', QVariant.Double))
        fields.append(QgsField('axis_drift', QVariant.Double))
        fields.append(QgsField('radius_var', QVariant.Double))
        fields.append(QgsField('surround_occ', QVariant.Double))
        fields.append(QgsField('point_count', QVariant.Int))
        return fields

    @staticmethod
    def _box_to_feature(box, fields):
        footprint_size = float(box.diameter)
        min_x = float(box.center_x) - footprint_size / 2.0
        max_x = float(box.center_x) + footprint_size / 2.0
        min_y = float(box.center_y) - footprint_size / 2.0
        max_y = float(box.center_y) + footprint_size / 2.0
        wkt = (
            f'PolygonZ (('
            f'{min_x} {min_y} {box.min_z}, '
            f'{max_x} {min_y} {box.min_z}, '
            f'{max_x} {max_y} {box.min_z}, '
            f'{min_x} {max_y} {box.min_z}, '
            f'{min_x} {min_y} {box.min_z}'
            f'))'
        )
        feature = QgsFeature(fields)
        feature.setGeometry(QgsGeometry.fromWkt(wkt))
        feature.setAttribute('id', int(box.object_id))
        feature.setAttribute('category', str(box.category_name))
        feature.setAttribute('type', str(box.category_name))
        feature.setAttribute('height', float(box.height))
        feature.setAttribute('min_z', float(box.min_z))
        feature.setAttribute('max_z', float(box.max_z))
        feature.setAttribute('diameter', float(box.diameter))
        feature.setAttribute('width', float(box.width))
        feature.setAttribute('depth', float(box.depth))
        feature.setAttribute('category_id', int(box.category_id))
        feature.setAttribute('observation_count', int(box.observation_count))
        feature.setAttribute('reprojection_error', float(box.reprojection_error))
        feature.setAttribute('confidence', float(box.confidence))
        feature.setAttribute('slenderness', float(box.height / box.diameter) if box.diameter > 0.0 else 0.0)
        feature.setAttribute('max_z_gap', 0.0)
        feature.setAttribute('axis_drift', 0.0)
        feature.setAttribute('radius_var', 0.0)
        feature.setAttribute('surround_occ', -1.0)
        feature.setAttribute('point_count', 0)
        return feature

    @staticmethod
    def _configure_loaded_layer(layer):
        layer.setCustomProperty('detection_type', 'bbox3d')
        configure_detection_form(layer)

    @staticmethod
    def _output_crs(context):
        project = context.project() or QgsProject.instance()
        if project is not None and hasattr(project, 'crs'):
            try:
                crs = project.crs()
                if crs is not None:
                    return crs
            except Exception:
                pass
        return QgsCoordinateReferenceSystem()
