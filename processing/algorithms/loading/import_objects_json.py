# -*- coding: utf-8 -*-
import json

from qgis.core import (
    QgsCoordinateReferenceSystem,
    QgsFeature,
    QgsGeometry,
    QgsProcessing,
    QgsProcessingException,
    QgsProcessingParameterFeatureSink,
    QgsProcessingParameterFile,
    QgsProject,
    QgsWkbTypes,
)

from ....detection.categories import ObjectCategory, OL_MastenTyp
from ....export.io import read_manifest_json
from ..analysis.column_schema import ColumnDetectionSchema
from ...framework import groups
from ...framework.base_algorithm import BaseProcessingAlgorithm


class ImportObjectsFromJsonAlgorithm(BaseProcessingAlgorithm):
    ALGORITHM_ID = 'importobjectsfromjson'
    DISPLAY_NAME = 'Objekte aus JSON/JSON5 importieren'
    GROUP_ID, GROUP_NAME = groups.LOADING
    SHORT_HELP = (
        'Importiert Objekte aus dem gemeinsamen Manifest-JSON-Format oder aus '
        'Potree-JSON5-Projektdateien und erzeugt daraus einen PolygonZ-Objekt-Layer.'
    )

    INPUT = 'INPUT'
    OUTPUT = 'OUTPUT'
    DEFAULT_OUTPUT_NAME = 'Importierte Objekte'
    INPUT_FILE_FILTER = 'JSON/JSON5 Dateien (*.json *.json5);;Alle Dateien (*.*)'

    def initAlgorithm(self, config=None):
        self.addParameter(
            QgsProcessingParameterFile(
                self.INPUT,
                self.tr('JSON/JSON5-Datei'),
                fileFilter=self.tr(self.INPUT_FILE_FILTER),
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
        file_path = self.parameterAsString(parameters, self.INPUT, context)
        feedback.pushInfo(f'Lese Objekt-Manifest: {file_path}')

        try:
            manifest = read_manifest_json(file_path)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, json.JSONDecodeError) as exc:
            raise QgsProcessingException(f'JSON/JSON5-Datei konnte nicht gelesen werden: {exc}') from exc

        schema = ColumnDetectionSchema()
        fields = schema.create_fields()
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
            configure_layer=schema.configure_loaded_layer,
        )

        total = max(len(manifest.objects), 1)
        for current, obj in enumerate(manifest.objects, start=1):
            sink.addFeature(self._object_to_feature(obj, fields))
            feedback.setProgress(int(current * 100 / total))

        feedback.pushInfo(f'{len(manifest.objects)} Objekt(e) importiert.')
        return {self.OUTPUT: dest_id}

    def _object_to_feature(self, obj, fields):
        min_x = float(obj.box.min.x)
        min_y = float(obj.box.min.y)
        min_z = float(obj.box.min.z)
        max_x = float(obj.box.max.x)
        max_y = float(obj.box.max.y)
        max_z = float(obj.box.max.z)
        width = float(obj.dimensions.width)
        depth = float(obj.dimensions.depth)
        height = max(0.0, max_z - min_z)
        diameter = max(width, depth)

        wkt = (
            f'PolygonZ (('
            f'{min_x} {min_y} {min_z}, '
            f'{max_x} {min_y} {min_z}, '
            f'{max_x} {max_y} {min_z}, '
            f'{min_x} {max_y} {min_z}, '
            f'{min_x} {min_y} {min_z}'
            f'))'
        )

        feature = QgsFeature(fields)
        feature.setGeometry(QgsGeometry.fromWkt(wkt))
        feature.setAttribute('id', int(obj.object_id))
        feature.setAttribute('category', obj.category or ObjectCategory.DEFAULT)
        feature.setAttribute('type', obj.sub_type or obj.type_name or OL_MastenTyp.DEFAULT)
        feature.setAttribute('height', float(height))
        feature.setAttribute('min_z', min_z)
        feature.setAttribute('max_z', max_z)
        feature.setAttribute('diameter', float(diameter))
        feature.setAttribute('slenderness', 0.0)
        feature.setAttribute('max_z_gap', 0.0)
        feature.setAttribute('axis_drift', 0.0)
        feature.setAttribute('radius_var', 0.0)
        feature.setAttribute('surround_occ', -1.0)
        feature.setAttribute('point_count', 0)
        return feature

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
