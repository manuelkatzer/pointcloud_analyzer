# -*- coding: utf-8 -*-
import math

from qgis.PyQt.QtCore import QVariant
from qgis.core import (
    QgsFeature,
    QgsFeatureSink,
    QgsField,
    QgsFields,
    QgsGeometry,
    QgsProcessing,
    QgsProcessingException,
    QgsProcessingParameterFeatureSink,
    QgsProcessingParameterVectorLayer,
    QgsWkbTypes,
)

from ...framework import groups
from ...framework.base_algorithm import BaseProcessingAlgorithm
from ...framework.feature_source import require_non_empty_features, require_vector_layer


class Explode3DLinesAlgorithm(BaseProcessingAlgorithm):
    ALGORITHM_ID = 'explode3dlines'
    DISPLAY_NAME = '3D-Linien sprengen'
    GROUP_ID, GROUP_NAME = groups.EDITING
    SHORT_HELP = (
        'Zerlegt einen Linien-Layer in einzelne 3D-Segmente zwischen aufeinanderfolgenden Vertices. '
        'Die Originalattribute werden pro Segment übernommen und um Segmentmetadaten ergänzt.'
    )

    INPUT = 'INPUT'
    OUTPUT = 'OUTPUT'
    DEFAULT_OUTPUT_NAME = 'Gesprengte 3D-Linien'
    _EPSILON = 1e-9

    def initAlgorithm(self, config=None):
        self.addParameter(
            QgsProcessingParameterVectorLayer(
                self.INPUT,
                self.tr('3D-Linien-Layer'),
                [QgsProcessing.TypeVectorLine],
            )
        )
        self.addParameter(
            QgsProcessingParameterFeatureSink(
                self.OUTPUT,
                self.tr('3D-Segmente'),
                QgsProcessing.TypeVectorLine,
            )
        )

    def processAlgorithm(self, parameters, context, feedback):
        layer = require_vector_layer(self, parameters, context, self.INPUT, '3D-Linien-Layer')
        features = require_non_empty_features(self, layer, '3D-Linien')

        fields = self._create_output_fields(layer.fields())
        sink, dest_id = self.parameterAsSink(
            parameters,
            self.OUTPUT,
            context,
            fields,
            self._linez_wkb_type(),
            layer.crs(),
        )
        if sink is None:
            raise QgsProcessingException(self.tr('Ausgabe-Sink konnte nicht erstellt werden.'))

        self._output_dest_id = dest_id
        self._output_layer_name = self.resolve_output_layer_name(
            parameters,
            context,
            self.OUTPUT,
            dest_id,
            default_layer_name=self.DEFAULT_OUTPUT_NAME,
            input_layer_name=layer.name(),
        )
        if self._output_layer_name:
            self.set_layer_load_name(context, dest_id, self._output_layer_name)
        self.suppress_temporary_child_output_loading(parameters, context, feedback, self.OUTPUT, dest_id)

        created = 0
        skipped = 0
        total = max(len(features), 1)

        for feature_index, feature in enumerate(features, start=1):
            if feedback.isCanceled():
                break

            created_before = created
            for part_index, vertices in enumerate(self._geometry_parts_as_vertices(feature)):
                if len(vertices) < 2:
                    continue

                for segment_index in range(1, len(vertices)):
                    start = vertices[segment_index - 1]
                    end = vertices[segment_index]
                    length_3d = self._distance_3d(start, end)
                    if length_3d <= self._EPSILON:
                        continue

                    segment_feature = QgsFeature(fields)
                    segment_feature.setGeometry(QgsGeometry.fromWkt(self._segment_wkt(start, end)))
                    self._copy_attributes(feature, segment_feature)
                    segment_feature.setAttribute('source_fid', int(feature.id()))
                    segment_feature.setAttribute('part_idx', int(part_index))
                    segment_feature.setAttribute('segment_idx', int(segment_index - 1))
                    segment_feature.setAttribute('length_3d', float(length_3d))
                    segment_feature.setAttribute('start_z', float(start[2]))
                    segment_feature.setAttribute('end_z', float(end[2]))
                    segment_feature.setAttribute('angle_deg', float(self._segment_angle_deg(start, end)))
                    sink.addFeature(segment_feature, QgsFeatureSink.FastInsert)
                    created += 1

            if created == created_before:
                skipped += 1
            feedback.setProgress(int(feature_index * 100 / total))

        if created == 0:
            raise QgsProcessingException(
                self.tr('Es konnten keine gültigen 3D-Segmente aus den ausgewählten Linien erzeugt werden.')
            )

        feedback.pushInfo(f'{created} Segment(e) erzeugt.')
        if skipped > 0:
            feedback.pushInfo(f'{skipped} Feature(s) ohne gültige segmentierbare Geometrie übersprungen.')
        return {self.OUTPUT: dest_id}

    def postProcessAlgorithm(self, context, feedback):
        output_dest_id = getattr(self, '_output_dest_id', None)
        output_layer_name = getattr(self, '_output_layer_name', None)
        if not output_dest_id:
            return {}

        layer = self.resolve_layer(context, output_dest_id)
        if layer is None:
            return {}

        if output_layer_name:
            layer.setName(output_layer_name)
        layer.setCustomProperty('detection_type', 'line')
        return {}

    @staticmethod
    def _linez_wkb_type():
        for candidate in ('LineStringZ', 'LineString25D', 'LineString'):
            value = getattr(QgsWkbTypes, candidate, None)
            if value is not None:
                return value
        raise QgsProcessingException('LineString-Geometrietyp ist in dieser QGIS-Version nicht verfügbar.')

    @staticmethod
    def _create_output_fields(input_fields):
        fields = QgsFields()
        for index in range(input_fields.count()):
            fields.append(input_fields.at(index))
        longlong_type = getattr(QVariant, 'LongLong', QVariant.Int)
        fields.append(QgsField('source_fid', longlong_type))
        fields.append(QgsField('part_idx', QVariant.Int))
        fields.append(QgsField('segment_idx', QVariant.Int))
        fields.append(QgsField('length_3d', QVariant.Double))
        fields.append(QgsField('start_z', QVariant.Double))
        fields.append(QgsField('end_z', QVariant.Double))
        fields.append(QgsField('angle_deg', QVariant.Double))
        return fields

    @staticmethod
    def _copy_attributes(source_feature, target_feature):
        fields = source_feature.fields()
        for index in range(fields.count()):
            field_name = fields.at(index).name()
            target_feature.setAttribute(field_name, source_feature[field_name])

    @classmethod
    def _geometry_parts_as_vertices(cls, feature):
        geometry = feature.geometry()
        if geometry is None or geometry.isEmpty():
            return []

        geometries = geometry.asGeometryCollection() if geometry.isMultipart() else [geometry]
        parts = []
        for part_geometry in geometries:
            vertices = []
            for vertex in part_geometry.vertices():
                z_value = float(vertex.z())
                if math.isnan(z_value):
                    z_value = cls._feature_z_fallback(feature)
                vertices.append((float(vertex.x()), float(vertex.y()), float(z_value)))
            if vertices:
                parts.append(tuple(vertices))
        return parts

    @classmethod
    def _feature_z_fallback(cls, feature):
        z_value = cls._attribute_float(feature, 'z')
        if z_value is not None:
            return z_value

        min_z = cls._attribute_float(feature, 'min_z')
        max_z = cls._attribute_float(feature, 'max_z')
        if min_z is not None and max_z is not None:
            return (min_z + max_z) / 2.0
        if min_z is not None:
            return min_z
        if max_z is not None:
            return max_z
        return 0.0

    @staticmethod
    def _attribute_float(feature, field_name):
        fields = feature.fields()
        if fields.lookupField(field_name) < 0:
            return None
        value = feature[field_name]
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _segment_wkt(start, end):
        return 'LineStringZ (' + f'{start[0]} {start[1]} {start[2]}, {end[0]} {end[1]} {end[2]}' + ')'

    @staticmethod
    def _segment_angle_deg(start, end):
        dx = float(end[0]) - float(start[0])
        dy = float(end[1]) - float(start[1])
        if abs(dx) <= 1e-12 and abs(dy) <= 1e-12:
            return 0.0
        return math.degrees(math.atan2(dy, dx))

    @staticmethod
    def _distance_3d(a, b):
        return math.sqrt(
            (float(b[0]) - float(a[0])) ** 2
            + (float(b[1]) - float(a[1])) ** 2
            + (float(b[2]) - float(a[2])) ** 2
        )
