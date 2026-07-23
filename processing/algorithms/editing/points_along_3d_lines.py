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
    QgsProcessingParameterNumber,
    QgsProcessingParameterVectorLayer,
    QgsWkbTypes,
)

from ...framework import groups
from ...framework.base_algorithm import BaseProcessingAlgorithm
from ...framework.feature_source import require_non_empty_features, require_vector_layer


class PointsAlong3DLinesAlgorithm(BaseProcessingAlgorithm):
    ALGORITHM_ID = 'pointsalong3dlines'
    DISPLAY_NAME = 'Punkte entlang 3D-Linien erzeugen'
    GROUP_ID, GROUP_NAME = groups.EDITING
    SHORT_HELP = (
        'Erzeugt PointZ-Features in konstanten 3D-Abständen entlang eines Linien-Layers. '
        'Die Punktpositionen werden entlang der 3D-Segmentlängen interpoliert. '
        'Zusätzlich werden Distanz, Segmentwinkel in XY, Teilgeometrie-Index und Punktindex '
        'als Attribute ausgegeben.'
    )

    INPUT = 'INPUT'
    DISTANCE = 'DISTANCE'
    START_OFFSET = 'START_OFFSET'
    END_OFFSET = 'END_OFFSET'
    OUTPUT = 'OUTPUT'

    DEFAULT_OUTPUT_NAME = 'Punkte entlang 3D-Linien'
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
            QgsProcessingParameterNumber(
                self.DISTANCE,
                self.tr('Punktabstand entlang der 3D-Linie'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=1.0,
                minValue=0.000001,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.START_OFFSET,
                self.tr('Start-Offset'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=0.0,
                minValue=0.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.END_OFFSET,
                self.tr('End-Offset'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=0.0,
                minValue=0.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterFeatureSink(
                self.OUTPUT,
                self.tr('Punkte entlang 3D-Linien'),
                QgsProcessing.TypeVectorPoint,
            )
        )

    def processAlgorithm(self, parameters, context, feedback):
        layer = require_vector_layer(self, parameters, context, self.INPUT, '3D-Linien-Layer')
        features = require_non_empty_features(self, layer, '3D-Linien')

        interval = self.parameterAsDouble(parameters, self.DISTANCE, context)
        start_offset = self.parameterAsDouble(parameters, self.START_OFFSET, context)
        end_offset = self.parameterAsDouble(parameters, self.END_OFFSET, context)
        if interval <= 0.0:
            raise QgsProcessingException(self.tr('Der Punktabstand muss größer als 0 sein.'))
        if start_offset < 0.0 or end_offset < 0.0:
            raise QgsProcessingException(self.tr('Start- und End-Offset dürfen nicht negativ sein.'))

        fields = self._create_output_fields(layer.fields())
        sink, dest_id = self.parameterAsSink(
            parameters,
            self.OUTPUT,
            context,
            fields,
            self._pointz_wkb_type(),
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

        total = max(len(features), 1)
        created = 0
        skipped = 0

        for feature_index, feature in enumerate(features, start=1):
            if feedback.isCanceled():
                break

            geometry = feature.geometry()
            if geometry is None or geometry.isEmpty():
                skipped += 1
                continue

            created_before = created
            for part_index, vertices in enumerate(self._geometry_parts_as_vertices(geometry)):
                if len(vertices) < 2:
                    continue

                cumulative_lengths = self._build_cumulative_lengths(vertices)
                sample_distances = self._sample_distances(
                    cumulative_lengths[-1],
                    interval,
                    start_offset,
                    end_offset,
                )
                for point_index, distance_along in enumerate(sample_distances):
                    x, y, z, angle_deg = self._interpolate_along_vertices(
                        vertices,
                        cumulative_lengths,
                        distance_along,
                    )
                    point_feature = QgsFeature(fields)
                    point_feature.setGeometry(QgsGeometry.fromWkt(f'PointZ ({x} {y} {z})'))
                    self._copy_attributes(feature, point_feature)
                    point_feature.setAttribute('source_fid', int(feature.id()))
                    point_feature.setAttribute('part_idx', int(part_index))
                    point_feature.setAttribute('point_idx', int(point_index))
                    point_feature.setAttribute('distance', float(distance_along))
                    point_feature.setAttribute('angle_deg', float(angle_deg))
                    point_feature.setAttribute('z', float(z))
                    sink.addFeature(point_feature, QgsFeatureSink.FastInsert)
                    created += 1

            if created == created_before:
                skipped += 1

            feedback.setProgress(int(feature_index * 100 / total))

        if created == 0:
            raise QgsProcessingException(
                self.tr('Es konnten keine Punkte entlang der ausgewählten 3D-Linien erzeugt werden.')
            )

        feedback.pushInfo(f'{created} Punkt(e) erzeugt.')
        if skipped > 0:
            feedback.pushInfo(f'{skipped} Feature(s) ohne gültige samplbare Liniengeometrie übersprungen.')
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
        layer.setCustomProperty('detection_type', 'point')
        return {}

    @staticmethod
    def _pointz_wkb_type():
        for candidate in ('PointZ', 'Point25D', 'Point'):
            value = getattr(QgsWkbTypes, candidate, None)
            if value is not None:
                return value
        raise QgsProcessingException('Point-Geometrietyp ist in dieser QGIS-Version nicht verfügbar.')

    @staticmethod
    def _create_output_fields(input_fields):
        fields = QgsFields()
        for index in range(input_fields.count()):
            fields.append(input_fields.at(index))
        longlong_type = getattr(QVariant, 'LongLong', QVariant.Int)
        fields.append(QgsField('source_fid', longlong_type))
        fields.append(QgsField('part_idx', QVariant.Int))
        fields.append(QgsField('point_idx', QVariant.Int))
        fields.append(QgsField('distance', QVariant.Double))
        fields.append(QgsField('angle_deg', QVariant.Double))
        fields.append(QgsField('z', QVariant.Double))
        return fields

    @staticmethod
    def _copy_attributes(source_feature, target_feature):
        fields = source_feature.fields()
        for index in range(fields.count()):
            field_name = fields.at(index).name()
            target_feature.setAttribute(field_name, source_feature[field_name])

    @classmethod
    def _geometry_parts_as_vertices(cls, geometry):
        geometries = geometry.asGeometryCollection() if geometry.isMultipart() else [geometry]
        for part_geometry in geometries:
            vertices = []
            for vertex in part_geometry.vertices():
                z_value = float(vertex.z())
                if math.isnan(z_value):
                    z_value = 0.0
                vertices.append((float(vertex.x()), float(vertex.y()), z_value))
            if vertices:
                yield tuple(vertices)

    @classmethod
    def _build_cumulative_lengths(cls, vertices):
        cumulative = [0.0]
        total = 0.0
        for index in range(1, len(vertices)):
            total += cls._distance_3d(vertices[index - 1], vertices[index])
            cumulative.append(total)
        return tuple(cumulative)

    @classmethod
    def _sample_distances(cls, total_length, interval, start_offset, end_offset):
        if total_length <= cls._EPSILON:
            return []

        max_distance = total_length - end_offset
        if max_distance < start_offset - cls._EPSILON:
            return []

        distances = []
        current = max(0.0, start_offset)
        while current <= max_distance + cls._EPSILON:
            distances.append(min(current, total_length))
            current += interval
        return distances

    @classmethod
    def _interpolate_along_vertices(cls, vertices, cumulative_lengths, target_distance):
        if len(vertices) < 2:
            raise QgsProcessingException('Mindestens zwei Vertices werden für die Interpolation benötigt.')

        clamped_distance = max(0.0, min(float(target_distance), cumulative_lengths[-1]))
        for index in range(1, len(vertices)):
            segment_start_distance = cumulative_lengths[index - 1]
            segment_end_distance = cumulative_lengths[index]
            if clamped_distance > segment_end_distance + cls._EPSILON:
                continue

            start = vertices[index - 1]
            end = vertices[index]
            segment_length = max(segment_end_distance - segment_start_distance, cls._EPSILON)
            ratio = (clamped_distance - segment_start_distance) / segment_length
            ratio = max(0.0, min(1.0, ratio))

            x = start[0] + (end[0] - start[0]) * ratio
            y = start[1] + (end[1] - start[1]) * ratio
            z = start[2] + (end[2] - start[2]) * ratio
            angle_deg = cls._segment_angle_deg(start, end)
            return float(x), float(y), float(z), float(angle_deg)

        start = vertices[-2]
        end = vertices[-1]
        return float(end[0]), float(end[1]), float(end[2]), float(cls._segment_angle_deg(start, end))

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
