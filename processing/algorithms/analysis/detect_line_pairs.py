# -*- coding: utf-8 -*-
import math
from dataclasses import dataclass

from qgis.PyQt.QtCore import QVariant
from qgis.core import (
    QgsFeature,
    QgsFeatureSink,
    QgsField,
    QgsFields,
    QgsProcessing,
    QgsProcessingException,
    QgsProcessingParameterFeatureSink,
    QgsProcessingParameterNumber,
    QgsProcessingParameterVectorLayer,
)

from ...framework import groups
from ...framework.base_algorithm import BaseProcessingAlgorithm
from ...framework.feature_source import require_non_empty_features, require_vector_layer


@dataclass(frozen=True)
class InputLineRecord:
    feature_id: int
    feature: QgsFeature
    vertices: tuple[tuple[float, float, float], ...]
    group_key: tuple[int, int]
    mid_z: float
    direction: tuple[float, float, float] | None


class DetectLinePairsAlgorithm(BaseProcessingAlgorithm):
    ALGORITHM_ID = 'detectlinepairs'
    DISPLAY_NAME = 'Linienpaare (Upper/Lower) finden'
    GROUP_ID, GROUP_NAME = groups.DETECTION
    SHORT_HELP = (
        'Findet in einem bestehenden Linienlayer übereinanderliegende Linienpaare. '
        'Die Ausgabe erfolgt getrennt als Upper- und Lower-Layer.'
    )

    INPUT = 'INPUT'
    GROUP_CELL_SIZE = 'GROUP_CELL_SIZE'
    MAX_XY_DISTANCE = 'MAX_XY_DISTANCE'
    MAX_ANGLE_DEG = 'MAX_ANGLE_DEG'
    MAX_VERTICAL_COMPONENT = 'MAX_VERTICAL_COMPONENT'
    MIN_Z_SEPARATION = 'MIN_Z_SEPARATION'
    MAX_Z_SEPARATION = 'MAX_Z_SEPARATION'
    LOWER_OUTPUT = 'LOWER_OUTPUT'
    UPPER_OUTPUT = 'UPPER_OUTPUT'

    _EPSILON = 1e-9
    _EXTRA_FIELDS = (
        ('pair_id', QVariant.Int),
        ('source_fid', QVariant.LongLong),
        ('partner_fid', QVariant.LongLong),
        ('z_offset', QVariant.Double),
        ('xy_offset', QVariant.Double),
    )

    def initAlgorithm(self, config=None):
        self.addParameter(
            QgsProcessingParameterVectorLayer(
                self.INPUT,
                self.tr('Linien-Layer'),
                [QgsProcessing.TypeVectorLine],
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.GROUP_CELL_SIZE,
                self.tr('Fallback-Gruppenzellgröße (Layer-Einheiten)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=0.4,
                minValue=0.01,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MAX_XY_DISTANCE,
                self.tr('Maximaler XY-Abstand zur Referenzlinie'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=0.1,
                minValue=0.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MAX_ANGLE_DEG,
                self.tr('Maximale Richtungsabweichung (Grad)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=6.0,
                minValue=0.0,
                maxValue=180.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MAX_VERTICAL_COMPONENT,
                self.tr('Maximale vertikale Richtungskomponente'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=0.3,
                minValue=0.0,
                maxValue=1.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MIN_Z_SEPARATION,
                self.tr('Minimale vertikale Trennung'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=0.1,
                minValue=0.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MAX_Z_SEPARATION,
                self.tr('Maximale vertikale Trennung'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=2.0,
                minValue=0.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterFeatureSink(
                self.LOWER_OUTPUT,
                self.tr('Lower Lines'),
                QgsProcessing.TypeVectorLine,
            )
        )
        self.addParameter(
            QgsProcessingParameterFeatureSink(
                self.UPPER_OUTPUT,
                self.tr('Upper Lines'),
                QgsProcessing.TypeVectorLine,
            )
        )

    def processAlgorithm(self, parameters, context, feedback):
        layer = require_vector_layer(self, parameters, context, self.INPUT, 'Linien-Layer')

        group_cell_size = self.parameterAsDouble(parameters, self.GROUP_CELL_SIZE, context)
        max_xy_distance = self.parameterAsDouble(parameters, self.MAX_XY_DISTANCE, context)
        max_angle_deg = self.parameterAsDouble(parameters, self.MAX_ANGLE_DEG, context)
        max_vertical_component = self.parameterAsDouble(parameters, self.MAX_VERTICAL_COMPONENT, context)
        min_z_separation = self.parameterAsDouble(parameters, self.MIN_Z_SEPARATION, context)
        max_z_separation = self.parameterAsDouble(parameters, self.MAX_Z_SEPARATION, context)
        min_direction_cosine = math.cos(math.radians(max_angle_deg))

        out_fields = self._create_output_fields_for_layer(layer)
        lower_sink, lower_dest_id = self.create_feature_sink(
            parameters,
            context,
            self.LOWER_OUTPUT,
            out_fields,
            layer.wkbType(),
            layer.crs(),
            default_layer_name='Line Pairs Lower',
            input_layer_name=layer.name(),
            error_message='Lower-Ausgabe-Sink konnte nicht erstellt werden.',
            feedback=feedback,
            configure_layer=self._configure_output_layer,
        )
        upper_sink, upper_dest_id = self.create_feature_sink(
            parameters,
            context,
            self.UPPER_OUTPUT,
            out_fields,
            layer.wkbType(),
            layer.crs(),
            default_layer_name='Line Pairs Upper',
            input_layer_name=layer.name(),
            error_message='Upper-Ausgabe-Sink konnte nicht erstellt werden.',
            feedback=feedback,
            configure_layer=self._configure_output_layer,
        )

        pair_id = 0
        features = require_non_empty_features(self, layer, 'Linien')
        records = self._extract_records(features, group_cell_size)
        if not records:
            raise QgsProcessingException(self.tr(f"Layer '{layer.name()}' enthält keine gültigen Liniengeometrien."))

        feedback.pushInfo(f"Verarbeite Layer '{layer.name()}' mit {len(records)} Linien")
        pairs = self._build_pairs(
            records,
            max_xy_distance=max_xy_distance,
            min_direction_cosine=min_direction_cosine,
            max_vertical_component=max_vertical_component,
            min_z_separation=min_z_separation,
            max_z_separation=max_z_separation,
            feedback=feedback,
        )

        for pair in pairs:
            pair_id += 1
            lower_record = pair['lower']
            upper_record = pair['upper']
            z_offset = pair['z_offset']
            xy_offset = pair['xy_offset']

            lower_sink.addFeature(
                self._copy_feature_with_pair_attrs(
                    lower_record.feature,
                    out_fields,
                    pair_id,
                    lower_record.feature_id,
                    upper_record.feature_id,
                    z_offset,
                    xy_offset,
                ),
                QgsFeatureSink.FastInsert,
            )
            upper_sink.addFeature(
                self._copy_feature_with_pair_attrs(
                    upper_record.feature,
                    out_fields,
                    pair_id,
                    upper_record.feature_id,
                    lower_record.feature_id,
                    z_offset,
                    xy_offset,
                ),
                QgsFeatureSink.FastInsert,
            )

        feedback.pushInfo(f'{len(pairs)} Linienpaar(e) erkannt')
        return {
            self.LOWER_OUTPUT: lower_dest_id,
            self.UPPER_OUTPUT: upper_dest_id,
        }

    def _extract_records(self, features, group_cell_size):
        records = []
        for feature in features:
            geom = feature.geometry()
            if geom is None or geom.isEmpty():
                continue
            vertices = self._geometry_vertices(geom)
            if len(vertices) < 2:
                continue
            direction = self._segment_direction(vertices)
            if direction is None:
                continue
            mid_z = (vertices[0][2] + vertices[-1][2]) / 2.0
            group_key = self._group_key(feature, vertices, group_cell_size)
            records.append(
                InputLineRecord(
                    feature_id=int(feature.id()),
                    feature=feature,
                    vertices=tuple(vertices),
                    group_key=group_key,
                    mid_z=float(mid_z),
                    direction=direction,
                )
            )
        return records

    def _build_pairs(
        self,
        records,
        max_xy_distance,
        min_direction_cosine,
        max_vertical_component,
        min_z_separation,
        max_z_separation,
        feedback,
    ):
        grouped = {}
        for record in records:
            grouped.setdefault(record.group_key, []).append(record)

        pairs = []
        group_items = list(grouped.items())
        total = max(len(group_items), 1)

        for index, (_group_key, group_records) in enumerate(group_items, start=1):
            ordered = sorted(group_records, key=lambda record: record.mid_z)
            cursor = 0
            while cursor + 1 < len(ordered):
                lower = ordered[cursor]
                upper = ordered[cursor + 1]
                pair = self._match_pair(
                    lower,
                    upper,
                    max_xy_distance=max_xy_distance,
                    min_direction_cosine=min_direction_cosine,
                    max_vertical_component=max_vertical_component,
                    min_z_separation=min_z_separation,
                    max_z_separation=max_z_separation,
                )
                if pair is not None:
                    pairs.append(pair)
                    cursor += 2
                else:
                    cursor += 1
            feedback.setProgress(int(index * 100 / total))
        return pairs

    def _match_pair(
        self,
        lower,
        upper,
        max_xy_distance,
        min_direction_cosine,
        max_vertical_component,
        min_z_separation,
        max_z_separation,
    ):
        lower_dir = lower.direction
        upper_dir = upper.direction
        if lower_dir is None or upper_dir is None:
            return None
        if abs(lower_dir[2]) > max_vertical_component or abs(upper_dir[2]) > max_vertical_component:
            return None

        direction_cosine = abs(self._dot(lower_dir, upper_dir))
        if direction_cosine < min_direction_cosine:
            return None

        z_offset = upper.mid_z - lower.mid_z
        if z_offset < min_z_separation or z_offset > max_z_separation:
            return None

        xy_offset = self._max_xy_offset(lower.vertices, upper.vertices)
        if xy_offset > max_xy_distance:
            return None

        return {
            'lower': lower,
            'upper': upper,
            'z_offset': float(z_offset),
            'xy_offset': float(xy_offset),
        }

    def _max_xy_offset(self, reference_vertices, candidate_vertices):
        ref_a = reference_vertices[0]
        ref_b = reference_vertices[-1]
        return max(
            self._distance_point_to_line_xy(candidate_vertices[0], ref_a, ref_b),
            self._distance_point_to_line_xy(candidate_vertices[-1], ref_a, ref_b),
        )

    def _group_key(self, feature, vertices, group_cell_size):
        if feature.fields().lookupField('cell_x') >= 0 and feature.fields().lookupField('cell_y') >= 0:
            try:
                return (int(feature['cell_x']), int(feature['cell_y']))
            except Exception:
                pass

        midpoint = (
            (vertices[0][0] + vertices[-1][0]) / 2.0,
            (vertices[0][1] + vertices[-1][1]) / 2.0,
        )
        return (
            int(round(midpoint[0] / group_cell_size)),
            int(round(midpoint[1] / group_cell_size)),
        )

    @staticmethod
    def _geometry_vertices(geometry):
        vertices = []
        for vertex in geometry.vertices():
            z_value = float(vertex.z())
            if math.isnan(z_value):
                z_value = 0.0
            vertices.append((float(vertex.x()), float(vertex.y()), z_value))
        return vertices

    @staticmethod
    def _segment_direction(vertices):
        if len(vertices) < 2:
            return None
        start = vertices[0]
        end = vertices[-1]
        vector = (end[0] - start[0], end[1] - start[1], end[2] - start[2])
        length = DetectLinePairsAlgorithm._vector_length(vector)
        if length <= DetectLinePairsAlgorithm._EPSILON:
            return None
        return (vector[0] / length, vector[1] / length, vector[2] / length)

    @staticmethod
    def _distance_point_to_line_xy(point, line_a, line_b):
        ax, ay = line_a[0], line_a[1]
        bx, by = line_b[0], line_b[1]
        px, py = point[0], point[1]
        dx = bx - ax
        dy = by - ay
        length_sq = dx * dx + dy * dy
        if length_sq <= DetectLinePairsAlgorithm._EPSILON:
            return math.sqrt((px - ax) ** 2 + (py - ay) ** 2)
        numerator = abs(dy * px - dx * py + bx * ay - by * ax)
        return numerator / math.sqrt(length_sq)

    @classmethod
    def _create_output_fields_for_layer(cls, layer):
        fields = QgsFields()
        existing_names = set()
        for index in range(layer.fields().count()):
            field = layer.fields().at(index)
            field_name = field.name()
            if field_name in existing_names:
                continue
            fields.append(QgsField(field))
            existing_names.add(field_name)
        for field_name, variant_type in cls._EXTRA_FIELDS:
            if field_name not in existing_names:
                fields.append(QgsField(field_name, variant_type))
                existing_names.add(field_name)
        return fields

    @staticmethod
    def _configure_output_layer(layer):
        layer.setCustomProperty('detection_type', 'line')

    @classmethod
    def _copy_feature_with_pair_attrs(cls, source_feature, fields, pair_id, source_fid, partner_fid, z_offset, xy_offset):
        feature = QgsFeature(fields)
        feature.setGeometry(source_feature.geometry())
        for field in source_feature.fields():
            field_name = field.name()
            if fields.lookupField(field_name) >= 0:
                feature.setAttribute(field_name, source_feature[field_name])
        feature.setAttribute('pair_id', int(pair_id))
        feature.setAttribute('source_fid', int(source_fid))
        feature.setAttribute('partner_fid', int(partner_fid))
        feature.setAttribute('z_offset', float(z_offset))
        feature.setAttribute('xy_offset', float(xy_offset))
        return feature

    @staticmethod
    def _dot(first, second):
        return first[0] * second[0] + first[1] * second[1] + first[2] * second[2]

    @staticmethod
    def _vector_length(vector):
        return math.sqrt(vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2])
