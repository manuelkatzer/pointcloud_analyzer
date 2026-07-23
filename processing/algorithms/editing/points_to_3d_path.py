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
    QgsProcessingParameterBoolean,
    QgsProcessingParameterFeatureSink,
    QgsProcessingParameterField,
    QgsProcessingParameterVectorLayer,
    QgsWkbTypes,
)

from ...framework import groups
from ...framework.base_algorithm import BaseProcessingAlgorithm
from ...framework.feature_source import require_non_empty_features, require_vector_layer


class PointsTo3DPathAlgorithm(BaseProcessingAlgorithm):
    ALGORITHM_ID = 'pointsto3dpath'
    DISPLAY_NAME = '3D-Punkte zu Weg'
    GROUP_ID, GROUP_NAME = groups.EDITING
    SHORT_HELP = (
        'Erzeugt aus geordneten Punkt-Features einen oder mehrere LineStringZ-Pfade. '
        'Die Reihenfolge wird über ein Ordnungsfeld definiert, optional können die Punkte '
        'zusätzlich über ein Gruppierungsfeld in mehrere Wege aufgeteilt werden.'
    )

    INPUT = 'INPUT'
    ORDER_FIELD = 'ORDER_FIELD'
    GROUP_FIELD = 'GROUP_FIELD'
    CLOSE_PATH = 'CLOSE_PATH'
    OUTPUT = 'OUTPUT'

    DEFAULT_OUTPUT_NAME = '3D-Wege aus Punkten'
    _EPSILON = 1e-9

    def initAlgorithm(self, config=None):
        self.addParameter(
            QgsProcessingParameterVectorLayer(
                self.INPUT,
                self.tr('3D-Punkt-Layer'),
                [QgsProcessing.TypeVectorPoint],
            )
        )
        self.addParameter(
            QgsProcessingParameterField(
                self.ORDER_FIELD,
                self.tr('Ordnungsfeld'),
                parentLayerParameterName=self.INPUT,
            )
        )
        self.addParameter(
            QgsProcessingParameterField(
                self.GROUP_FIELD,
                self.tr('Gruppierungsfeld (optional)'),
                parentLayerParameterName=self.INPUT,
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterBoolean(
                self.CLOSE_PATH,
                self.tr('Weg schliessen'),
                defaultValue=False,
            )
        )
        self.addParameter(
            QgsProcessingParameterFeatureSink(
                self.OUTPUT,
                self.tr('3D-Weg'),
                QgsProcessing.TypeVectorLine,
            )
        )

    def processAlgorithm(self, parameters, context, feedback):
        layer = require_vector_layer(self, parameters, context, self.INPUT, '3D-Punkt-Layer')
        features = require_non_empty_features(self, layer, '3D-Punkte')

        order_field = (self.parameterAsString(parameters, self.ORDER_FIELD, context) or '').strip()
        group_field = (self.parameterAsString(parameters, self.GROUP_FIELD, context) or '').strip()
        close_path = self.parameterAsBool(parameters, self.CLOSE_PATH, context)

        self._validate_field(layer, order_field, required=True, label='Ordnungsfeld')
        self._validate_field(layer, group_field, required=False, label='Gruppierungsfeld')

        fields = self._create_output_fields(layer.fields(), group_field)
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

        grouped = self._collect_grouped_points(features, order_field, group_field)
        created = 0
        skipped = 0
        total_groups = max(len(grouped), 1)

        for group_index, group in enumerate(grouped, start=1):
            points = list(group['points'])
            if len(points) < 2:
                skipped += 1
                feedback.setProgress(int(group_index * 100 / total_groups))
                continue

            vertices = self._prepare_vertices(points, close_path)
            path_feature = QgsFeature(fields)
            path_feature.setGeometry(QgsGeometry.fromWkt(self._linestring_wkt(vertices)))
            path_feature.setAttribute('path_id', int(created + 1))
            path_feature.setAttribute('point_count', int(len(points)))
            path_feature.setAttribute('length_3d', float(self._path_length(vertices)))
            path_feature.setAttribute('closed', int(1 if close_path else 0))
            path_feature.setAttribute('start_z', float(vertices[0][2]))
            path_feature.setAttribute('end_z', float(vertices[-1][2]))
            if group_field:
                path_feature.setAttribute(group_field, group['group_value'])
            sink.addFeature(path_feature, QgsFeatureSink.FastInsert)
            created += 1
            feedback.setProgress(int(group_index * 100 / total_groups))

        if created == 0:
            raise QgsProcessingException(
                self.tr('Es konnten keine gültigen 3D-Wege aus den ausgewählten Punkten erzeugt werden.')
            )

        feedback.pushInfo(f'{created} 3D-Weg(e) erzeugt.')
        if skipped > 0:
            feedback.pushInfo(f'{skipped} Gruppe(n) mit weniger als zwei gültigen Punkten übersprungen.')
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
    def _validate_field(layer, field_name, required, label):
        if not field_name:
            if required:
                raise QgsProcessingException(f'{label} wurde nicht angegeben.')
            return
        if layer.fields().lookupField(field_name) < 0:
            raise QgsProcessingException(f'{label} "{field_name}" ist im Layer nicht vorhanden.')

    @staticmethod
    def _linez_wkb_type():
        for candidate in ('LineStringZ', 'LineString25D', 'LineString'):
            value = getattr(QgsWkbTypes, candidate, None)
            if value is not None:
                return value
        raise QgsProcessingException('LineString-Geometrietyp ist in dieser QGIS-Version nicht verfügbar.')

    @staticmethod
    def _create_output_fields(input_fields, group_field_name):
        fields = QgsFields()
        fields.append(QgsField('path_id', QVariant.Int))
        if group_field_name:
            group_index = input_fields.lookupField(group_field_name)
            if group_index >= 0:
                fields.append(input_fields.at(group_index))
        fields.append(QgsField('point_count', QVariant.Int))
        fields.append(QgsField('length_3d', QVariant.Double))
        fields.append(QgsField('closed', QVariant.Int))
        fields.append(QgsField('start_z', QVariant.Double))
        fields.append(QgsField('end_z', QVariant.Double))
        return fields

    @classmethod
    def _collect_grouped_points(cls, features, order_field, group_field):
        grouped = {}
        for feature in features:
            point = cls._feature_point_tuple(feature)
            if point is None:
                continue

            group_value = feature[group_field] if group_field else None
            group_key = cls._group_key(group_value, group_field)
            bucket = grouped.setdefault(group_key, {'group_value': group_value, 'entries': []})
            bucket['entries'].append((
                cls._order_sort_key(feature[order_field]),
                int(feature.id()),
                point,
            ))

        ordered_groups = []
        for bucket in grouped.values():
            entries = sorted(bucket['entries'], key=lambda item: (item[0], item[1]))
            ordered_groups.append({
                'group_value': bucket['group_value'],
                'points': tuple(entry[2] for entry in entries),
            })
        return ordered_groups

    @staticmethod
    def _group_key(group_value, group_field):
        if not group_field:
            return ('__all__', 0)
        try:
            hash(group_value)
            return ('value', group_value)
        except Exception:
            return ('repr', repr(group_value))

    @classmethod
    def _feature_point_tuple(cls, feature):
        geometry = feature.geometry()
        if geometry is None or geometry.isEmpty():
            return None

        for vertex in geometry.vertices():
            z_value = float(vertex.z())
            if math.isnan(z_value):
                z_value = cls._feature_z_fallback(feature)
            return (float(vertex.x()), float(vertex.y()), float(z_value))
        return None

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
    def _order_sort_key(value):
        if value is None:
            return (2, '')
        if isinstance(value, bool):
            return (0, int(value))
        if isinstance(value, (int, float)):
            return (0, float(value))
        return (1, str(value).casefold())

    @classmethod
    def _prepare_vertices(cls, points, close_path):
        vertices = list(points)
        if close_path and vertices and not cls._same_point(vertices[0], vertices[-1]):
            vertices.append(vertices[0])
        return tuple(vertices)

    @classmethod
    def _same_point(cls, a, b):
        return (
            abs(float(a[0]) - float(b[0])) <= cls._EPSILON
            and abs(float(a[1]) - float(b[1])) <= cls._EPSILON
            and abs(float(a[2]) - float(b[2])) <= cls._EPSILON
        )

    @staticmethod
    def _linestring_wkt(vertices):
        return 'LineStringZ (' + ', '.join(f'{x} {y} {z}' for x, y, z in vertices) + ')'

    @classmethod
    def _path_length(cls, vertices):
        total = 0.0
        for index in range(1, len(vertices)):
            total += cls._distance_3d(vertices[index - 1], vertices[index])
        return total

    @staticmethod
    def _distance_3d(a, b):
        return math.sqrt(
            (float(b[0]) - float(a[0])) ** 2
            + (float(b[1]) - float(a[1])) ** 2
            + (float(b[2]) - float(a[2])) ** 2
        )

