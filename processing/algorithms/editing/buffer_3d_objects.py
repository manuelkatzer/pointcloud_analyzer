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


class Buffer3DObjectsAlgorithm(BaseProcessingAlgorithm):
    ALGORITHM_ID = 'buffer3dobjects'
    DISPLAY_NAME = '3D-Objekte puffern'
    GROUP_ID, GROUP_NAME = groups.EDITING
    SHORT_HELP = (
        'Erweitert 3D-Objekte um eine Pufferdistanz in XY und Z. Punkte, Linien und '
        'Polygone werden als PolygonZ-Objekte mit aktualisierten Feldern x, y, min_z, '
        'max_z, height und diameter ausgegeben.'
    )

    INPUT = 'INPUT'
    BUFFER = 'BUFFER'
    OUTPUT = 'OUTPUT'

    DEFAULT_OUTPUT_NAME = 'Gepufferte 3D-Objekte'
    _EPSILON = 1e-9

    def initAlgorithm(self, config=None):
        self.addParameter(
            QgsProcessingParameterVectorLayer(
                self.INPUT,
                self.tr('3D-Objekt- oder Punkt-Layer'),
                [QgsProcessing.TypeVectorAnyGeometry],
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.BUFFER,
                self.tr('Pufferdistanz in XY und Z'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=0.5,
                minValue=0.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterFeatureSink(
                self.OUTPUT,
                self.tr('Gepufferte 3D-Objekte'),
                QgsProcessing.TypeVectorPolygon,
            )
        )

    def processAlgorithm(self, parameters, context, feedback):
        layer = require_vector_layer(self, parameters, context, self.INPUT, '3D-Objekt- oder Punkt-Layer')
        features = require_non_empty_features(self, layer, '3D-Objekte')

        buffer_distance = self.parameterAsDouble(parameters, self.BUFFER, context)
        if buffer_distance < 0.0:
            raise QgsProcessingException(self.tr('Die Pufferdistanz darf nicht negativ sein.'))

        fields = self._create_output_fields(layer.fields())
        sink, dest_id = self.create_feature_sink(
            parameters,
            context,
            self.OUTPUT,
            fields,
            self._polygonz_wkb_type(),
            layer.crs(),
            default_layer_name=self.DEFAULT_OUTPUT_NAME,
            input_layer_name=layer.name(),
            error_message='Ausgabe-Sink konnte nicht erstellt werden.',
            feedback=feedback,
            configure_layer=self.configure_output_layer,
        )

        total = max(len(features), 1)
        created = 0
        skipped = 0
        add_feature_mode = self._resolve_fast_insert_mode()
        for feature_index, feature in enumerate(features, start=1):
            if feedback.isCanceled():
                break

            box = self._buffered_object_box(feature, buffer_distance)
            if box is None:
                skipped += 1
                feedback.setProgress(int(feature_index * 100 / total))
                continue

            out_feature = QgsFeature(fields)
            out_feature.setGeometry(QgsGeometry.fromWkt(self._polygonz_wkt(box)))
            self._copy_attributes(feature, out_feature)
            self._write_object_fields(out_feature, box)
            self._add_feature(sink, out_feature, add_feature_mode)
            created += 1
            feedback.setProgress(int(feature_index * 100 / total))

        if created == 0:
            raise QgsProcessingException(self.tr('Es konnten keine 3D-Objekte gepuffert werden.'))

        feedback.pushInfo(f'{created} 3D-Objekt(e) gepuffert.')
        if skipped > 0:
            feedback.pushInfo(f'{skipped} Feature(s) ohne gültige Geometrie übersprungen.')
        return {self.OUTPUT: dest_id}

    @staticmethod
    def configure_output_layer(layer):
        layer.setCustomProperty('detection_type', 'box')

    @classmethod
    def _buffered_object_box(cls, feature, buffer_distance):
        geometry = feature.geometry()
        if geometry is None or geometry.isEmpty():
            return None

        xy_bounds = cls._geometry_xy_bounds(geometry)
        if xy_bounds is None:
            return None

        min_x, min_y, max_x, max_y = xy_bounds
        distance = float(buffer_distance)
        min_x -= distance
        min_y -= distance
        max_x += distance
        max_y += distance

        if max_x - min_x <= cls._EPSILON and max_y - min_y <= cls._EPSILON:
            return None

        min_z, max_z = cls._feature_z_bounds(feature, geometry)
        min_z -= distance
        max_z += distance
        if max_z < min_z:
            min_z, max_z = max_z, min_z

        return {
            'min_x': float(min_x),
            'min_y': float(min_y),
            'max_x': float(max_x),
            'max_y': float(max_y),
            'min_z': float(min_z),
            'max_z': float(max_z),
        }

    @staticmethod
    def _geometry_xy_bounds(geometry):
        bbox = geometry.boundingBox()
        if bbox is not None:
            try:
                return (
                    float(bbox.xMinimum()),
                    float(bbox.yMinimum()),
                    float(bbox.xMaximum()),
                    float(bbox.yMaximum()),
                )
            except Exception:
                pass

        vertices = list(geometry.vertices())
        if not vertices:
            return None
        xs = [float(vertex.x()) for vertex in vertices]
        ys = [float(vertex.y()) for vertex in vertices]
        return min(xs), min(ys), max(xs), max(ys)

    @classmethod
    def _feature_z_bounds(cls, feature, geometry):
        z_values = []
        for vertex in geometry.vertices():
            z_value = float(vertex.z())
            if not math.isnan(z_value):
                z_values.append(z_value)

        if z_values:
            return min(z_values), max(z_values)

        min_z = cls._attribute_float(feature, 'min_z')
        max_z = cls._attribute_float(feature, 'max_z')
        if min_z is not None and max_z is not None:
            return float(min_z), float(max_z)

        z_value = cls._attribute_float(feature, 'z')
        if z_value is not None:
            return float(z_value), float(z_value)

        if min_z is not None:
            return float(min_z), float(min_z)
        if max_z is not None:
            return float(max_z), float(max_z)
        return 0.0, 0.0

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

    @classmethod
    def _create_output_fields(cls, input_fields):
        fields = QgsFields()
        existing = set()
        for index in range(input_fields.count()):
            field = input_fields.at(index)
            fields.append(field)
            existing.add(field.name())

        for field_name in ('x', 'y', 'min_z', 'max_z', 'height', 'diameter'):
            if field_name not in existing:
                fields.append(QgsField(field_name, QVariant.Double))
        return fields

    @staticmethod
    def _copy_attributes(source_feature, target_feature):
        fields = source_feature.fields()
        for index in range(fields.count()):
            field_name = fields.at(index).name()
            target_feature.setAttribute(field_name, source_feature[field_name])

    @staticmethod
    def _write_object_fields(feature, box):
        width = float(box['max_x'] - box['min_x'])
        depth = float(box['max_y'] - box['min_y'])
        min_z = float(box['min_z'])
        max_z = float(box['max_z'])
        feature.setAttribute('x', float((box['min_x'] + box['max_x']) / 2.0))
        feature.setAttribute('y', float((box['min_y'] + box['max_y']) / 2.0))
        feature.setAttribute('min_z', min_z)
        feature.setAttribute('max_z', max_z)
        feature.setAttribute('height', float(max_z - min_z))
        feature.setAttribute('diameter', float(max(width, depth)))

    @staticmethod
    def _polygonz_wkb_type():
        for candidate in ('PolygonZ', 'Polygon25D', 'Polygon'):
            value = getattr(QgsWkbTypes, candidate, None)
            if value is not None:
                return value
        raise QgsProcessingException('Polygon-Geometrietyp ist in dieser QGIS-Version nicht verfügbar.')

    @staticmethod
    def _polygonz_wkt(box):
        min_x = float(box['min_x'])
        min_y = float(box['min_y'])
        max_x = float(box['max_x'])
        max_y = float(box['max_y'])
        min_z = float(box['min_z'])
        coords = (
            (min_x, min_y, min_z),
            (max_x, min_y, min_z),
            (max_x, max_y, min_z),
            (min_x, max_y, min_z),
            (min_x, min_y, min_z),
        )
        return 'PolygonZ ((' + ', '.join(f'{x} {y} {z}' for x, y, z in coords) + '))'

    @staticmethod
    def _resolve_fast_insert_mode():
        try:
            return QgsFeatureSink.FastInsert
        except Exception:
            return None

    @staticmethod
    def _add_feature(sink, feature, add_feature_mode=None):
        if add_feature_mode is None:
            sink.addFeature(feature)
            return
        try:
            sink.addFeature(feature, add_feature_mode)
        except TypeError:
            sink.addFeature(feature)
