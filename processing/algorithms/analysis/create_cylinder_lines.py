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


class CreateCylinderLinesAlgorithm(BaseProcessingAlgorithm):
    ALGORITHM_ID = 'createcylinderlines'
    DISPLAY_NAME = 'Zylinderachsen aus 3D-Linien erzeugen'
    GROUP_ID, GROUP_NAME = groups.STRUCTURES
    SHORT_HELP = (
        'Zerlegt einen oder mehrere 3D-Linienlayer in einzelne Segmente zwischen '
        'aufeinanderfolgenden Vertices und erzeugt daraus pro Segment eine 2D-Projektion '
        'des Zylinders als Polygonlayer. Die 3D-Achse des Zylinders wird zusätzlich '
        'über Start-/Endpunktattribute für den 3D-Viewer gespeichert.'
    )

    INPUT = 'INPUT'
    RADIUS = 'RADIUS'
    OUTPUT = 'OUTPUT'
    DEFAULT_OUTPUT_NAME = 'Zylinder'
    _EPSILON = 1e-9

    def initAlgorithm(self, config=None):
        self.addParameter(
            QgsProcessingParameterVectorLayer(
                self.INPUT,
                self.tr('3D-Linienlayer'),
                [QgsProcessing.TypeVectorLine],
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.RADIUS,
                self.tr('Zylinder-Radius (Layer-Einheiten)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=0.2,
                minValue=0.0001,
            )
        )
        self.addParameter(
            QgsProcessingParameterFeatureSink(
                self.OUTPUT,
                self.tr('Zylinder'),
                QgsProcessing.TypeVectorPolygon,
            )
        )

    def processAlgorithm(self, parameters, context, feedback):
        layer = require_vector_layer(self, parameters, context, self.INPUT, '3D-Linienlayer')

        radius = self.parameterAsDouble(parameters, self.RADIUS, context)
        if radius <= 0.0:
            raise QgsProcessingException(self.tr('Der Zylinder-Radius muss größer als 0 sein.'))

        fields = self._create_output_fields()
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
            configure_layer=self._configure_output_layer,
        )

        created = 0
        skipped = 0
        features = require_non_empty_features(self, layer, '3D-Linien')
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
                    length = self._distance_3d(start, end)
                    if length <= self._EPSILON:
                        continue

                    out_feature = QgsFeature(fields)
                    out_feature.setGeometry(self._footprint_geometry(start, end, radius))
                    out_feature.setAttribute('id', int(created + 1))
                    out_feature.setAttribute('source_layer', layer.name())
                    out_feature.setAttribute('source_fid', int(feature.id()))
                    out_feature.setAttribute('part_idx', int(part_index))
                    out_feature.setAttribute('segment_idx', int(segment_index - 1))
                    out_feature.setAttribute('radius', float(radius))
                    out_feature.setAttribute('diameter', float(radius * 2.0))
                    out_feature.setAttribute('length', float(length))
                    out_feature.setAttribute('min_z', float(min(start[2], end[2])))
                    out_feature.setAttribute('max_z', float(max(start[2], end[2])))
                    out_feature.setAttribute('start_x', float(start[0]))
                    out_feature.setAttribute('start_y', float(start[1]))
                    out_feature.setAttribute('start_z', float(start[2]))
                    out_feature.setAttribute('end_x', float(end[0]))
                    out_feature.setAttribute('end_y', float(end[1]))
                    out_feature.setAttribute('end_z', float(end[2]))
                    sink.addFeature(out_feature, QgsFeatureSink.FastInsert)
                    created += 1

            if created == created_before:
                skipped += 1
            feedback.setProgress(int(feature_index * 100 / total))

        if created == 0:
            raise QgsProcessingException(
                self.tr('Es konnten keine gültigen 3D-Segmente aus den ausgewählten Linien erzeugt werden.')
            )

        feedback.pushInfo(f'{created} Zylindersegment(e) erzeugt.')
        if skipped > 0:
            feedback.pushInfo(f'{skipped} Feature(s) ohne gültige segmentierbare Geometrie übersprungen.')
        return {self.OUTPUT: dest_id}

    @staticmethod
    def _configure_output_layer(layer):
        layer.setCustomProperty('detection_type', 'cylinder')
        layer.setCustomProperty('object_shape', 'cylinder')

    @staticmethod
    def _polygonz_wkb_type():
        for candidate in ('PolygonZ', 'Polygon25D', 'Polygon'):
            value = getattr(QgsWkbTypes, candidate, None)
            if value is not None:
                return value
        raise QgsProcessingException('Polygon-Geometrietyp ist in dieser QGIS-Version nicht verfügbar.')

    @staticmethod
    def _create_output_fields():
        fields = QgsFields()
        longlong_type = getattr(QVariant, 'LongLong', QVariant.Int)
        fields.append(QgsField('id', QVariant.Int))
        fields.append(QgsField('source_layer', QVariant.String))
        fields.append(QgsField('source_fid', longlong_type))
        fields.append(QgsField('part_idx', QVariant.Int))
        fields.append(QgsField('segment_idx', QVariant.Int))
        fields.append(QgsField('radius', QVariant.Double))
        fields.append(QgsField('diameter', QVariant.Double))
        fields.append(QgsField('length', QVariant.Double))
        fields.append(QgsField('min_z', QVariant.Double))
        fields.append(QgsField('max_z', QVariant.Double))
        fields.append(QgsField('start_x', QVariant.Double))
        fields.append(QgsField('start_y', QVariant.Double))
        fields.append(QgsField('start_z', QVariant.Double))
        fields.append(QgsField('end_x', QVariant.Double))
        fields.append(QgsField('end_y', QVariant.Double))
        fields.append(QgsField('end_z', QVariant.Double))
        return fields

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
                    z_value = 0.0
                vertices.append((float(vertex.x()), float(vertex.y()), float(z_value)))
            if vertices:
                parts.append(tuple(vertices))
        return parts

    @classmethod
    def _footprint_geometry(cls, start, end, radius):
        z_value = min(float(start[2]), float(end[2]))
        vertices = cls._footprint_vertices(start, end, radius)
        return QgsGeometry.fromWkt(cls._polygon_wkt(vertices, z_value))

    @classmethod
    def _footprint_vertices(cls, start, end, radius, cap_segments=8):
        start_x, start_y = float(start[0]), float(start[1])
        end_x, end_y = float(end[0]), float(end[1])
        dx = end_x - start_x
        dy = end_y - start_y
        length_xy = math.hypot(dx, dy)

        if length_xy <= cls._EPSILON:
            vertices = []
            total_segments = max(12, cap_segments * 2)
            for index in range(total_segments):
                angle = (2.0 * math.pi * index) / float(total_segments)
                vertices.append((
                    start_x + math.cos(angle) * radius,
                    start_y + math.sin(angle) * radius,
                ))
            return tuple(vertices)

        base_angle = math.atan2(dy, dx)
        vertices = []

        for index in range(cap_segments + 1):
            angle = base_angle + (math.pi / 2.0) + (math.pi * index / float(cap_segments))
            vertices.append((
                start_x + math.cos(angle) * radius,
                start_y + math.sin(angle) * radius,
            ))

        for index in range(cap_segments + 1):
            angle = base_angle - (math.pi / 2.0) + (math.pi * index / float(cap_segments))
            vertices.append((
                end_x + math.cos(angle) * radius,
                end_y + math.sin(angle) * radius,
            ))

        return tuple(vertices)

    @staticmethod
    def _polygon_wkt(vertices, z_value):
        coords = [f'{x} {y} {z_value}' for x, y in vertices]
        if coords:
            coords.append(coords[0])
        return 'PolygonZ ((' + ', '.join(coords) + '))'

    @staticmethod
    def _distance_3d(a, b):
        return math.sqrt(
            (float(b[0]) - float(a[0])) ** 2
            + (float(b[1]) - float(a[1])) ** 2
            + (float(b[2]) - float(a[2])) ** 2
        )
