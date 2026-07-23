# -*- coding: utf-8 -*-
import math

from qgis.PyQt.QtCore import QVariant
from qgis.core import QgsFeature, QgsField, QgsProcessingException

from ...framework import groups
from ...framework.vector_transform_algorithm import BaseVectorTransformAlgorithm


class SyncGeometryAttributesToObjectFieldsAlgorithm(BaseVectorTransformAlgorithm):
    ALGORITHM_ID = 'syncgeometryattributestoobjectfields'
    DISPLAY_NAME = 'Geometrieattribute in Objektfelder übernehmen'
    GROUP_ID, GROUP_NAME = groups.EDITING
    SHORT_HELP = (
        'Übernimmt die aktuellen Geometrieattribute eines Objekt-Layers in einen neuen '
        'Ausgabe-Layer. Die Felder x, y, min_z, max_z, height und diameter werden dabei '
        'angelegt oder überschrieben.'
    )

    INPUT_LABEL = 'Objekt-Layer'
    OUTPUT_LABEL = 'Objekt-Layer mit synchronisierten Geometriefeldern'
    DEFAULT_OUTPUT_NAME = 'Objektfelder synchronisiert'

    TARGET_FIELDS = (
        ('x', QVariant.Double),
        ('y', QVariant.Double),
        ('min_z', QVariant.Double),
        ('max_z', QVariant.Double),
        ('height', QVariant.Double),
        ('diameter', QVariant.Double),
    )

    def output_fields(self, layer):
        fields = self.clone_fields(layer.fields())
        existing_names = {fields.at(index).name() for index in range(fields.count())}
        for field_name, variant_type in self.TARGET_FIELDS:
            if field_name not in existing_names:
                fields.append(QgsField(field_name, variant_type))
                existing_names.add(field_name)
        return fields

    def transform_features(self, feature, layer, fields, context, feedback):
        values = self._feature_values(feature)
        out_feature = QgsFeature(fields)
        out_feature.setGeometry(feature.geometry())
        self._copy_attributes(feature, out_feature)
        for field_name, value in values.items():
            out_feature.setAttribute(field_name, value)
        return out_feature

    def after_transform(self, layer, created_count: int, feedback):
        feedback.pushInfo(f'{created_count} Objekt(e) synchronisiert.')

    @staticmethod
    def _copy_attributes(source_feature, target_feature):
        fields = source_feature.fields()
        for index in range(fields.count()):
            field_name = fields.at(index).name()
            target_feature.setAttribute(field_name, source_feature[field_name])

    def _feature_values(self, feature):
        geom = feature.geometry()
        if geom is None or geom.isEmpty():
            raise QgsProcessingException(self.tr('Feature ohne Geometrie kann nicht synchronisiert werden.'))

        centroid = geom.centroid().asPoint()
        bbox = geom.boundingBox()
        min_z = self._geometry_min_z(feature)
        max_z = self._attribute_float(feature, 'max_z')
        if max_z is None:
            height = self._attribute_float(feature, 'height')
            max_z = min_z + height if height is not None else min_z
        if max_z < min_z:
            max_z = min_z

        diameter = max(bbox.width(), bbox.height())
        height = max_z - min_z

        return {
            'x': float(centroid.x()),
            'y': float(centroid.y()),
            'min_z': float(min_z),
            'max_z': float(max_z),
            'height': float(height),
            'diameter': float(diameter),
        }

    def _geometry_min_z(self, feature):
        geom = feature.geometry()
        min_z = None
        for vertex in geom.vertices():
            try:
                z_value = float(vertex.z())
            except Exception:
                continue
            if math.isnan(z_value):
                continue
            min_z = z_value if min_z is None else min(min_z, z_value)

        if min_z is not None:
            return min_z

        attr_min_z = self._attribute_float(feature, 'min_z')
        return attr_min_z if attr_min_z is not None else 0.0

    @staticmethod
    def _attribute_float(feature, field_name):
        if feature.fields().lookupField(field_name) < 0:
            return None
        value = feature[field_name]
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
