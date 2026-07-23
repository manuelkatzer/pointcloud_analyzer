# -*- coding: utf-8 -*-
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
    QgsProcessingParameterField,
    QgsProcessingParameterVectorLayer,
    QgsWkbTypes,
)

from ...framework import groups
from ...framework.base_algorithm import BaseProcessingAlgorithm
from ...framework.feature_source import require_non_empty_features, require_vector_layer


class XyzAttributesTo3DPointsAlgorithm(BaseProcessingAlgorithm):
    ALGORITHM_ID = 'xyzattributesto3dpoints'
    DISPLAY_NAME = 'XYZ-Attribute zu 3D-Punkten'
    GROUP_ID, GROUP_NAME = groups.EDITING
    SHORT_HELP = (
        'Erzeugt aus einem Punkt-Layer einen PointZ-Layer. X, Y und Z werden aus '
        'ausgewählten Attributfeldern gelesen. Der Ausgabelayer wird als '
        'viewer-tauglicher 3D-Punkt-Objektlayer markiert.'
    )

    INPUT = 'INPUT'
    X_FIELD = 'X_FIELD'
    Y_FIELD = 'Y_FIELD'
    Z_FIELD = 'Z_FIELD'
    OUTPUT = 'OUTPUT'

    DEFAULT_OUTPUT_NAME = '3D-Punkte aus XYZ-Attributen'

    def initAlgorithm(self, config=None):
        self.addParameter(
            QgsProcessingParameterVectorLayer(
                self.INPUT,
                self.tr('Punkt-Layer'),
                [QgsProcessing.TypeVectorPoint],
            )
        )
        self.addParameter(
            QgsProcessingParameterField(
                self.X_FIELD,
                self.tr('X-Feld'),
                parentLayerParameterName=self.INPUT,
            )
        )
        self.addParameter(
            QgsProcessingParameterField(
                self.Y_FIELD,
                self.tr('Y-Feld'),
                parentLayerParameterName=self.INPUT,
            )
        )
        self.addParameter(
            QgsProcessingParameterField(
                self.Z_FIELD,
                self.tr('Z-Feld'),
                parentLayerParameterName=self.INPUT,
            )
        )
        self.addParameter(
            QgsProcessingParameterFeatureSink(
                self.OUTPUT,
                self.tr('3D-Punkte'),
                QgsProcessing.TypeVectorPoint,
            )
        )

    def processAlgorithm(self, parameters, context, feedback):
        layer = require_vector_layer(self, parameters, context, self.INPUT, 'Punkt-Layer')
        features = require_non_empty_features(self, layer, 'Punkte')

        x_field = (self.parameterAsString(parameters, self.X_FIELD, context) or '').strip()
        y_field = (self.parameterAsString(parameters, self.Y_FIELD, context) or '').strip()
        z_field = (self.parameterAsString(parameters, self.Z_FIELD, context) or '').strip()
        for label, field_name in (('X-Feld', x_field), ('Y-Feld', y_field), ('Z-Feld', z_field)):
            self._validate_field(layer, field_name, label)

        fields = self._create_output_fields(layer.fields())
        sink, dest_id = self.create_feature_sink(
            parameters,
            context,
            self.OUTPUT,
            fields,
            self._pointz_wkb_type(),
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

            point = self._feature_xyz_from_attributes(feature, x_field, y_field, z_field)
            if point is None:
                skipped += 1
                feedback.setProgress(int(feature_index * 100 / total))
                continue

            x, y, z = point
            out_feature = QgsFeature(fields)
            out_feature.setGeometry(QgsGeometry.fromWkt(self._point_wkt(x, y, z)))
            self._copy_attributes(feature, out_feature)
            out_feature.setAttribute('x', float(x))
            out_feature.setAttribute('y', float(y))
            out_feature.setAttribute('z', float(z))
            out_feature.setAttribute('min_z', float(z))
            out_feature.setAttribute('max_z', float(z))
            self._add_feature(sink, out_feature, add_feature_mode)
            created += 1
            feedback.setProgress(int(feature_index * 100 / total))

        if created == 0:
            raise QgsProcessingException(
                self.tr('Es konnten keine gültigen 3D-Punkte aus den Attributen erzeugt werden.')
            )

        feedback.pushInfo(f'{created} 3D-Punkt(e) erzeugt.')
        if skipped > 0:
            feedback.pushInfo(f'{skipped} Feature(s) mit ungültigen XYZ-Werten übersprungen.')
        return {self.OUTPUT: dest_id}

    @staticmethod
    def configure_output_layer(layer):
        layer.setCustomProperty('detection_type', 'point')

    @staticmethod
    def _validate_field(layer, field_name, label):
        if not field_name:
            raise QgsProcessingException(f'{label} wurde nicht angegeben.')
        if layer.fields().lookupField(field_name) < 0:
            raise QgsProcessingException(f'{label} "{field_name}" ist im Layer nicht vorhanden.')

    @classmethod
    def _feature_xyz_from_attributes(cls, feature, x_field, y_field, z_field):
        x = cls._attribute_float(feature, x_field)
        y = cls._attribute_float(feature, y_field)
        z = cls._attribute_float(feature, z_field)
        if x is None or y is None or z is None:
            return None
        return float(x), float(y), float(z)

    @staticmethod
    def _attribute_float(feature, field_name):
        if not field_name or feature.fields().lookupField(field_name) < 0:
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

        for field_name in ('x', 'y', 'z', 'min_z', 'max_z'):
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
    def _pointz_wkb_type():
        for candidate in ('PointZ', 'Point25D', 'Point'):
            value = getattr(QgsWkbTypes, candidate, None)
            if value is not None:
                return value
        raise QgsProcessingException('Point-Geometrietyp ist in dieser QGIS-Version nicht verfügbar.')

    @staticmethod
    def _point_wkt(x, y, z):
        return f'PointZ ({float(x)} {float(y)} {float(z)})'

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
