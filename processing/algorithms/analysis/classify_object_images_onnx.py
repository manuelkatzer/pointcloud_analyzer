# -*- coding: utf-8 -*-
import os

from qgis.PyQt.QtCore import QVariant
from qgis.core import (
    QgsFeature,
    QgsField,
    QgsProcessing,
    QgsProcessingAlgorithm,
    QgsProcessingException,
    QgsProcessingParameterField,
    QgsProcessingParameterFile,
    QgsProcessingParameterNumber,
    QgsProcessingParameterString,
)

from ....classification.onnx_image_classifier import ClassifierError, OnnxImageClassifier
from ...framework import groups
from ...framework.vector_transform_algorithm import BaseVectorTransformAlgorithm


class ClassifyObjectImagesOnnxAlgorithm(BaseVectorTransformAlgorithm):
    ALGORITHM_ID = 'classifyobjectimagesonnx'
    DISPLAY_NAME = 'Objektbilder per ONNX klassifizieren'
    GROUP_ID, GROUP_NAME = groups.STRUCTURES
    SHORT_HELP = (
        'Liest Bildpfade aus einem Objekt-Layer, klassifiziert die Bilder mit einem ONNX-Modell '
        'und schreibt das Top-1-Ergebnis in einen neuen Ausgabe-Layer. '
        'Standardmäßig werden panorama_crop und type verwendet. '
        'Die ONNX-Inferenz ist auf Ultralytics-Klassifikationsmodelle mit task=classify ausgelegt.'
    )

    INPUT_LABEL = 'Objekt-Layer'
    OUTPUT_LABEL = 'Klassifizierter Objekt-Layer'
    DEFAULT_OUTPUT_NAME = 'Objekte klassifiziert'

    MODEL = 'MODEL'
    IMAGE_FIELD = 'IMAGE_FIELD'
    TARGET_FIELD = 'TARGET_FIELD'
    CLASS_NAMES = 'CLASS_NAMES'
    INPUT_SIZE = 'INPUT_SIZE'

    DEFAULT_IMAGE_FIELD = 'panorama_crop'
    DEFAULT_TARGET_FIELD = 'type'

    def flags(self):
        return super().flags() | QgsProcessingAlgorithm.FlagNoThreading

    def build_parameters(self):
        self.addParameter(
            QgsProcessingParameterFile(
                self.MODEL,
                self.tr('ONNX-Modell'),
                extension='onnx',
            )
        )
        self.addParameter(
            QgsProcessingParameterField(
                self.IMAGE_FIELD,
                self.tr('Bildpfad-Feld'),
                parentLayerParameterName=self.INPUT,
                defaultValue=self.DEFAULT_IMAGE_FIELD,
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.TARGET_FIELD,
                self.tr('Zielfeld für Klassifikation'),
                defaultValue=self.DEFAULT_TARGET_FIELD,
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.CLASS_NAMES,
                self.tr('Klassenamen (optional: CSV, JSON oder Dateipfad)'),
                defaultValue='',
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.INPUT_SIZE,
                self.tr('Manuelle Eingabegröße in Pixel (0 = aus ONNX ableiten)'),
                type=QgsProcessingParameterNumber.Integer,
                defaultValue=0,
                minValue=0,
            )
        )

    def prepare_transform(self, parameters, context, layer, feedback):
        model_path = self.parameterAsString(parameters, self.MODEL, context)
        if not model_path:
            raise QgsProcessingException(self.tr('Keine ONNX-Datei ausgewählt.'))

        self._image_field = (self.parameterAsString(parameters, self.IMAGE_FIELD, context) or self.DEFAULT_IMAGE_FIELD).strip()
        self._target_field = (self.parameterAsString(parameters, self.TARGET_FIELD, context) or self.DEFAULT_TARGET_FIELD).strip()
        if not self._target_field:
            raise QgsProcessingException(self.tr('Zielfeld für Klassifikation ist leer.'))

        self._require_existing_field(layer, self._image_field, 'Bildpfad-Feld')
        class_names = self.parameterAsString(parameters, self.CLASS_NAMES, context)
        input_size = self.parameterAsInt(parameters, self.INPUT_SIZE, context)

        try:
            self._classifier = OnnxImageClassifier(
                model_path=model_path,
                class_names=class_names,
                input_size=input_size,
            )
        except ClassifierError as exc:
            raise QgsProcessingException(str(exc)) from exc

        metadata = getattr(self._classifier, 'metadata', None)
        if metadata is not None:
            class_count = len(getattr(metadata, 'class_names', ()) or ())
            height, width = metadata.image_size
            feedback.pushInfo(
                f'Modell erkannt: task={metadata.task}, imgsz={height}x{width}, classes={class_count}.'
            )

        self._classified_count = 0
        self._skipped_count = 0
        self._backend_logged = False

    def output_fields(self, layer):
        fields = self.clone_fields(layer.fields())
        if fields.lookupField(self._target_field) < 0:
            fields.append(QgsField(self._target_field, QVariant.String))
        return fields

    def transform_features(self, feature, layer, fields, context, feedback):
        out_feature = QgsFeature(fields)
        out_feature.setGeometry(feature.geometry())
        self._copy_attributes(feature, out_feature)

        image_reference = self._feature_string(feature, self._image_field)
        if not image_reference:
            self._skipped_count += 1
            return out_feature

        image_path = self._resolve_image_path(layer, image_reference)
        if not os.path.exists(image_path):
            self._warn(feedback, f'Bilddatei für Feature {feature.id()} nicht gefunden: {image_path}')
            self._skipped_count += 1
            return out_feature

        try:
            result = self._classifier.classify_file(image_path)
        except ClassifierError as exc:
            self._warn(feedback, f'Feature {feature.id()} konnte nicht klassifiziert werden: {exc}')
            self._skipped_count += 1
            return out_feature

        if not self._backend_logged:
            backend = getattr(self._classifier, 'image_backend', 'unknown')
            feedback.pushInfo(f'Bildladepfad: {backend}.')
            self._backend_logged = True

        out_feature.setAttribute(self._target_field, str(result.label))
        self._classified_count += 1
        return out_feature

    def after_transform(self, layer, created_count: int, feedback):
        if self._classified_count == 0:
            raise QgsProcessingException(self.tr('Keine Bilder konnten klassifiziert werden.'))

        feedback.pushInfo(f'{self._classified_count} Objektbild(er) klassifiziert.')
        if self._skipped_count:
            feedback.pushInfo(f'{self._skipped_count} Objekt(e) wurden übersprungen.')
        feedback.pushInfo(f'{created_count} Objekt(e) in Ausgabe-Layer geschrieben.')

    def _require_existing_field(self, layer, field_name: str, label: str) -> int:
        if not field_name:
            raise QgsProcessingException(self.tr(f'{label} ist leer.'))

        field_idx = layer.fields().lookupField(field_name)
        if field_idx < 0:
            raise QgsProcessingException(self.tr(f"{label} '{field_name}' existiert nicht im Objekt-Layer '{layer.name()}'."))  # noqa: E501
        return field_idx

    @staticmethod
    def _copy_attributes(source_feature, target_feature):
        fields = source_feature.fields()
        for index in range(fields.count()):
            field_name = fields.at(index).name()
            target_feature.setAttribute(field_name, source_feature[field_name])

    @staticmethod
    def _feature_string(feature, field_name: str) -> str:
        try:
            value = feature[field_name]
        except Exception:
            return ''
        if value is None:
            return ''
        return str(value).strip()

    @staticmethod
    def _resolve_image_path(layer, image_reference: str) -> str:
        expanded = os.path.expandvars(os.path.expanduser(str(image_reference).strip()))
        if os.path.isabs(expanded) or os.path.exists(expanded):
            return expanded

        layer_source = ''
        if hasattr(layer, 'source'):
            try:
                layer_source = layer.source() or ''
            except Exception:
                layer_source = ''

        if layer_source and os.path.isabs(layer_source):
            candidate = os.path.abspath(os.path.join(os.path.dirname(layer_source), expanded))
            if os.path.exists(candidate):
                return candidate

        return expanded

    @staticmethod
    def _warn(feedback, message: str):
        if hasattr(feedback, 'reportError'):
            feedback.reportError(message)
        else:
            feedback.pushInfo(message)
