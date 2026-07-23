# -*- coding: utf-8 -*-
"""Framework base for feature-by-feature vector layer transformations.

Subclasses implement transform_features() and optionally override the output
schema hooks; this module drives the shared read/transform/write loop.
"""
from abc import abstractmethod

from qgis.core import (
    QgsFeature,
    QgsProcessing,
    QgsProcessingException,
    QgsProcessingParameterFeatureSink,
    QgsProcessingParameterVectorLayer,
)

from .base_algorithm import BaseProcessingAlgorithm
from .feature_source import require_non_empty_features, require_vector_layer


class BaseVectorTransformAlgorithm(BaseProcessingAlgorithm):
    """Copy-on-write base for vector-layer transformations."""

    INPUT = 'INPUT'
    OUTPUT = 'OUTPUT'
    INPUT_LABEL = 'Eingabelayer'
    OUTPUT_LABEL = 'Ausgabe'
    DEFAULT_OUTPUT_NAME = ''

    def initAlgorithm(self, config=None):
        """Add the input layer, subclass parameters from build_parameters(), and the output sink."""
        self.addParameter(
            QgsProcessingParameterVectorLayer(
                self.INPUT,
                self.tr(self.INPUT_LABEL),
                [self.vector_input_type()],
            )
        )
        self.build_parameters()
        self.addParameter(
            QgsProcessingParameterFeatureSink(
                self.OUTPUT,
                self.tr(self.OUTPUT_LABEL),
                self.vector_output_type(),
            )
        )

    def processAlgorithm(self, parameters, context, feedback):
        """Read all input features, transform each one, and write the results to the sink.

        transform_features() may return None, a single QgsFeature, or an
        iterable of features per input feature. Raises QgsProcessingException
        when the input is empty or no output feature was created.
        """
        layer = require_vector_layer(self, parameters, context, self.INPUT, self.INPUT_LABEL)
        features = require_non_empty_features(self, layer, self.INPUT_LABEL)

        self.prepare_transform(parameters, context, layer, feedback)

        fields = self.output_fields(layer)
        geometry_type = self.output_geometry_type(layer)
        crs = self.output_crs(layer)
        sink, dest_id = self.create_feature_sink(
            parameters,
            context,
            self.OUTPUT,
            fields,
            geometry_type,
            crs,
            default_layer_name=self.DEFAULT_OUTPUT_NAME or None,
            input_layer_name=layer.name(),
            error_message='Ausgabe-Sink konnte nicht erstellt werden.',
            feedback=feedback,
            configure_layer=self.configure_output_layer,
        )

        created = 0
        total = max(len(features), 1)
        add_feature_mode = self._resolve_fast_insert_mode()
        for feature_index, feature in enumerate(features, start=1):
            if feedback.isCanceled():
                break

            transformed_features = self.transform_features(feature, layer, fields, context, feedback)
            if transformed_features is None:
                transformed_features = []
            elif isinstance(transformed_features, QgsFeature):
                transformed_features = [transformed_features]

            for out_feature in transformed_features:
                self._add_feature(sink, out_feature, add_feature_mode)
                created += 1

            feedback.setProgress(int(feature_index * 100 / total))

        if created == 0:
            raise QgsProcessingException(self.tr(self.empty_output_error_message()))

        self.after_transform(layer, created, feedback)
        return {self.OUTPUT: dest_id}

    def build_parameters(self):
        """Hook for subclasses to add extra parameters; default adds none."""
        return None

    def prepare_transform(self, parameters, context, layer, feedback):
        """Hook called once before the feature loop; default does nothing."""
        return None

    def output_fields(self, layer):
        """Fields of the output layer; defaults to a copy of the input fields."""
        return self.clone_fields(layer.fields())

    def output_geometry_type(self, layer):
        """Geometry type of the output layer; defaults to the input layer type."""
        return layer.wkbType()

    def output_crs(self, layer):
        """CRS of the output layer; defaults to the input layer CRS."""
        return layer.crs()

    def configure_output_layer(self, layer):
        """Hook to configure the loaded output layer (e.g. styling); default does nothing."""
        return None

    def after_transform(self, layer, created_count: int, feedback):
        """Hook called after a successful run; default logs the created feature count."""
        feedback.pushInfo(f"{created_count} Feature(s) im Layer '{layer.name()}' erzeugt.")

    def empty_output_error_message(self) -> str:
        """Error message used when the transform produced no output features."""
        return 'Es konnten keine Ausgabe-Features erzeugt werden.'

    @abstractmethod
    def transform_features(self, feature, layer, fields, context, feedback):
        """Return one, many, or zero output features for a single input feature."""

    @staticmethod
    def vector_input_type():
        """Accepted input vector type, with a polygon fallback for older QGIS builds."""
        return getattr(
            QgsProcessing,
            'TypeVectorAnyGeometry',
            getattr(QgsProcessing, 'TypeVectorPolygon', 0),
        )

    @staticmethod
    def vector_output_type():
        """Produced output vector type, with a polygon fallback for older QGIS builds."""
        return getattr(
            QgsProcessing,
            'TypeVectorAnyGeometry',
            getattr(QgsProcessing, 'TypeVectorPolygon', 0),
        )

    @staticmethod
    def _resolve_fast_insert_mode():
        """Return QgsFeatureSink.FastInsert if available in this QGIS build, otherwise None."""
        try:
            from qgis.core import QgsFeatureSink

            return QgsFeatureSink.FastInsert
        except Exception:
            return None

    @staticmethod
    def _add_feature(sink, feature, add_feature_mode=None) -> None:
        """Add a feature to the sink, retrying without the insert mode flag if the sink does not accept it."""
        if add_feature_mode is None:
            sink.addFeature(feature)
            return

        try:
            sink.addFeature(feature, add_feature_mode)
        except TypeError:
            sink.addFeature(feature)
