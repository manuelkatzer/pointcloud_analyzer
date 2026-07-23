# -*- coding: utf-8 -*-
"""Framework base for point cloud detection algorithms.

Concrete detectors only declare a DetectionAlgorithmDefinition plus their
parameters; this module drives the shared load/detect/write pipeline.
"""
from dataclasses import dataclass, replace
import time

from qgis.core import (
    QgsProcessing,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterFeatureSink,
    QgsProcessingParameterMultipleLayers,
)

from .base_algorithm import BaseProcessingAlgorithm
from .feature_source import require_pointcloud_layers
from .pointcloud_source import PointCloudSource, PointCloudSourceError


@dataclass(frozen=True)
class DetectionAlgorithmDefinition:
    """Declarative description of a detection algorithm: detector factory, options type, output schema, and optional debug output."""

    key: str
    display_name: str
    options_type: type
    detector_factory: callable
    schema: object
    default_output_name: str
    debug_enabled_by_default: bool = False
    debug_writer: object | None = None
    debug_output_name: str = 'Debug: Kandidaten-Zellen'


class BaseDetectionAlgorithm(BaseProcessingAlgorithm):
    """Generic orchestration layer for geometric detection algorithms."""

    INPUT = 'INPUT'
    OUTPUT = 'OUTPUT'
    DEBUG_OUTPUT = 'DEBUG_OUTPUT'
    DEBUG_ENABLED = 'DEBUG_ENABLED'

    def initAlgorithm(self, config=None):
        """Add the standard input/output parameters plus algorithm-specific ones from build_parameters()."""
        definition = self.definition()
        self.addParameter(
            QgsProcessingParameterMultipleLayers(
                self.INPUT,
                self.tr('Punktwolken-Layer'),
                self.pointcloud_input_type(),
            )
        )
        self.build_parameters()

        if definition.debug_writer is not None:
            self.addParameter(
                QgsProcessingParameterBoolean(
                    self.DEBUG_ENABLED,
                    self.tr('Debug-Layer ausgeben (Kandidaten-Zellen)'),
                    defaultValue=definition.debug_enabled_by_default,
                )
            )

        self.addParameter(
            QgsProcessingParameterFeatureSink(
                self.OUTPUT,
                self.tr(definition.default_output_name),
                self._schema_vector_output_type(definition.schema),
            )
        )

        if definition.debug_writer is not None:
            self.addParameter(
                QgsProcessingParameterFeatureSink(
                    self.DEBUG_OUTPUT,
                    self.tr(definition.debug_output_name),
                    QgsProcessing.TypeVectorPolygon,
                    optional=True,
                )
            )

    def processAlgorithm(self, parameters, context, feedback):
        """Run detection over all selected point cloud layers and write results to the sink.

        Layers that fail to load are reported and skipped; returns ``{}`` when
        no layer could be processed. In multi-layer runs the result object ids
        are renumbered consecutively across layers. An optional debug sink is
        filled when the definition provides a debug writer and the user enabled
        the debug output.
        """
        definition = self.definition()
        schema = definition.schema
        self._registered_output_layers = []

        layers = require_pointcloud_layers(self, parameters, context, self.INPUT, 'Quell-Punktwolke')
        primary_layer = layers[0]
        options = self.options_from_parameters(parameters, context)
        self.log_detection_start(options, feedback)

        fields = schema.create_fields()
        sink, dest_id = self.create_feature_sink(
            parameters,
            context,
            self.OUTPUT,
            fields,
            schema.geometry_type(),
            primary_layer.crs(),
            default_layer_name=definition.default_output_name,
            error_message='Ausgabe-Sink konnte nicht erstellt werden.',
            feedback=feedback,
            suppress_child_loading=True,
            configure_layer=schema.configure_loaded_layer,
        )

        debug_writer = definition.debug_writer
        debug_sink = None
        debug_dest_id = None
        debug_fields = None
        if debug_writer is not None and self.parameterAsBool(parameters, self.DEBUG_ENABLED, context):
            debug_fields = debug_writer.create_fields()
            debug_sink, debug_dest_id = self.create_feature_sink(
                parameters,
                context,
                self.DEBUG_OUTPUT,
                debug_fields,
                debug_writer.geometry_type(),
                primary_layer.crs(),
                default_layer_name=definition.debug_output_name,
                error_message='Debug-Ausgabe-Sink konnte nicht erstellt werden.',
                feedback=feedback,
                suppress_child_loading=True,
            )

        detector = definition.detector_factory(options)
        total_load_seconds = 0.0
        total_detect_seconds = 0.0
        total_write_seconds = 0.0
        total_debug_seconds = 0.0
        add_feature_mode = self._resolve_fast_insert_mode()
        total_results = 0
        next_result_id = 1
        total_layers = max(len(layers), 1)
        processed_layers = 0

        for layer_index, layer in enumerate(layers, start=1):
            if feedback.isCanceled():
                break

            file_path = layer.source()
            streams_file = bool(getattr(detector, 'wants_file_input', False)) and callable(
                getattr(detector, 'detect_file', None)
            )

            pointcloud = None
            load_elapsed = 0.0
            if streams_file:
                feedback.pushInfo(
                    f'Streame Punktwolke {layer_index}/{len(layers)}: {file_path}'
                    if len(layers) > 1 else f'Streame Punktwolke: {file_path}'
                )
            else:
                if len(layers) == 1:
                    feedback.pushInfo(f'Lade Punktwolke: {file_path}')
                else:
                    feedback.pushInfo(f'Lade Punktwolke {layer_index}/{len(layers)}: {file_path}')

                try:
                    load_started = time.perf_counter()
                    pointcloud, load_info = self._load_pointcloud_bundle(file_path)
                    load_elapsed = time.perf_counter() - load_started
                except PointCloudSourceError as exc:
                    feedback.reportError(str(exc))
                    continue

                self._push_pointcloud_load_feedback(load_info, feedback)
                feedback.pushInfo(f'{len(pointcloud.xyz)} Punkte geladen in {load_elapsed:.2f}s')

            processed_layers += 1
            total_load_seconds += load_elapsed

            try:
                detect_started = time.perf_counter()
                if streams_file:
                    results = detector.detect_file(file_path)
                else:
                    results = detector.detect(pointcloud.xyz)
                detect_elapsed = time.perf_counter() - detect_started
            except PointCloudSourceError as exc:
                feedback.reportError(str(exc))
                continue
            total_detect_seconds += detect_elapsed
            if len(layers) > 1:
                results = self._renumber_results(results, next_result_id)
                next_result_id += len(results)
            total_results += len(results)
            feedback.pushInfo(f'Detektion: {len(results)} Objekt(e) in {detect_elapsed:.2f}s')
            self._push_detector_stats(detector, feedback)

            write_started = time.perf_counter()
            for result in results:
                self._add_feature(sink, schema.result_to_feature(result, fields), add_feature_mode)
            write_elapsed = time.perf_counter() - write_started
            total_write_seconds += write_elapsed
            feedback.pushInfo(f'Ausgabe: {len(results)} Feature(s) in {write_elapsed:.2f}s')

            if debug_sink is not None and pointcloud is not None:
                debug_started = time.perf_counter()
                debug_writer.write(pointcloud.xyz, options, debug_sink, debug_fields, feedback)
                debug_elapsed = time.perf_counter() - debug_started
                total_debug_seconds += debug_elapsed
                feedback.pushInfo(f'Debug-Ausgabe in {debug_elapsed:.2f}s')

            # Release the cloud before the next layer loads, otherwise two
            # full clouds are in memory at once during multi-layer runs.
            pointcloud = None

            feedback.setProgress(int(layer_index * 100 / total_layers))

        if processed_layers == 0:
            return {}

        self.log_detection_complete([None] * total_results, feedback)
        feedback.pushInfo(
            'Zeit gesamt: '
            f'Laden {total_load_seconds:.2f}s, '
            f'Detektion {total_detect_seconds:.2f}s, '
            f'Ausgabe {total_write_seconds:.2f}s'
            + (
                f', Debug {total_debug_seconds:.2f}s'
                if debug_sink is not None else ''
            )
        )
        output = {self.OUTPUT: dest_id}
        if debug_dest_id is not None:
            output[self.DEBUG_OUTPUT] = debug_dest_id

        feedback.pushInfo('Fertig.')
        return output

    def log_detection_start(self, options, feedback):
        """Log the start of the detection run; subclasses may add option details."""
        feedback.pushInfo(f'Starte {self.definition().display_name}...')

    def log_detection_complete(self, results, feedback):
        """Log the total number of detected objects."""
        feedback.pushInfo(f'{len(results)} Objekt(e) erkannt')

    def definition(self) -> DetectionAlgorithmDefinition:
        """Return the DetectionAlgorithmDefinition for this algorithm; must be implemented by subclasses."""
        raise NotImplementedError('Detection algorithm must implement definition().')

    def build_parameters(self):
        """Add algorithm-specific parameters; must be implemented by subclasses."""
        raise NotImplementedError('Detection algorithm must implement build_parameters().')

    def options_from_parameters(self, parameters, context):
        """Build the detector options object from parameter values; must be implemented by subclasses."""
        raise NotImplementedError('Detection algorithm must implement options_from_parameters().')

    @staticmethod
    def _schema_vector_output_type(schema) -> int:
        """Return the schema's vector output type, defaulting to polygons."""
        if hasattr(schema, 'vector_output_type'):
            return schema.vector_output_type()
        return QgsProcessing.TypeVectorPolygon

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

    @staticmethod
    def _load_pointcloud_bundle(file_path: str):
        """Load a point cloud and normalize the result to a (pointcloud, load_info) tuple."""
        loaded = PointCloudSource.load_xyz(file_path)
        if isinstance(loaded, tuple):
            return loaded
        return loaded, None

    @staticmethod
    def _push_detector_stats(detector, feedback) -> None:
        """Push per-phase timing and count statistics from the detector's last run to the log, if available."""
        stats = getattr(detector, 'last_run_stats', None)
        if not stats:
            return

        execution_mode = stats.get('execution_mode', 'single')
        prefix = 'Detektionsphasen'
        if execution_mode == 'parallel_chunks':
            prefix = 'Detektionsphasen (Worker-Summe)'
            feedback.pushInfo(
                'Detektionsmodus: '
                f'Parallel-Chunks mit {stats.get("chunk_count", 0)} Chunk(s) und '
                f'{stats.get("worker_count", 0)} Worker(s)'
            )

        feedback.pushInfo(
            f'{prefix}: '
            f'prepare {stats.get("prepare_seconds", 0.0):.2f}s, '
            f'grid {stats.get("grid_seconds", 0.0):.2f}s, '
            f'analyze {stats.get("analyze_seconds", 0.0):.2f}s, '
            f'boost {stats.get("boost_seconds", 0.0):.2f}s, '
            f'cluster {stats.get("cluster_seconds", 0.0):.2f}s, '
            f'validate {stats.get("validate_seconds", 0.0):.2f}s'
        )
        feedback.pushInfo(
            'Detektionsmengen: '
            f'points {stats.get("prepared_points", 0)}, '
            f'cells {stats.get("grid_cells", 0)}, '
            f'candidates {stats.get("candidate_cells", 0)}, '
            f'boosted {stats.get("boosted_cells", 0)}, '
            f'clusters {stats.get("clusters", 0)}, '
            f'results {stats.get("results", 0)}'
        )

    @staticmethod
    def _push_pointcloud_load_feedback(load_info, feedback) -> None:
        """Report how the point cloud was loaded (COPC subset, chunked, fallback, or full). No-op for None."""
        if load_info is None:
            return
        if load_info.mode == 'copc_subset':
            feedback.pushInfo('COPC-Teilbereich wurde erfolgreich geladen.')
        elif load_info.mode == 'chunk_subset':
            if load_info.message:
                feedback.pushWarning(
                    f'COPC-Teilbereich nicht verfuegbar, verwende chunkweises Laden. Grund: {load_info.message}'
                )
            else:
                feedback.pushInfo('Punktwolken-Ausschnitt wurde chunkweise aus der Quelldatei geladen.')
        elif load_info.mode == 'copc_fallback':
            if load_info.message:
                feedback.pushWarning(
                    f'COPC-Teilbereich nicht verfuegbar, verwende Voll-Laden. Grund: {load_info.message}'
                )
            else:
                feedback.pushWarning('COPC-Teilbereich nicht verfuegbar, verwende Voll-Laden.')
        else:
            feedback.pushInfo('Punktwolke wurde vollstaendig geladen.')

    @staticmethod
    def _renumber_results(results, first_result_id: int):
        """Return copies of the results with consecutive object_ids starting at first_result_id."""
        next_result_id = int(first_result_id)
        renumbered_results = []
        for result in results:
            renumbered_results.append(replace(result, object_id=next_result_id))
            next_result_id += 1
        return renumbered_results

