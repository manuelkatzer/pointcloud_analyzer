# -*- coding: utf-8 -*-
"""Framework bases for object export algorithms.

Provides shared helpers for turning object layer features into ExportItems,
writing export index layers, manifest-file exports, and per-object point
cloud exports with chunked loading.
"""
from abc import abstractmethod
from dataclasses import dataclass, replace
import os

from qgis.core import (
    QgsFeature,
    QgsField,
    QgsFields,
    QgsProcessing,
    QgsProcessingException,
    QgsProcessingParameterFeatureSink,
    QgsProcessingParameterFileDestination,
    QgsProcessingParameterPointCloudLayer,
    QgsProcessingParameterVectorLayer,
    QgsWkbTypes,
)

from qgis.PyQt.QtCore import QVariant

from ...export.adapters import build_manifest, feature_source_name, feature_to_export_object, sanitize_file_name
from ...export.naming import build_object_key
from .base_algorithm import BaseProcessingAlgorithm
from .feature_source import require_non_empty_features, require_pointcloud_layer, require_vector_layer
from .pointcloud_chunking import PointCloudChunkExecutor, build_export_bounds, build_spatial_chunks
from .pointcloud_source import PointCloudSource, PointCloudSourceError


@dataclass(frozen=True)
class ExportItem:
    """A single feature prepared for export, including its stable export id and object key."""

    feature_id: int
    feature: object
    export_object: object
    row_number: int = 0
    export_id: int = 0
    object_key: str = ''
    source_key: object = None
    source_layer_name: str = ''
    type_sort_key: str | None = None


class BaseObjectExportAlgorithm(BaseProcessingAlgorithm):
    """Shared helpers for algorithms exporting object layer features."""

    INPUT = 'INPUT'
    OUTPUT = 'OUTPUT'
    INDEX_OUTPUT = 'INDEX_OUTPUT'

    def build_export_items(self, features):
        """Build ExportItems for features from a single unnamed source group."""
        return self.build_export_items_for_feature_groups([(None, '', features)])

    def build_export_items_for_feature_groups(self, feature_groups):
        """Convert (source_key, layer_name, features) groups into ExportItems with assigned export ids.

        Raises QgsProcessingException when a feature cannot be converted into
        an export object.
        """
        items = []
        row_number = 0
        for source_key, source_layer_name, features in feature_groups:
            for feature in features:
                row_number += 1
                try:
                    export_object = feature_to_export_object(feature)
                except ValueError as exc:
                    raise QgsProcessingException(str(exc)) from exc
                items.append(
                    ExportItem(
                        feature_id=int(feature.id()),
                        feature=feature,
                        export_object=export_object,
                        row_number=row_number,
                        source_key=source_key,
                        source_layer_name=str(source_layer_name or ''),
                        type_sort_key=self._feature_type_sort_key(feature),
                    )
                )
        return self._assign_export_ids(items)

    @classmethod
    def _assign_export_ids(cls, items):
        """Assign consecutive export ids and object keys, ordering by 'type' attribute when present."""
        if any(item.type_sort_key is not None for item in items):
            ordered_items = sorted(
                items,
                key=lambda item: (
                    item.type_sort_key is None,
                    item.type_sort_key or '',
                    item.row_number,
                ),
            )
        else:
            ordered_items = list(items)

        assigned = []
        for export_id, item in enumerate(ordered_items, start=1):
            object_key = build_object_key(export_id=export_id)
            cls._attach_export_identity(item.export_object, export_id, object_key)
            assigned.append(replace(item, export_id=export_id, object_key=object_key))
        return assigned

    @staticmethod
    def _attach_export_identity(export_object, export_id: int, object_key: str):
        """Best-effort write of export_id/object_key onto the export object; failures are ignored."""
        try:
            setattr(export_object, 'export_id', int(export_id))
            setattr(export_object, 'object_key', str(object_key))
        except Exception:
            pass

    @staticmethod
    def _feature_type_sort_key(feature):
        """Return the casefolded 'type' attribute for sorting, or None when the field is absent."""
        fields = feature.fields()
        if fields is None or not hasattr(fields, 'lookupField'):
            return None

        type_idx = fields.lookupField('type')
        if type_idx < 0:
            return None

        value = feature.attribute(type_idx)
        if value is None:
            return ''
        return str(value).strip().casefold()

    @staticmethod
    def build_export_bounds(items):
        """Compute the spatial bounds covering the given export items."""
        return build_export_bounds(items)

    @staticmethod
    def update_progress(current: int, total: int, feedback):
        """Set feedback progress as a percentage; safe for total == 0."""
        feedback.setProgress(int(current * 100 / max(total, 1)))

    @staticmethod
    def combine_source_names(layers) -> str:
        """Join the source layer names into a single comma-separated label."""
        names = [feature_source_name(layer) for layer in layers]
        if len(names) == 1:
            return names[0]
        return ', '.join(names)

    @staticmethod
    def build_layer_subfolder_name(*parts) -> str:
        """Build a filesystem-safe subfolder name from the given parts; defaults to 'export' when all parts are empty."""
        cleaned = [sanitize_file_name(str(part)) for part in parts if str(part).strip()]
        return '__'.join(cleaned) or 'export'

    def add_index_output_parameter(self, label: str = 'Export-Index'):
        """Add the export-index feature sink parameter."""
        self.addParameter(
            QgsProcessingParameterFeatureSink(
                self.INDEX_OUTPUT,
                self.tr(label),
                self.vector_any_output_type(),
            )
        )

    @classmethod
    def create_index_fields(cls):
        """Create the field schema for export index entries (source, file, and object key columns)."""
        fields = QgsFields()
        cls._append_index_field(fields, 'source_layer', QVariant.String)
        cls._append_index_field(fields, 'source_fid', getattr(QVariant, 'LongLong', QVariant.Int))
        cls._append_index_field(fields, 'file_name', QVariant.String)
        cls._append_index_field(fields, 'file_path', QVariant.String)
        cls._append_index_field(fields, 'object_key', QVariant.String)
        cls._append_index_field(fields, 'export_kind', QVariant.String)
        return fields

    @staticmethod
    def _append_index_field(fields, name: str, variant_type):
        """Append a typed field, raising QgsProcessingException when it cannot be created."""
        try:
            field = QgsField(name, variant_type)
        except Exception:
            field = QgsField(name)
            if hasattr(field, 'setType'):
                field.setType(variant_type)

        try:
            fields.append(field)
        except Exception as exc:
            raise QgsProcessingException(f"Index-Feld '{name}' konnte nicht angelegt werden: {exc}") from exc

    def create_index_sink(self, parameters, context, crs, feedback=None, label: str = 'Export-Index'):
        """Create the geometry-less export index sink; returns (fields, sink, dest_id)."""
        fields = self.create_index_fields()
        sink, dest_id = self.create_feature_sink(
            parameters,
            context,
            self.INDEX_OUTPUT,
            fields,
            getattr(QgsWkbTypes, 'NoGeometry', None),
            crs,
            default_layer_name=label,
            error_message='Index-Ausgabe-Sink konnte nicht erstellt werden.',
            feedback=feedback,
        )
        return fields, sink, dest_id

    @staticmethod
    def write_index_entry(
        sink,
        fields,
        source_layer,
        source_feature_id: int,
        file_path: str,
        object_key: str | None = None,
        export_kind: str | None = None,
    ):
        """Write one index row linking a source feature to an exported file."""
        feature = QgsFeature(fields)
        feature.setAttribute('source_layer', str(source_layer))
        feature.setAttribute('source_fid', int(source_feature_id))
        feature.setAttribute('file_name', os.path.basename(file_path))
        feature.setAttribute('file_path', str(file_path))
        feature.setAttribute('object_key', str(object_key or ''))
        feature.setAttribute('export_kind', str(export_kind or ''))
        sink.addFeature(feature)

    @staticmethod
    def vector_any_output_type():
        """Return the any-geometry vector type, with a polygon fallback for older QGIS builds."""
        return getattr(
            QgsProcessing,
            'TypeVectorAnyGeometry',
            getattr(QgsProcessing, 'TypeVectorPolygon', 0),
        )


class BaseManifestExportAlgorithm(BaseObjectExportAlgorithm):
    """Base for exports that serialize all objects into a single manifest file."""

    OUTPUT_FILTER = ''
    OUTPUT_LABEL = ''

    def initAlgorithm(self, config=None):
        """Add the object layer input and the destination file parameter."""
        self.addParameter(
            QgsProcessingParameterVectorLayer(
                self.INPUT,
                self.tr('Objekt-Layer'),
                [QgsProcessing.TypeVectorPolygon],
            )
        )
        self.addParameter(
            QgsProcessingParameterFileDestination(
                self.OUTPUT,
                self.tr(self.OUTPUT_LABEL),
                self.tr(self.OUTPUT_FILTER),
            )
        )

    def processAlgorithm(self, parameters, context, feedback):
        """Build the export manifest from the object layer and persist it via write_manifest().

        Raises QgsProcessingException for empty inputs or features that cannot
        be converted into export objects.
        """
        object_layer = require_vector_layer(self, parameters, context, self.INPUT, 'Objekt-Layer')
        features = require_non_empty_features(self, object_layer, 'Objekte zum Exportieren')

        try:
            manifest = build_manifest(features, feature_source_name(object_layer))
        except ValueError as exc:
            raise QgsProcessingException(str(exc)) from exc

        output_path = self.parameterAsFileOutput(parameters, self.OUTPUT, context)
        feedback.pushInfo(f'Exportiere {len(manifest.objects)} Objekte nach {self.export_format_name()}...')
        self.write_manifest(manifest, output_path)
        return {self.OUTPUT: output_path}

    @abstractmethod
    def export_format_name(self) -> str:
        """Human-readable export format name."""

    @abstractmethod
    def write_manifest(self, manifest, output_path: str):
        """Persist the manifest."""


class BasePointCloudObjectExportAlgorithm(BaseObjectExportAlgorithm):
    """Base for exports that read point cloud data per object, with chunked loading support."""

    POINT_CLOUD = 'POINT_CLOUD'
    DEFAULT_POINTCLOUD_CHUNK_ITEMS = 32

    def pointcloud_chunk_item_count(self) -> int:
        """Maximum number of export items per spatial point cloud chunk."""
        return self.DEFAULT_POINTCLOUD_CHUNK_ITEMS

    def pointcloud_worker_count(self) -> int:
        """Number of threads for chunked point cloud loading (capped at 8)."""
        return min(max(os.cpu_count() or 1, 1), 8)

    def pointcloud_process_worker_count(self) -> int:
        """Number of worker processes for CPU-heavy export steps (capped at 4)."""
        return min(max(os.cpu_count() or 1, 1), 4)

    def build_pointcloud_chunks(self, items):
        """Group export items into spatial chunks for incremental point cloud loading."""
        return build_spatial_chunks(items, max_chunk_items=self.pointcloud_chunk_item_count())

    def probe_copc_subset_for_layer(self, layer, bounds=None):
        """Check whether the layer source supports COPC subset reads; wraps source errors in QgsProcessingException."""
        try:
            return PointCloudSource.probe_copc_subset(layer.source(), bounds=bounds)
        except PointCloudSourceError as exc:
            raise QgsProcessingException(str(exc)) from exc

    def load_pointcloud_bundle_for_source(self, file_path: str, feedback, include_rgb: bool, bounds=None, emit_feedback: bool = True):
        """Load point cloud data (optionally with RGB) for a file path, restricted to bounds if given.

        Returns (data, load_info) and reports the load mode to feedback unless
        emit_feedback is False. Raises QgsProcessingException on source errors.
        """
        if emit_feedback and feedback is not None:
            if bounds is None:
                feedback.pushInfo(f'Lade Punktwolke: {file_path}')
            else:
                feedback.pushInfo(f'Lade Punktwolken-Ausschnitt: {file_path}')
        try:
            if include_rgb:
                data, load_info = PointCloudSource.load_xyz_rgb(file_path, bounds=bounds)
            else:
                data, load_info = PointCloudSource.load_xyz(file_path, bounds=bounds)
        except PointCloudSourceError as exc:
            raise QgsProcessingException(str(exc)) from exc

        if emit_feedback and feedback is not None:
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
                    feedback.pushWarning(f'COPC-Teilbereich nicht verfuegbar, verwende Voll-Laden. Grund: {load_info.message}')
                else:
                    feedback.pushWarning('COPC-Teilbereich nicht verfuegbar, verwende Voll-Laden.')
            else:
                feedback.pushInfo('Punktwolke wurde vollstaendig geladen.')

        return data, load_info

    def load_pointcloud_bundle_for_layer(self, layer, feedback, include_rgb: bool, bounds=None, emit_feedback: bool = True):
        """Load point cloud data for a layer's source file; see load_pointcloud_bundle_for_source."""
        return self.load_pointcloud_bundle_for_source(
            layer.source(),
            feedback,
            include_rgb,
            bounds=bounds,
            emit_feedback=emit_feedback,
        )

    def load_pointcloud_data_for_layer(self, layer, feedback, include_rgb: bool, bounds=None):
        """Load point cloud data for a layer, discarding the load info."""
        data, _load_info = self.load_pointcloud_bundle_for_layer(layer, feedback, include_rgb, bounds=bounds)
        return data

    def execute_pointcloud_chunks(self, layer, items, feedback, include_rgb: bool, worker):
        """Process export items chunk by chunk via PointCloudChunkExecutor.

        Each spatial chunk's point data is loaded (first chunk with feedback,
        the rest silently) and passed to ``worker``.
        """
        source_path = layer.source()
        executor = PointCloudChunkExecutor(
            feedback=feedback,
            include_rgb=include_rgb,
            load_initial_chunk=lambda bounds: self.load_pointcloud_bundle_for_source(
                source_path,
                feedback,
                include_rgb,
                bounds=bounds,
                emit_feedback=True,
            ),
            load_chunk_silently=lambda bounds: self.load_pointcloud_bundle_for_source(
                source_path,
                None,
                include_rgb,
                bounds=bounds,
                emit_feedback=False,
            ),
            max_chunk_items=self.pointcloud_chunk_item_count(),
            max_workers=self.pointcloud_worker_count(),
        )
        return executor.execute(items, worker)

    def add_object_and_pointcloud_parameters(self, object_label: str = 'Objekt-Layer', pointcloud_label: str = 'Quell-Punktwolke'):
        """Add the standard object layer and source point cloud parameters."""
        self.addParameter(
            QgsProcessingParameterVectorLayer(
                self.INPUT,
                self.tr(object_label),
                [QgsProcessing.TypeVectorPolygon],
            )
        )
        self.addParameter(
            QgsProcessingParameterPointCloudLayer(
                self.POINT_CLOUD,
                self.tr(pointcloud_label),
            )
        )

    def resolve_input_layers(self, parameters, context, object_parameter_name: str, object_label: str):
        """Resolve and validate the object and point cloud input layers; raises QgsProcessingException when missing."""
        object_layer = require_vector_layer(self, parameters, context, object_parameter_name, object_label)
        pointcloud_layer = require_pointcloud_layer(self, parameters, context, self.POINT_CLOUD, 'Quell-Punktwolke')
        return object_layer, pointcloud_layer
