# -*- coding: utf-8 -*-
from dataclasses import dataclass
import copy
import os

import numpy as np
from qgis.core import (
    QgsPointCloudLayer,
    QgsProcessing,
    QgsProcessingContext,
    QgsProcessingException,
    QgsProcessingOutputPointCloudLayer,
    QgsProcessingParameterEnum,
    QgsProcessingParameterFileDestination,
    QgsProcessingParameterFolderDestination,
    QgsProcessingParameterMultipleLayers,
)

from ....export.naming import EXPORT_KIND_POINT_SUBSET, build_object_export_file_path
from ...framework import groups
from ...framework.base_algorithm import BaseProcessingAlgorithm
from ...framework.feature_source import (
    collect_non_empty_features,
    require_pointcloud_layers,
    require_vector_layers,
)
from ...framework.object_volume import build_object_volume, build_volume_work_item
from ...framework.pointcloud_chunking import build_spatial_chunks


@dataclass(frozen=True)
class VolumeSelector:
    export_id: int
    feature_id: int
    export_object: object
    object_key: str
    mins: np.ndarray
    maxs: np.ndarray
    volume: object


@dataclass(frozen=True)
class VolumeSelectorChunk:
    mins: np.ndarray
    maxs: np.ndarray
    items: tuple[VolumeSelector, ...]


class ClipPointcloudByObjectsAlgorithm(BaseProcessingAlgorithm):
    ALGORITHM_ID = 'clippointcloudbyobjects'
    DISPLAY_NAME = 'Punktwolke auf 3D-Objekte zuschneiden'
    GROUP_ID, GROUP_NAME = groups.EXPORT_DATA
    SHORT_HELP = (
        'Schreibt aus einer oder mehreren Eingabe-Punktwolken nur die Punkte in eine neue LAS/LAZ-Datei, '
        'die innerhalb der 3D-Volumen der ausgewählten Objektlayer liegen. Alle Objektlayer werden als '
        'gemeinsame Vereinigungsmenge ausgewertet und das Ergebnis als neuer Punktwolken-Layer geladen. '
        'Optional wird für jedes Objekt eine eigene LAZ-Datei geschrieben.'
    )

    POINT_CLOUD = 'POINT_CLOUD'
    OBJECTS = 'OBJECTS'
    OUTPUT_MODE = 'OUTPUT_MODE'
    OUTPUT_FILE = 'OUTPUT_FILE'
    OUTPUT_DIRECTORY = 'OUTPUT_DIRECTORY'
    OUTPUT = 'OUTPUT'
    OUTPUT_MODE_SINGLE = 0
    OUTPUT_MODE_PER_OBJECT = 1
    OUTPUT_MODE_OPTIONS = ['Eine gemeinsame LAS/LAZ', 'Eine LAS/LAZ pro Objekt']

    _CHUNK_SIZE = 1_000_000
    _MAX_CHUNK_ITEMS = 32

    def initAlgorithm(self, config=None):
        self.addParameter(
            QgsProcessingParameterMultipleLayers(
                self.POINT_CLOUD,
                self.tr('Eingabe-Punktwolken'),
                self.pointcloud_input_type(),
            )
        )
        self.addParameter(
            QgsProcessingParameterMultipleLayers(
                self.OBJECTS,
                self.tr('3D-Objektlayer'),
                QgsProcessing.TypeVectorPolygon,
            )
        )
        self.addParameter(
            QgsProcessingParameterEnum(
                self.OUTPUT_MODE,
                self.tr('Ausgabeart'),
                options=self.OUTPUT_MODE_OPTIONS,
                defaultValue=self.OUTPUT_MODE_SINGLE,
            )
        )
        self.addParameter(
            QgsProcessingParameterFileDestination(
                self.OUTPUT_FILE,
                self.tr('Ausgabe-Punktwolke (LAS/LAZ)'),
                self.tr('Punktwolken (*.laz *.las)'),
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterFolderDestination(
                self.OUTPUT_DIRECTORY,
                self.tr('Ausgabeordner für einzelne Objekt-LAZ'),
                optional=True,
            )
        )
        self.addOutput(
            QgsProcessingOutputPointCloudLayer(
                self.OUTPUT,
                self.tr('Gefilterte Punktwolke'),
            )
        )

    def processAlgorithm(self, parameters, context, feedback):
        pointcloud_layers = require_pointcloud_layers(self, parameters, context, self.POINT_CLOUD, 'Eingabe-Punktwolke')
        object_layers = require_vector_layers(self, parameters, context, self.OBJECTS, '3D-Objektlayer')

        features = collect_non_empty_features(self, object_layers, '3D-Objekte')
        selector_chunks, invalid_feature_count = self._build_selector_chunks(features)
        if not selector_chunks:
            raise QgsProcessingException(
                self.tr('Keines der ausgewählten Objekt-Features enthält ein auswertbares 3D-Volumen.')
            )

        if invalid_feature_count:
            feedback.pushWarning(
                f'{invalid_feature_count} Objekt-Feature(s) ohne auswertbares 3D-Volumen wurden übersprungen.'
            )

        output_mode = self._parameter_as_enum(parameters, context, self.OUTPUT_MODE, self.OUTPUT_MODE_SINGLE)
        if int(output_mode) == self.OUTPUT_MODE_PER_OBJECT:
            output_folder = self._normalize_output_folder(self.parameterAsString(parameters, self.OUTPUT_DIRECTORY, context))
            return self._process_per_object_export(
                pointcloud_layers,
                selector_chunks,
                output_folder,
                context,
                feedback,
            )

        output_path = self._normalize_output_path(self.parameterAsFileOutput(parameters, self.OUTPUT_FILE, context))
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

        try:
            import laspy
        except ImportError as exc:
            raise QgsProcessingException(
                'laspy ist nicht installiert. Bitte installieren: pip install laspy[lazrs]'
            ) from exc

        writer = None
        expected_signature = None
        total_selected = 0
        total_processed = 0
        total_source_points = 0
        total_layers = max(len(pointcloud_layers), 1)

        try:
            for layer_index, pointcloud_layer in enumerate(pointcloud_layers, start=1):
                if feedback.isCanceled():
                    break

                source_path = pointcloud_layer.source() if hasattr(pointcloud_layer, 'source') else ''
                if not source_path:
                    raise QgsProcessingException(self.tr('Eine der Eingabe-Punktwolken hat keinen Dateipfad.'))

                feedback.pushInfo(f'Verarbeite Punktwolke {layer_index}/{len(pointcloud_layers)}: {source_path}')

                with laspy.open(source_path) as reader:
                    header_signature = self._header_signature(reader.header)
                    if expected_signature is None:
                        expected_signature = header_signature
                        if self._header_contains_copc_metadata(reader.header):
                            feedback.pushWarning(
                                'Die Eingabe ist COPC. Die Ausgabe wird als normales LAZ/LAS ohne COPC-Index geschrieben, '
                                'weil laspy aktuell kein COPC-Schreiben unterstützt.'
                            )
                        writer = laspy.open(
                            output_path,
                            mode='w',
                            header=self._build_output_header(reader.header),
                            do_compress=output_path.lower().endswith('.laz'),
                        )
                    elif header_signature != expected_signature:
                        raise QgsProcessingException(
                            self.tr(
                                'Mehrere Punktwolken können aktuell nur gemeinsam exportiert werden, '
                                'wenn Point-Format, LAS-Version, Scales und Offsets identisch sind.'
                            )
                        )

                    layer_source_points = int(getattr(reader.header, 'point_count', 0) or 0)
                    total_source_points += layer_source_points
                    layer_selected, layer_processed = self._copy_selected_points(
                        reader,
                        writer,
                        selector_chunks,
                        feedback,
                        layer_index=layer_index,
                        total_layers=total_layers,
                        layer_source_points=layer_source_points,
                    )
                    total_selected += layer_selected
                    total_processed += layer_processed

        finally:
            if writer is not None:
                writer.close()

        if total_selected <= 0:
            self._cleanup_output_file(output_path)
            raise QgsProcessingException(self.tr('Keine Punkte innerhalb der ausgewählten 3D-Objekte gefunden.'))

        layer_name = os.path.basename(output_path)
        layer = QgsPointCloudLayer(output_path, layer_name, 'pdal')
        if not layer.isValid():
            raise QgsProcessingException(
                self.tr(f'Gefilterte Punktwolke konnte nicht als Layer geladen werden: {output_path}')
            )

        context.temporaryLayerStore().addMapLayer(layer)
        context.addLayerToLoadOnCompletion(
            layer.id(),
            QgsProcessingContext.LayerDetails(
                layer_name,
                context.project(),
                self.OUTPUT,
            ),
        )

        feedback.pushInfo(
            f'Gefilterte Punktwolke geschrieben: {total_selected} von {max(total_processed, total_source_points)} Punkt(en).'
        )
        return {
            self.OUTPUT_FILE: output_path,
            self.OUTPUT: layer.id(),
        }

    def _build_selector_chunks(self, features):
        work_items = []
        selectors_by_work_item_id = {}
        invalid_feature_count = 0
        export_id = 1

        for feature in features:
            geometry = feature.geometry()
            if geometry is None or geometry.isEmpty():
                invalid_feature_count += 1
                continue

            volume = build_object_volume(feature, geometry)
            if volume is None:
                invalid_feature_count += 1
                continue

            work_item = build_volume_work_item(feature.id(), volume)
            work_items.append(work_item)
            selectors_by_work_item_id[id(work_item)] = VolumeSelector(
                export_id=export_id,
                feature_id=work_item.feature_id,
                export_object=_PointSubsetExportObject(work_item.feature_id, export_id),
                object_key=f'obj_{export_id:04d}',
                mins=np.asarray(work_item.volume.bounds[0], dtype=np.float64),
                maxs=np.asarray(work_item.volume.bounds[1], dtype=np.float64),
                volume=work_item.volume,
            )
            export_id += 1

        raw_chunks = build_spatial_chunks(work_items, max_chunk_items=self._MAX_CHUNK_ITEMS)
        selector_chunks = []
        for raw_chunk in raw_chunks:
            if raw_chunk.bounds is None:
                continue
            mins, maxs = raw_chunk.bounds
            selector_chunks.append(
                VolumeSelectorChunk(
                    mins=np.asarray(mins, dtype=np.float64),
                    maxs=np.asarray(maxs, dtype=np.float64),
                    items=tuple(
                        selectors_by_work_item_id[id(item)]
                        for item in raw_chunk.items
                    ),
                )
            )
        return selector_chunks, invalid_feature_count

    def _process_per_object_export(self, pointcloud_layers, selector_chunks, output_folder, context, feedback):
        os.makedirs(output_folder, exist_ok=True)

        try:
            import laspy
        except ImportError as exc:
            raise QgsProcessingException(
                'laspy ist nicht installiert. Bitte installieren: pip install laspy[lazrs]'
            ) from exc

        writers = {}
        expected_signature = None
        warned_copc = False
        total_selected = 0
        total_processed = 0
        total_source_points = 0
        total_layers = max(len(pointcloud_layers), 1)
        source_name = self._combined_pointcloud_source_name(pointcloud_layers)

        try:
            for layer_index, pointcloud_layer in enumerate(pointcloud_layers, start=1):
                if feedback.isCanceled():
                    break

                source_path = pointcloud_layer.source() if hasattr(pointcloud_layer, 'source') else ''
                if not source_path:
                    raise QgsProcessingException(self.tr('Eine der Eingabe-Punktwolken hat keinen Dateipfad.'))

                feedback.pushInfo(f'Verarbeite Punktwolke {layer_index}/{len(pointcloud_layers)}: {source_path}')

                with laspy.open(source_path) as reader:
                    header_signature = self._header_signature(reader.header)
                    if expected_signature is None:
                        expected_signature = header_signature
                    elif header_signature != expected_signature:
                        raise QgsProcessingException(
                            self.tr(
                                'Mehrere Punktwolken können aktuell nur gemeinsam exportiert werden, '
                                'wenn Point-Format, LAS-Version, Scales und Offsets identisch sind.'
                            )
                        )

                    if not warned_copc and self._header_contains_copc_metadata(reader.header):
                        feedback.pushWarning(
                            'Die Eingabe ist COPC. Die Ausgabe wird als normales LAZ/LAS ohne COPC-Index geschrieben, '
                            'weil laspy aktuell kein COPC-Schreiben unterstützt.'
                        )
                        warned_copc = True

                    layer_source_points = int(getattr(reader.header, 'point_count', 0) or 0)
                    total_source_points += layer_source_points
                    layer_selected, layer_processed = self._copy_points_per_object(
                        reader,
                        writers,
                        selector_chunks,
                        output_folder,
                        source_name,
                        laspy,
                        feedback,
                        layer_index=layer_index,
                        total_layers=total_layers,
                        layer_source_points=layer_source_points,
                    )
                    total_selected += layer_selected
                    total_processed += layer_processed
        finally:
            for writer_state in writers.values():
                writer_state['writer'].close()

        if total_selected <= 0:
            raise QgsProcessingException(self.tr('Keine Punkte innerhalb der ausgewählten 3D-Objekte gefunden.'))

        feedback.pushInfo(
            f'{len(writers)} Objekt-LAZ-Datei(en) geschrieben: '
            f'{total_selected} von {max(total_processed, total_source_points)} Punkt-Treffer(n).'
        )
        return {
            self.OUTPUT_FILE: '',
            self.OUTPUT_DIRECTORY: output_folder,
            self.OUTPUT: '',
        }

    def _copy_selected_points(
        self,
        reader,
        writer,
        selector_chunks,
        feedback,
        *,
        layer_index: int,
        total_layers: int,
        layer_source_points: int,
    ):
        processed_points = 0
        selected_points = 0

        for points in reader.chunk_iterator(self._CHUNK_SIZE):
            if feedback.isCanceled():
                break

            xs = np.asarray(points.x, dtype=np.float64)
            ys = np.asarray(points.y, dtype=np.float64)
            zs = np.asarray(points.z, dtype=np.float64)
            if xs.size == 0:
                continue

            xyz = np.column_stack((xs, ys, zs))
            selection_mask = self._select_points(xyz, selector_chunks)
            selected_count = int(np.count_nonzero(selection_mask))
            if selected_count:
                writer.write_points(points[selection_mask])
                selected_points += selected_count

            processed_points += int(len(xyz))
            if layer_source_points > 0:
                layer_progress = min(processed_points / float(layer_source_points), 1.0)
                overall_progress = ((layer_index - 1) + layer_progress) / float(total_layers)
                feedback.setProgress(int(overall_progress * 100))

        return selected_points, processed_points

    def _copy_points_per_object(
        self,
        reader,
        writers,
        selector_chunks,
        output_folder: str,
        source_name: str,
        laspy,
        feedback,
        *,
        layer_index: int,
        total_layers: int,
        layer_source_points: int,
    ):
        processed_points = 0
        selected_points = 0

        for points in reader.chunk_iterator(self._CHUNK_SIZE):
            if feedback.isCanceled():
                break

            xs = np.asarray(points.x, dtype=np.float64)
            ys = np.asarray(points.y, dtype=np.float64)
            zs = np.asarray(points.z, dtype=np.float64)
            if xs.size == 0:
                continue

            xyz = np.column_stack((xs, ys, zs))
            object_selections = self._select_points_by_object(xyz, selector_chunks)
            for item, selection_mask in object_selections:
                selected_count = int(np.count_nonzero(selection_mask))
                if selected_count <= 0:
                    continue

                writer_state = writers.get(item.export_id)
                if writer_state is None:
                    output_path = build_object_export_file_path(
                        output_folder,
                        item.export_object,
                        EXPORT_KIND_POINT_SUBSET,
                        'laz',
                        source_name=source_name,
                    )
                    writer_state = {
                        'path': output_path,
                        'writer': laspy.open(
                            output_path,
                            mode='w',
                            header=self._build_output_header(reader.header),
                            do_compress=True,
                        ),
                    }
                    writers[item.export_id] = writer_state

                writer_state['writer'].write_points(points[selection_mask])
                selected_points += selected_count

            processed_points += int(len(xyz))
            if layer_source_points > 0:
                layer_progress = min(processed_points / float(layer_source_points), 1.0)
                overall_progress = ((layer_index - 1) + layer_progress) / float(total_layers)
                feedback.setProgress(int(overall_progress * 100))

        return selected_points, processed_points

    def _select_points(self, xyz: np.ndarray, selector_chunks) -> np.ndarray:
        selected = np.zeros(len(xyz), dtype=bool)
        if xyz.size == 0:
            return selected

        for selector_chunk in selector_chunks:
            chunk_mask = self._box_mask(xyz, selector_chunk.mins, selector_chunk.maxs)
            if not np.any(chunk_mask):
                continue

            candidate_indices = np.flatnonzero(chunk_mask & ~selected)
            if candidate_indices.size == 0:
                continue

            candidate_xyz = xyz[candidate_indices]
            candidate_selected = np.zeros(len(candidate_xyz), dtype=bool)
            for item in selector_chunk.items:
                box_mask = self._box_mask(candidate_xyz, item.mins, item.maxs)
                if not np.any(box_mask):
                    continue

                local_indices = np.flatnonzero(box_mask)
                inside_mask = item.volume.mask_points(candidate_xyz[local_indices])
                if np.any(inside_mask):
                    candidate_selected[local_indices[inside_mask]] = True

            if np.any(candidate_selected):
                selected[candidate_indices[candidate_selected]] = True

        return selected

    def _select_points_by_object(self, xyz: np.ndarray, selector_chunks):
        if xyz.size == 0:
            return []

        selections = []
        for selector_chunk in selector_chunks:
            chunk_mask = self._box_mask(xyz, selector_chunk.mins, selector_chunk.maxs)
            if not np.any(chunk_mask):
                continue

            candidate_indices = np.flatnonzero(chunk_mask)
            candidate_xyz = xyz[candidate_indices]
            for item in selector_chunk.items:
                box_mask = self._box_mask(candidate_xyz, item.mins, item.maxs)
                if not np.any(box_mask):
                    continue

                local_indices = np.flatnonzero(box_mask)
                inside_mask = item.volume.mask_points(candidate_xyz[local_indices])
                if not np.any(inside_mask):
                    continue

                selection_mask = np.zeros(len(xyz), dtype=bool)
                selection_mask[candidate_indices[local_indices[inside_mask]]] = True
                selections.append((item, selection_mask))

        return selections

    @staticmethod
    def _box_mask(xyz: np.ndarray, mins: np.ndarray, maxs: np.ndarray) -> np.ndarray:
        return (
            (xyz[:, 0] >= mins[0]) & (xyz[:, 0] <= maxs[0])
            & (xyz[:, 1] >= mins[1]) & (xyz[:, 1] <= maxs[1])
            & (xyz[:, 2] >= mins[2]) & (xyz[:, 2] <= maxs[2])
        )

    @staticmethod
    def _build_output_header(header):
        output_header = copy.deepcopy(header)
        removed_copc_metadata = False

        for attr_name in ('vlrs', 'evlrs'):
            current_records = getattr(output_header, attr_name, None)
            if current_records is None:
                continue

            filtered_records = [
                record for record in current_records
                if not ClipPointcloudByObjectsAlgorithm._is_copc_record(record)
            ]
            removed_copc_metadata = removed_copc_metadata or (len(filtered_records) != len(current_records))

            try:
                setattr(output_header, attr_name, type(current_records)(filtered_records))
            except Exception:
                setattr(output_header, attr_name, filtered_records)

        try:
            output_header.point_count = 0
        except Exception:
            pass
        try:
            output_header.number_of_points_by_return = np.zeros_like(output_header.number_of_points_by_return)
        except Exception:
            pass
        for attr_name, fallback in (
            ('start_of_first_evlr', 0),
            ('number_of_evlrs', 0),
        ):
            try:
                setattr(output_header, attr_name, fallback)
            except Exception:
                pass
        if removed_copc_metadata:
            try:
                output_header.generating_software = 'Pointcloud Analyzer'
            except Exception:
                pass
        return output_header

    @staticmethod
    def _is_copc_record(record) -> bool:
        user_id = str(getattr(record, 'user_id', '') or '').strip().lower()
        class_name = type(record).__name__.lower()
        return user_id == 'copc' or 'copc' in class_name

    @classmethod
    def _header_contains_copc_metadata(cls, header) -> bool:
        for attr_name in ('vlrs', 'evlrs'):
            records = getattr(header, attr_name, None) or ()
            if any(cls._is_copc_record(record) for record in records):
                return True
        return False

    @staticmethod
    def _header_signature(header):
        point_format = getattr(getattr(header, 'point_format', None), 'id', None)
        version = str(getattr(header, 'version', ''))
        scales = tuple(float(value) for value in np.asarray(getattr(header, 'scales', ()), dtype=np.float64).tolist())
        offsets = tuple(float(value) for value in np.asarray(getattr(header, 'offsets', ()), dtype=np.float64).tolist())
        dimensions = tuple(str(name) for name in getattr(getattr(header, 'point_format', None), 'dimension_names', ()))
        return version, point_format, scales, offsets, dimensions

    @staticmethod
    def _normalize_output_path(output_path: str) -> str:
        base, extension = os.path.splitext(output_path or '')
        normalized_extension = extension.lower()
        if not base and not normalized_extension:
            raise QgsProcessingException('Kein Ausgabe-Pfad für die gefilterte Punktwolke angegeben.')
        if not normalized_extension:
            return f'{output_path}.laz'
        if normalized_extension not in ('.las', '.laz'):
            raise QgsProcessingException('Die Ausgabe-Punktwolke muss als .las oder .laz gespeichert werden.')
        return output_path

    @staticmethod
    def _normalize_output_folder(output_folder: str) -> str:
        if not (output_folder or '').strip():
            raise QgsProcessingException('Kein Ausgabeordner für die Objekt-LAZ-Dateien angegeben.')
        return output_folder

    def _parameter_as_enum(self, parameters, context, name: str, default_value: int) -> int:
        if name not in parameters:
            return int(default_value)
        return int(self.parameterAsEnum(parameters, name, context))

    @staticmethod
    def _combined_pointcloud_source_name(pointcloud_layers) -> str:
        if len(pointcloud_layers) == 1:
            layer = pointcloud_layers[0]
            source = layer.source() if hasattr(layer, 'source') else ''
            name = layer.name() if hasattr(layer, 'name') else ''
            return os.path.basename(source) or name or 'pointcloud'
        return 'pointclouds'

    @staticmethod
    def _cleanup_output_file(output_path: str) -> None:
        try:
            if output_path and os.path.exists(output_path):
                os.remove(output_path)
        except OSError:
            pass


class _PointSubsetExportObject:
    def __init__(self, object_id: int, export_id: int):
        self.object_id = int(object_id)
        self.export_id = int(export_id)
        self.object_key = f'obj_{int(export_id):04d}'
