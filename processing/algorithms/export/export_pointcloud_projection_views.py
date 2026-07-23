# -*- coding: utf-8 -*-
from dataclasses import dataclass
import csv
import os

import numpy as np
from qgis.core import (
    QgsProcessing,
    QgsProcessingException,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterFolderDestination,
    QgsProcessingParameterMultipleLayers,
    QgsProcessingParameterNumber,
    QgsProcessingParameterString,
    QgsProcessingParameterVectorLayer,
)

from ....export.image import save_png_image
from ....export.naming import (
    EXPORT_KIND_POINTCLOUD_LOCAL_COORDINATES,
    EXPORT_KIND_POINTCLOUD_PROJECTION_VIEWS,
    build_object_export_file_path,
    build_object_key,
)
from ....export.projection_views import ProjectionRenderBounds, ProjectionViewRenderer
from ...framework import groups
from ...framework.base_algorithm import BaseProcessingAlgorithm
from ...framework.feature_source import require_non_empty_features, require_pointcloud_layers, require_vector_layer
from ...framework.object_volume import BoundsBox, BoundsPoint
from ...framework.pointcloud_chunking import build_spatial_chunks
from ...framework.pointcloud_source import PointCloudSource, PointCloudSourceError


@dataclass(frozen=True)
class ProjectionExportItem:
    feature_id: int
    export_object: object
    coordinate_bounds: ProjectionRenderBounds
    render_bounds: ProjectionRenderBounds


class ExportPointcloudProjectionViewsAlgorithm(BaseProcessingAlgorithm):
    ALGORITHM_ID = 'exportpointcloudprojectionviews'
    DISPLAY_NAME = 'Punktwolken-Ansichten aus 3D-Objekten exportieren'
    GROUP_ID, GROUP_NAME = groups.EXPORT_IMAGES
    SHORT_HELP = (
        'Erzeugt für jedes 3D-Objekt eine PNG-Grafik mit drei Punktwolken-Projektionen: '
        'Blick entlang X (Y-Z), Blick entlang Y (X-Z) und Blick entlang Z (X-Y). '
        'Eine optionale Pufferdistanz erweitert das betrachtete 3D-Volumen.'
    )

    INPUT = 'INPUT'
    POINT_CLOUD = 'POINT_CLOUD'
    BUFFER = 'BUFFER'
    RANDOM_SHIFT = 'RANDOM_SHIFT'
    RANDOM_SHIFT_DISTANCE = 'RANDOM_SHIFT_DISTANCE'
    OUTPUT = 'OUTPUT'
    PREFIX = 'PREFIX'
    OUTPUT_COUNT = 'OUTPUT_COUNT'

    DEFAULT_BUFFER = 0.0
    DEFAULT_RANDOM_SHIFT_DISTANCE = 0.10
    DEFAULT_VIEW_SIZE = 420
    DEFAULT_PANEL_GAP = 18
    DEFAULT_CHUNK_ITEMS = 128
    _EPSILON = 1e-9
    _MIN_RENDER_EXTENT = 0.01

    def initAlgorithm(self, config=None):
        self.addParameter(
            QgsProcessingParameterVectorLayer(
                self.INPUT,
                self.tr('3D-Objektlayer'),
                [QgsProcessing.TypeVectorAnyGeometry],
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.BUFFER,
                self.tr('Pufferdistanz in Meter'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=self.DEFAULT_BUFFER,
                minValue=0.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterMultipleLayers(
                self.POINT_CLOUD,
                self.tr('Punktwolkenlayer'),
                self.pointcloud_input_type(),
            )
        )
        self.addParameter(
            QgsProcessingParameterBoolean(
                self.RANDOM_SHIFT,
                self.tr('Punktwolken-Auswahlbox zufällig in X/Y/Z verschieben'),
                defaultValue=False,
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.RANDOM_SHIFT_DISTANCE,
                self.tr('Maximale zufällige Verschiebung in Meter'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=self.DEFAULT_RANDOM_SHIFT_DISTANCE,
                minValue=0.0,
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterFolderDestination(
                self.OUTPUT,
                self.tr('Ausgabeordner'),
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.PREFIX,
                self.tr('Dateipräfix (optional)'),
                defaultValue='',
                optional=True,
            )
        )

    def processAlgorithm(self, parameters, context, feedback):
        object_layer = require_vector_layer(self, parameters, context, self.INPUT, '3D-Objektlayer')
        pointcloud_layers = require_pointcloud_layers(self, parameters, context, self.POINT_CLOUD, 'Punktwolkenlayer')
        features = require_non_empty_features(self, object_layer, '3D-Objekte')

        buffer_distance = float(self.parameterAsDouble(parameters, self.BUFFER, context))
        if buffer_distance < 0.0:
            raise QgsProcessingException(self.tr('Die Pufferdistanz darf nicht negativ sein.'))

        output_folder = self.parameterAsString(parameters, self.OUTPUT, context)
        if not (output_folder or '').strip():
            raise QgsProcessingException(self.tr('Kein Ausgabeordner angegeben.'))
        os.makedirs(output_folder, exist_ok=True)

        prefix = (self.parameterAsString(parameters, self.PREFIX, context) or '').strip()
        items, skipped = self._build_projection_items(features, buffer_distance)
        if not items:
            raise QgsProcessingException(self.tr('Keines der Objekt-Features enthält auswertbare 3D-Bounds.'))
        if skipped:
            feedback.pushWarning(f'{skipped} Objekt-Feature(s) ohne auswertbare 3D-Bounds wurden übersprungen.')

        random_shift_enabled = bool(self.parameterAsBool(parameters, self.RANDOM_SHIFT, context))
        random_shift_distance = self.DEFAULT_RANDOM_SHIFT_DISTANCE
        if self.RANDOM_SHIFT_DISTANCE in parameters and parameters.get(self.RANDOM_SHIFT_DISTANCE) is not None:
            random_shift_distance = float(self.parameterAsDouble(parameters, self.RANDOM_SHIFT_DISTANCE, context))
        if random_shift_distance < 0.0:
            raise QgsProcessingException(self.tr('Die maximale zufällige Verschiebung darf nicht negativ sein.'))
        pointcloud_sources = self._resolve_pointcloud_sources(pointcloud_layers)
        chunks = build_spatial_chunks(items, max_chunk_items=self.DEFAULT_CHUNK_ITEMS)
        total_steps = max(len(pointcloud_sources) * max(len(chunks), 1), 1)
        current_step = 0
        written = 0

        for batch_index, chunk in enumerate(chunks, start=1):
            if feedback.isCanceled():
                break
            renderers = self._create_renderers(chunk.items)
            point_shifts = self._create_point_shifts(chunk.items, random_shift_enabled, random_shift_distance)
            csv_writers = _CsvWriterRegistry(chunk.items, output_folder, prefix)
            feedback.pushInfo(f'Verarbeite Objekt-Batch {batch_index}/{len(chunks)} mit {len(chunk.items)} Objekt(en).')

            try:
                for source_path, is_copc in pointcloud_sources:
                    if feedback.isCanceled():
                        break

                    feedback.pushInfo(f'Verarbeite Punktwolke: {source_path}')
                    if is_copc:
                        feedback.pushInfo('Verwende COPC-Teilabfrage für diesen Objekt-Batch.')
                        self._consume_copc_subset(source_path, chunk, renderers, csv_writers, point_shifts)
                    else:
                        self._consume_pointcloud_chunk(source_path, chunk, renderers, csv_writers, point_shifts)
                    current_step += 1
                    feedback.setProgress(int(current_step * 100 / total_steps))
            finally:
                csv_writers.close()

            written += self._write_rendered_images(chunk.items, renderers, output_folder, prefix)

        if written <= 0:
            raise QgsProcessingException(self.tr('Keine Punkte in den gepufferten Objekt-Bounds gefunden.'))

        feedback.setProgress(100)
        feedback.pushInfo(f'{written} Projektionsgrafik(en) geschrieben.')
        return {
            self.OUTPUT: output_folder,
            self.OUTPUT_COUNT: written,
        }

    def _resolve_pointcloud_sources(self, pointcloud_layers):
        sources = []
        for pointcloud_layer in pointcloud_layers:
            source_path = pointcloud_layer.source() if hasattr(pointcloud_layer, 'source') else ''
            if not source_path:
                raise QgsProcessingException(self.tr('Eine der Punktwolken hat keinen Dateipfad.'))
            sources.append((source_path, self._can_query_copc(source_path)))
        return sources

    def _create_renderers(self, items):
        return {
            item.export_object.export_id: ProjectionViewRenderer(
                item.render_bounds,
                view_width=self.DEFAULT_VIEW_SIZE,
                view_height=self.DEFAULT_VIEW_SIZE,
                panel_gap=self.DEFAULT_PANEL_GAP,
            )
            for item in items
        }

    def _create_point_shifts(self, items, enabled: bool, max_distance: float):
        distance = float(max_distance)
        if not enabled or distance <= 0.0:
            return {}
        return {
            item.export_object.export_id: self._random_shift_vector(distance)
            for item in items
        }

    def _random_shift_vector(self, max_distance: float) -> np.ndarray:
        distance = float(max_distance)
        return np.random.default_rng().uniform(
            -distance,
            distance,
            size=3,
        ).astype(np.float64)

    def _consume_pointcloud_chunk(self, source_path: str, chunk, renderers, csv_writers, point_shifts):
        bounds = self._chunk_query_bounds(chunk, point_shifts)
        try:
            chunk_iterator = PointCloudSource.iter_xyz_rgb_chunks(source_path, bounds=bounds)
            for pointcloud_chunk in chunk_iterator:
                xyz = np.column_stack((pointcloud_chunk.x, pointcloud_chunk.y, pointcloud_chunk.z))
                if len(xyz) == 0:
                    continue
                self._consume_xyz_for_items(xyz, chunk.items, renderers, csv_writers, point_shifts)
        except PointCloudSourceError as exc:
            raise QgsProcessingException(str(exc)) from exc

    def _consume_copc_subset(self, source_path: str, chunk, renderers, csv_writers, point_shifts):
        bounds = self._chunk_query_bounds(chunk, point_shifts)
        try:
            pointcloud_data, load_info = PointCloudSource.load_xyz(source_path, bounds=bounds)
        except PointCloudSourceError as exc:
            raise QgsProcessingException(str(exc)) from exc

        if getattr(load_info, 'mode', None) != 'copc_subset':
            self._consume_pointcloud_chunk(source_path, chunk, renderers, csv_writers, point_shifts)
            return

        xyz = np.asarray(pointcloud_data.xyz, dtype=np.float64)
        if len(xyz) == 0:
            return
        self._consume_xyz_for_items(xyz, chunk.items, renderers, csv_writers, point_shifts)

    def _consume_xyz_for_items(self, xyz: np.ndarray, items, renderers, csv_writers, point_shifts):
        for item in items:
            selection_bounds = self._shifted_coordinate_bounds(
                item,
                point_shifts.get(item.export_object.export_id),
            )
            local_mask = self._bounds_mask(xyz, selection_bounds)
            if not np.any(local_mask):
                continue
            item_xyz = xyz[local_mask]
            renderers[item.export_object.export_id].consume(item_xyz)
            csv_writers.write_points(item, item_xyz)

    @staticmethod
    def _chunk_query_bounds(chunk, point_shifts):
        if chunk.bounds is None:
            return None
        if not point_shifts:
            mins = np.asarray(chunk.bounds[0], dtype=np.float64)
            maxs = np.asarray(chunk.bounds[1], dtype=np.float64)
        else:
            mins = []
            maxs = []
            for item in chunk.items:
                shift = point_shifts.get(item.export_object.export_id)
                shifted_bounds = ExportPointcloudProjectionViewsAlgorithm._shifted_coordinate_bounds(item, shift)
                mins.append(np.asarray(shifted_bounds.mins, dtype=np.float64))
                maxs.append(np.asarray(shifted_bounds.maxs, dtype=np.float64))
            mins = np.min(np.asarray(mins, dtype=np.float64), axis=0)
            maxs = np.max(np.asarray(maxs, dtype=np.float64), axis=0)
        return (
            tuple(float(v) for v in mins),
            tuple(float(v) for v in maxs),
        )

    @staticmethod
    def _shifted_coordinate_bounds(item, shift) -> ProjectionRenderBounds:
        if shift is None:
            return item.coordinate_bounds
        offset = np.asarray(shift, dtype=np.float64)
        return ProjectionRenderBounds(
            mins=np.asarray(item.coordinate_bounds.mins, dtype=np.float64) + offset,
            maxs=np.asarray(item.coordinate_bounds.maxs, dtype=np.float64) + offset,
        )

    @staticmethod
    def _can_query_copc(source_path: str) -> bool:
        try:
            import laspy
            CopcReader = getattr(laspy, 'CopcReader', None)
            if CopcReader is None:
                from laspy.copc import CopcReader  # type: ignore
            with CopcReader.open(source_path):
                return True
        except Exception:
            return False

    @classmethod
    def _build_projection_items(cls, features, buffer_distance: float):
        items = []
        skipped = 0
        export_id = 1
        for feature in features:
            geometry = feature.geometry()
            if geometry is None or geometry.isEmpty():
                skipped += 1
                continue

            bounds = cls._object_projection_bounds(feature, geometry)
            if bounds is None:
                skipped += 1
                continue

            mins, maxs = bounds
            coordinate_bounds = cls._expanded_coordinate_bounds(mins, maxs, buffer_distance)
            render_bounds = cls._render_bounds_for_display(coordinate_bounds)
            export_object = _ProjectionExportObject(
                object_id=int(feature.id()),
                export_id=export_id,
                bounds=coordinate_bounds,
            )
            items.append(
                ProjectionExportItem(
                    feature_id=int(feature.id()),
                    export_object=export_object,
                    coordinate_bounds=coordinate_bounds,
                    render_bounds=render_bounds,
                )
            )
            export_id += 1
        return items, skipped

    @classmethod
    def _object_projection_bounds(cls, feature, geometry):
        cylinder_bounds = cls._cylinder_bounds(feature)
        if cylinder_bounds is not None:
            return cylinder_bounds

        xy_bounds = _geometry_xy_bounds(geometry)
        if xy_bounds is None:
            return None
        min_z, max_z = _feature_z_bounds(feature, geometry)
        min_x, min_y, max_x, max_y = xy_bounds
        return (
            np.array([min_x, min_y, min_z], dtype=np.float64),
            np.array([max_x, max_y, max_z], dtype=np.float64),
        )

    @staticmethod
    def _cylinder_bounds(feature):
        start_x = _attribute_float(feature, 'start_x')
        start_y = _attribute_float(feature, 'start_y')
        start_z = _attribute_float(feature, 'start_z')
        end_x = _attribute_float(feature, 'end_x')
        end_y = _attribute_float(feature, 'end_y')
        end_z = _attribute_float(feature, 'end_z')
        if None in (start_x, start_y, start_z, end_x, end_y, end_z):
            return None

        radius = _attribute_float(feature, 'radius')
        if radius is None or radius <= 0.0:
            diameter = _attribute_float(feature, 'diameter')
            if diameter is not None and diameter > 0.0:
                radius = diameter / 2.0
        if radius is None or radius <= 0.0:
            return None

        start = np.array([start_x, start_y, start_z], dtype=np.float64)
        end = np.array([end_x, end_y, end_z], dtype=np.float64)
        radius = float(radius)
        return np.minimum(start, end) - radius, np.maximum(start, end) + radius

    @staticmethod
    def _expanded_coordinate_bounds(mins, maxs, buffer_distance: float) -> ProjectionRenderBounds:
        mins = np.asarray(mins, dtype=np.float64).copy()
        maxs = np.asarray(maxs, dtype=np.float64).copy()
        distance = float(buffer_distance)
        if distance > 0.0:
            mins -= distance
            maxs += distance
        return ProjectionRenderBounds(mins=mins, maxs=maxs)

    @classmethod
    def _render_bounds_for_display(cls, coordinate_bounds: ProjectionRenderBounds) -> ProjectionRenderBounds:
        mins = np.asarray(coordinate_bounds.mins, dtype=np.float64).copy()
        maxs = np.asarray(coordinate_bounds.maxs, dtype=np.float64).copy()
        center = (mins + maxs) / 2.0
        extent = maxs - mins
        small_axes = extent < cls._MIN_RENDER_EXTENT
        if np.any(small_axes):
            mins[small_axes] = center[small_axes] - cls._MIN_RENDER_EXTENT / 2.0
            maxs[small_axes] = center[small_axes] + cls._MIN_RENDER_EXTENT / 2.0
        return ProjectionRenderBounds(mins=mins, maxs=maxs)

    @classmethod
    def _bounds_mask(cls, xyz: np.ndarray, bounds: ProjectionRenderBounds) -> np.ndarray:
        mins = bounds.mins
        maxs = bounds.maxs
        return (
            (xyz[:, 0] >= mins[0] - cls._EPSILON) & (xyz[:, 0] <= maxs[0] + cls._EPSILON)
            & (xyz[:, 1] >= mins[1] - cls._EPSILON) & (xyz[:, 1] <= maxs[1] + cls._EPSILON)
            & (xyz[:, 2] >= mins[2] - cls._EPSILON) & (xyz[:, 2] <= maxs[2] + cls._EPSILON)
        )

    @staticmethod
    def _write_rendered_images(items, renderers, output_folder: str, prefix: str):
        written = 0
        for item in items:
            renderer = renderers[item.export_object.export_id]
            if not renderer.has_points:
                continue
            output_path = build_object_export_file_path(
                output_folder,
                item.export_object,
                EXPORT_KIND_POINTCLOUD_PROJECTION_VIEWS,
                'png',
                prefix=prefix,
            )
            save_png_image(renderer.canvas(), output_path)
            written += 1
        return written


class _ProjectionExportObject:
    def __init__(self, object_id: int, export_id: int, bounds: ProjectionRenderBounds):
        self.object_id = int(object_id)
        self.export_id = int(export_id)
        self.object_key = build_object_key(export_id=int(export_id))
        self.box = BoundsBox(
            min=BoundsPoint(
                float(bounds.mins[0]),
                float(bounds.mins[1]),
                float(bounds.mins[2]),
            ),
            max=BoundsPoint(
                float(bounds.maxs[0]),
                float(bounds.maxs[1]),
                float(bounds.maxs[2]),
            ),
        )


class _CsvWriterRegistry:
    _HEADER = (
        'x_local',
        'y_local',
        'z_local',
        'x_centered',
        'y_centered',
        'z_centered',
        'x_original',
        'y_original',
        'z_original',
    )

    def __init__(self, items, output_folder: str, prefix: str):
        self._output_folder = output_folder
        self._prefix = prefix
        self._states = {}

    def write_points(self, item: ProjectionExportItem, xyz: np.ndarray):
        if len(xyz) == 0:
            return
        state = self._state_for_item(item)
        writer = state['writer']
        mins = np.asarray(item.coordinate_bounds.mins, dtype=np.float64)
        center = (mins + np.asarray(item.coordinate_bounds.maxs, dtype=np.float64)) / 2.0
        for point in np.asarray(xyz, dtype=np.float64):
            local = point - mins
            centered = point - center
            writer.writerow(
                tuple(_format_float(value) for value in (
                    local[0],
                    local[1],
                    local[2],
                    centered[0],
                    centered[1],
                    centered[2],
                    point[0],
                    point[1],
                    point[2],
                ))
            )

    def close(self):
        for state in self._states.values():
            state['handle'].close()
        self._states.clear()

    def _state_for_item(self, item: ProjectionExportItem):
        export_id = item.export_object.export_id
        state = self._states.get(export_id)
        if state is not None:
            return state

        file_path = build_object_export_file_path(
            self._output_folder,
            item.export_object,
            EXPORT_KIND_POINTCLOUD_LOCAL_COORDINATES,
            'csv',
            prefix=self._prefix,
        )
        handle = open(file_path, 'w', newline='', encoding='utf-8')
        writer = csv.writer(handle)
        writer.writerow(self._HEADER)
        state = {
            'handle': handle,
            'writer': writer,
            'path': file_path,
        }
        self._states[export_id] = state
        return state


def _format_float(value) -> str:
    return format(float(value), '.12g')


def _geometry_xy_bounds(geometry):
    try:
        bbox = geometry.boundingBox()
        return (
            float(bbox.xMinimum()),
            float(bbox.yMinimum()),
            float(bbox.xMaximum()),
            float(bbox.yMaximum()),
        )
    except Exception:
        pass

    try:
        vertices = list(geometry.vertices())
    except Exception:
        vertices = []
    if not vertices:
        return None
    xs = [float(vertex.x()) for vertex in vertices]
    ys = [float(vertex.y()) for vertex in vertices]
    return min(xs), min(ys), max(xs), max(ys)


def _feature_z_bounds(feature, geometry):
    z_values = []
    try:
        for vertex in geometry.vertices():
            z_value = float(vertex.z())
            if np.isfinite(z_value):
                z_values.append(z_value)
    except Exception:
        pass
    if z_values:
        return min(z_values), max(z_values)

    min_z = _attribute_float(feature, 'min_z')
    max_z = _attribute_float(feature, 'max_z')
    if min_z is not None and max_z is not None:
        return float(min_z), float(max_z)

    z_value = _attribute_float(feature, 'z')
    if z_value is not None:
        return float(z_value), float(z_value)
    if min_z is not None:
        return float(min_z), float(min_z)
    if max_z is not None:
        return float(max_z), float(max_z)
    return 0.0, 0.0


def _attribute_float(feature, field_name):
    fields = feature.fields()
    if fields is not None and hasattr(fields, 'lookupField') and fields.lookupField(field_name) < 0:
        return None
    try:
        value = feature[field_name]
    except Exception:
        return None
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
