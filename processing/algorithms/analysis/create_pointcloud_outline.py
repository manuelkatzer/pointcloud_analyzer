# -*- coding: utf-8 -*-
import os
from collections import defaultdict

import numpy as np
from qgis.PyQt.QtCore import QVariant
from qgis.core import (
    QgsFeature,
    QgsField,
    QgsFields,
    QgsGeometry,
    QgsPointXY,
    QgsProcessing,
    QgsProcessingException,
    QgsProcessingParameterFeatureSink,
    QgsProcessingParameterMultipleLayers,
    QgsProcessingParameterNumber,
    QgsWkbTypes,
)

from ...framework import groups
from ...framework.base_algorithm import BaseProcessingAlgorithm
from ...framework.feature_source import require_pointcloud_layers


class CreatePointcloudOutlineAlgorithm(BaseProcessingAlgorithm):
    ALGORITHM_ID = 'createpointcloudoutline'
    DISPLAY_NAME = 'Punktwolken-Umriss erzeugen'
    GROUP_ID, GROUP_NAME = groups.STRUCTURES
    SHORT_HELP = (
        'Erzeugt einen 2D-Umriss der Punktwolke als Polygon-/Multipolygon-Layer. '
        'Die Punktwolke wird dafür chunkweise in XY auf ein Raster projiziert und '
        'aus den belegten Zellen zu einer Flächengeometrie abgeleitet.'
    )

    INPUT = 'INPUT'
    CELL_SIZE = 'CELL_SIZE'
    MIN_POINTS_PER_CELL = 'MIN_POINTS_PER_CELL'
    SIMPLIFY_TOLERANCE = 'SIMPLIFY_TOLERANCE'
    OUTPUT = 'OUTPUT'

    _EDGE_MASK = np.uint64(0xFFFFFFFF)
    _CHUNK_SIZE = 1_000_000
    _DIRECTIONS = ((1, 0), (0, 1), (-1, 0), (0, -1))

    def initAlgorithm(self, config=None):
        self.addParameter(
            QgsProcessingParameterMultipleLayers(
                self.INPUT,
                self.tr('Punktwolken-Layer'),
                self.pointcloud_input_type(),
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.CELL_SIZE,
                self.tr('Rastergröße (m)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=0.5,
                minValue=0.01,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MIN_POINTS_PER_CELL,
                self.tr('Minimale Punkte pro Rasterzelle'),
                type=QgsProcessingParameterNumber.Integer,
                defaultValue=1,
                minValue=1,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.SIMPLIFY_TOLERANCE,
                self.tr('Vereinfachungstoleranz (m, 0 = aus)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=0.0,
                minValue=0.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterFeatureSink(
                self.OUTPUT,
                self.tr('Punktwolken-Umriss'),
                QgsProcessing.TypeVectorPolygon,
            )
        )

    def processAlgorithm(self, parameters, context, feedback):
        layers = require_pointcloud_layers(self, parameters, context, self.INPUT, 'Quell-Punktwolke')

        cell_size = self.parameterAsDouble(parameters, self.CELL_SIZE, context)
        min_points = self.parameterAsInt(parameters, self.MIN_POINTS_PER_CELL, context)
        simplify_tolerance = self.parameterAsDouble(parameters, self.SIMPLIFY_TOLERANCE, context)

        fields = self._create_fields()
        self._registered_output_layers = []
        primary_layer = layers[0]
        sink, dest_id = self.create_feature_sink(
            parameters,
            context,
            self.OUTPUT,
            fields,
            QgsWkbTypes.MultiPolygon,
            primary_layer.crs(),
            default_layer_name='Punktwolken-Umriss',
            input_layer_name=primary_layer.name() if len(layers) == 1 else None,
            error_message='Ausgabe-Sink konnte nicht erstellt werden.',
            feedback=feedback,
        )

        created_count = 0
        total_layers = max(len(layers), 1)

        for layer_index, layer in enumerate(layers, start=1):
            if feedback.isCanceled():
                break

            file_path = layer.source()
            if len(layers) == 1:
                feedback.pushInfo(f'Lade Punktwolke: {file_path}')
            else:
                feedback.pushInfo(f'Lade Punktwolke {layer_index}/{len(layers)}: {file_path}')

            scan_result = self._scan_pointcloud_cells(file_path, cell_size, min_points, feedback)
            if scan_result is None:
                if feedback.isCanceled():
                    break
                feedback.reportError(
                    self.tr(
                        f'Fuer Punktwolke "{layer.name()}" konnte kein Umriss erzeugt werden.'
                    )
                )
                feedback.setProgress(int(layer_index * 100 / total_layers))
                continue

            occupied_cells, min_xy, point_count, min_z, max_z = scan_result
            geometry = self._build_outline_geometry(occupied_cells, min_xy, cell_size, simplify_tolerance)
            if geometry is None or geometry.isEmpty():
                feedback.reportError(
                    self.tr(
                        f'Fuer Punktwolke "{layer.name()}" konnte keine gültige Umrissgeometrie erzeugt werden.'
                    )
                )
                feedback.setProgress(int(layer_index * 100 / total_layers))
                continue

            feature = QgsFeature(fields)
            feature.setGeometry(geometry)
            feature.setAttribute('source', layer.name() or os.path.basename(file_path))
            feature.setAttribute('point_count', int(point_count))
            feature.setAttribute('cell_count', int(len(occupied_cells)))
            feature.setAttribute('min_z', float(min_z))
            feature.setAttribute('max_z', float(max_z))
            feature.setAttribute('area', float(geometry.area()))

            sink.addFeature(feature)
            created_count += 1
            feedback.pushInfo(
                f'Umriss für "{layer.name()}" erstellt: {len(occupied_cells)} Rasterzellen, {geometry.area():.2f} m^2'
            )
            feedback.setProgress(int(layer_index * 100 / total_layers))

        if created_count == 0:
            raise QgsProcessingException(
                self.tr('Es konnte für keine der ausgewählten Punktwolken ein Umriss erzeugt werden.')
            )

        feedback.pushInfo(f'Fertig. {created_count} Umriss(e) erzeugt.')
        return {self.OUTPUT: dest_id}

    @classmethod
    def _scan_pointcloud_cells(cls, file_path, cell_size, min_points, feedback):
        try:
            import laspy
        except ImportError as exc:
            raise QgsProcessingException(
                'laspy ist nicht installiert. Bitte installieren: pip install laspy[lazrs]'
            ) from exc

        try:
            with laspy.open(file_path) as reader:
                header = reader.header
                point_count = int(header.point_count)
                if point_count <= 0:
                    feedback.reportError(f'Punktwolke "{os.path.basename(file_path)}" enthält keine Punkte.')
                    return None

                min_xy = np.asarray(header.mins[:2], dtype=np.float64)
                min_z = float(header.mins[2])
                max_z = float(header.maxs[2])
                cell_counts = defaultdict(int)
                processed_points = 0

                for points in reader.chunk_iterator(cls._CHUNK_SIZE):
                    if feedback.isCanceled():
                        return None

                    xs = np.asarray(points.x)
                    ys = np.asarray(points.y)
                    if xs.size == 0:
                        continue

                    grid_x = np.floor((xs - min_xy[0]) / cell_size).astype(np.uint64)
                    grid_y = np.floor((ys - min_xy[1]) / cell_size).astype(np.uint64)
                    packed = (grid_x << np.uint64(32)) | (grid_y & cls._EDGE_MASK)
                    unique_cells, counts = np.unique(packed, return_counts=True)

                    for packed_cell, count in zip(unique_cells.tolist(), counts.tolist()):
                        cell_x = int((packed_cell >> 32) & int(cls._EDGE_MASK))
                        cell_y = int(packed_cell & int(cls._EDGE_MASK))
                        cell_counts[(cell_x, cell_y)] += int(count)

                    processed_points += int(xs.size)
                    feedback.setProgress(min(int(processed_points * 100 / point_count), 100))

        except QgsProcessingException:
            raise
        except Exception as exc:
            raise QgsProcessingException(f'Fehler beim Laden der Punktwolke: {exc}') from exc

        occupied_cells = {
            cell for cell, count in cell_counts.items()
            if count >= min_points
        }
        if not occupied_cells:
            feedback.reportError(
                f'Fuer Punktwolke "{os.path.basename(file_path)}" wurden keine ausreichend belegten Rasterzellen gefunden.'
            )
            return None

        return occupied_cells, min_xy, point_count, min_z, max_z

    @classmethod
    def _build_outline_geometry(cls, occupied_cells, min_xy, cell_size, simplify_tolerance):
        boundary_edges = cls._build_boundary_edges(occupied_cells)
        if not boundary_edges:
            return None

        loops = cls._trace_boundary_loops(boundary_edges)
        if not loops:
            return None

        outer_polygons = []
        hole_polygons = []
        for loop in loops:
            ring = cls._loop_to_ring(loop, min_xy, cell_size)
            ring_geometry = QgsGeometry.fromPolygonXY([ring])
            signed_area = cls._signed_area(loop)
            if signed_area > 0:
                outer_polygons.append({'rings': [ring], 'geometry': ring_geometry})
            else:
                hole_polygons.append({'ring': ring, 'geometry': ring_geometry})

        if not outer_polygons:
            outer_polygons = [
                {'rings': [hole['ring'][::-1]], 'geometry': QgsGeometry.fromPolygonXY([hole['ring'][::-1]])}
                for hole in hole_polygons
            ]
            hole_polygons = []

        for hole in hole_polygons:
            hole_point = hole['geometry'].pointOnSurface()
            containing = [
                polygon for polygon in outer_polygons
                if polygon['geometry'].contains(hole_point)
            ]
            if not containing:
                outer_polygons.append(
                    {
                        'rings': [hole['ring'][::-1]],
                        'geometry': QgsGeometry.fromPolygonXY([hole['ring'][::-1]]),
                    }
                )
                continue

            target_polygon = min(containing, key=lambda polygon: polygon['geometry'].area())
            target_polygon['rings'].append(hole['ring'])

        multipolygon = [polygon['rings'] for polygon in outer_polygons]
        geometry = QgsGeometry.fromMultiPolygonXY(multipolygon)

        if simplify_tolerance > 0:
            geometry = geometry.simplify(simplify_tolerance)

        if geometry is not None and not geometry.isGeosValid():
            geometry = geometry.makeValid()

        return geometry

    @staticmethod
    def _build_boundary_edges(occupied_cells):
        edges = set()
        for cell_x, cell_y in occupied_cells:
            if (cell_x, cell_y - 1) not in occupied_cells:
                edges.add(((cell_x, cell_y), (cell_x + 1, cell_y)))
            if (cell_x + 1, cell_y) not in occupied_cells:
                edges.add(((cell_x + 1, cell_y), (cell_x + 1, cell_y + 1)))
            if (cell_x, cell_y + 1) not in occupied_cells:
                edges.add(((cell_x + 1, cell_y + 1), (cell_x, cell_y + 1)))
            if (cell_x - 1, cell_y) not in occupied_cells:
                edges.add(((cell_x, cell_y + 1), (cell_x, cell_y)))
        return edges

    @classmethod
    def _trace_boundary_loops(cls, boundary_edges):
        outgoing_edges = defaultdict(set)
        for start, end in boundary_edges:
            outgoing_edges[start].add(end)

        loops = []
        while outgoing_edges:
            start = next(iter(outgoing_edges))
            first_end = next(iter(outgoing_edges[start]))
            cls._consume_edge(outgoing_edges, start, first_end)

            loop = [start, first_end]
            current = first_end
            direction = (first_end[0] - start[0], first_end[1] - start[1])

            while current != start:
                next_end = cls._pick_next_edge(outgoing_edges, current, direction)
                if next_end is None:
                    raise QgsProcessingException('Die Boundary-Kontur konnte nicht geschlossen werden.')

                cls._consume_edge(outgoing_edges, current, next_end)
                loop.append(next_end)
                direction = (next_end[0] - current[0], next_end[1] - current[1])
                current = next_end

            loops.append(loop)

        return loops

    @classmethod
    def _pick_next_edge(cls, outgoing_edges, current, direction):
        candidates = outgoing_edges.get(current)
        if not candidates:
            return None

        direction_index = cls._DIRECTIONS.index(direction)
        priority = (
            cls._DIRECTIONS[(direction_index + 1) % 4],
            cls._DIRECTIONS[direction_index],
            cls._DIRECTIONS[(direction_index - 1) % 4],
            cls._DIRECTIONS[(direction_index + 2) % 4],
        )

        for dx, dy in priority:
            next_vertex = (current[0] + dx, current[1] + dy)
            if next_vertex in candidates:
                return next_vertex
        return None

    @staticmethod
    def _consume_edge(outgoing_edges, start, end):
        outgoing_edges[start].remove(end)
        if not outgoing_edges[start]:
            del outgoing_edges[start]

    @staticmethod
    def _signed_area(loop):
        area = 0.0
        for index in range(len(loop) - 1):
            x1, y1 = loop[index]
            x2, y2 = loop[index + 1]
            area += (x1 * y2) - (x2 * y1)
        return area / 2.0

    @staticmethod
    def _loop_to_ring(loop, min_xy, cell_size):
        return [
            QgsPointXY(
                float(min_xy[0] + vertex[0] * cell_size),
                float(min_xy[1] + vertex[1] * cell_size),
            )
            for vertex in loop
        ]

    @staticmethod
    def _create_fields() -> QgsFields:
        fields = QgsFields()
        fields.append(QgsField('source', QVariant.String))
        fields.append(QgsField('point_count', QVariant.LongLong))
        fields.append(QgsField('cell_count', QVariant.Int))
        fields.append(QgsField('min_z', QVariant.Double))
        fields.append(QgsField('max_z', QVariant.Double))
        fields.append(QgsField('area', QVariant.Double))
        return fields
