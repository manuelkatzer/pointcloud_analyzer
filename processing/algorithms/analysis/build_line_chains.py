# -*- coding: utf-8 -*-
import math
from dataclasses import dataclass

from qgis.PyQt.QtCore import QVariant
from qgis.core import (
    QgsFeature,
    QgsFeatureSink,
    QgsField,
    QgsFields,
    QgsGeometry,
    QgsLineString,
    QgsPoint,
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


@dataclass(frozen=True)
class SegmentRecord:
    segment_id: int
    source_feature_id: int
    vertices: tuple[tuple[float, float, float], ...]


@dataclass(frozen=True)
class OrientedSegment:
    segment: SegmentRecord
    reversed: bool = False

    @property
    def vertices(self):
        return tuple(reversed(self.segment.vertices)) if self.reversed else self.segment.vertices

    @property
    def start(self):
        return self.vertices[0]

    @property
    def end(self):
        return self.vertices[-1]

    @property
    def direction(self):
        return BuildLineChainsAlgorithm._segment_direction(self.vertices)

    @property
    def midpoint(self):
        a = self.start
        b = self.end
        return (
            (a[0] + b[0]) / 2.0,
            (a[1] + b[1]) / 2.0,
            (a[2] + b[2]) / 2.0,
        )


@dataclass(frozen=True)
class ChainStep:
    oriented_segment: OrientedSegment
    gap_before: bool = False


class BuildLineChainsAlgorithm(BaseProcessingAlgorithm):
    ALGORITHM_ID = 'buildlinechains'
    DISPLAY_NAME = 'Linienzüge aus Liniensegmenten bilden'
    GROUP_ID, GROUP_NAME = groups.STRUCTURES
    SHORT_HELP = (
        'Verbindet Liniensegmente über eine gerichtete Grid-Nachbarsuche zu Linienzügen. '
        'Das Matching orientiert sich an der gemeinsamen Linienachse; überbrückte Luecken '
        'werden als eigener Gap-Layer ausgegeben.'
    )

    INPUT = 'INPUT'
    CELL_SIZE = 'CELL_SIZE'
    MATCH_TOLERANCE = 'MATCH_TOLERANCE'
    MAX_ANGLE_DEG = 'MAX_ANGLE_DEG'
    MAX_VERTICAL_COMPONENT = 'MAX_VERTICAL_COMPONENT'
    MAX_GAP_CELLS = 'MAX_GAP_CELLS'
    MIN_SEGMENTS = 'MIN_SEGMENTS'
    OUTPUT = 'OUTPUT'
    GAP_OUTPUT = 'GAP_OUTPUT'

    _EPSILON = 1e-9

    def initAlgorithm(self, config=None):
        self.addParameter(
            QgsProcessingParameterVectorLayer(
                self.INPUT,
                self.tr('Liniensegment-Layer'),
                [QgsProcessing.TypeVectorLine],
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.CELL_SIZE,
                self.tr('Grid-Zellgröße für Strip-Suche (Layer-Einheiten)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=0.4,
                minValue=0.01,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MATCH_TOLERANCE,
                self.tr('Matching-Toleranz zur Linienachse (Layer-Einheiten)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=0.1,
                minValue=0.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MAX_ANGLE_DEG,
                self.tr('Maximale Richtungsabweichung (Grad)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=6.0,
                minValue=0.0,
                maxValue=180.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MAX_VERTICAL_COMPONENT,
                self.tr('Maximale vertikale Richtungskomponente'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=0.3,
                minValue=0.0,
                maxValue=1.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MAX_GAP_CELLS,
                self.tr('Maximal zu überbrückende Grid-Zellen (0 = keine Gap-Suche)'),
                type=QgsProcessingParameterNumber.Integer,
                defaultValue=2,
                minValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MIN_SEGMENTS,
                self.tr('Minimale Segmentanzahl pro Linienzug'),
                type=QgsProcessingParameterNumber.Integer,
                defaultValue=2,
                minValue=1,
            )
        )
        self.addParameter(
            QgsProcessingParameterFeatureSink(
                self.OUTPUT,
                self.tr('Linienzüge'),
                QgsProcessing.TypeVectorLine,
            )
        )
        self.addParameter(
            QgsProcessingParameterFeatureSink(
                self.GAP_OUTPUT,
                self.tr('Gaps'),
                QgsProcessing.TypeVectorLine,
            )
        )

    def processAlgorithm(self, parameters, context, feedback):
        layer = require_vector_layer(self, parameters, context, self.INPUT, 'Liniensegment-Layer')

        cell_size = self.parameterAsDouble(parameters, self.CELL_SIZE, context)
        match_tolerance = self.parameterAsDouble(parameters, self.MATCH_TOLERANCE, context)
        max_angle_deg = self.parameterAsDouble(parameters, self.MAX_ANGLE_DEG, context)
        max_vertical_component = self.parameterAsDouble(parameters, self.MAX_VERTICAL_COMPONENT, context)
        max_gap_cells = self.parameterAsInt(parameters, self.MAX_GAP_CELLS, context)
        min_segments = self.parameterAsInt(parameters, self.MIN_SEGMENTS, context)
        min_direction_cosine = math.cos(math.radians(max_angle_deg))

        fields = self._create_chain_fields()
        sink, dest_id = self.create_feature_sink(
            parameters,
            context,
            self.OUTPUT,
            fields,
            QgsWkbTypes.LineStringZ,
            layer.crs(),
            default_layer_name='Linienzüge',
            input_layer_name=layer.name(),
            error_message='Ausgabe-Sink konnte nicht erstellt werden.',
            configure_layer=self._configure_output_layer,
            feedback=feedback,
            suppress_child_loading=True,
        )

        gap_fields = self._create_gap_fields()
        gap_sink, gap_dest_id = self.create_feature_sink(
            parameters,
            context,
            self.GAP_OUTPUT,
            gap_fields,
            QgsWkbTypes.LineStringZ,
            layer.crs(),
            default_layer_name='Linienzüge Gaps',
            input_layer_name=layer.name(),
            error_message='Gap-Ausgabe-Sink konnte nicht erstellt werden.',
            configure_layer=self._configure_output_layer,
            feedback=feedback,
            suppress_child_loading=True,
        )

        global_chain_id = 0
        global_gap_id = 0
        total_chain_count = 0
        total_gap_count = 0

        if feedback.isCanceled():
            return {}

        features = require_non_empty_features(self, layer, 'Liniensegmente')
        segments = self._extract_segments(features)
        if not segments:
            raise QgsProcessingException(self.tr(f"Layer '{layer.name()}' enthält keine gültigen Liniensegmente."))

        feedback.pushInfo(f"Verarbeite Layer '{layer.name()}' mit {len(segments)} Segment(en)")
        grid = self._build_grid(segments, cell_size)
        chains = self._build_chains(
            segments=segments,
            grid=grid,
            cell_size=cell_size,
            match_tolerance=match_tolerance,
            min_direction_cosine=min_direction_cosine,
            max_vertical_component=max_vertical_component,
            max_gap_cells=max_gap_cells,
            min_segments=min_segments,
            feedback=feedback,
        )

        for chain in chains:
            global_chain_id += 1
            sink.addFeature(
                self._chain_to_feature(global_chain_id, chain, fields),
                QgsFeatureSink.FastInsert,
            )
            for gap_index, gap in enumerate(chain['gaps'], start=1):
                global_gap_id += 1
                gap_sink.addFeature(
                    self._gap_to_feature(global_chain_id, gap_index, global_gap_id, gap, gap_fields),
                    QgsFeatureSink.FastInsert,
                )

        total_chain_count += len(chains)
        total_gap_count += sum(len(chain['gaps']) for chain in chains)
        feedback.setProgress(100)

        output = {self.OUTPUT: dest_id}
        if gap_dest_id is not None:
            output[self.GAP_OUTPUT] = gap_dest_id

        feedback.pushInfo(f'{total_chain_count} Linienzug/Linienzüge erzeugt')
        feedback.pushInfo(f'{total_gap_count} Gap(s) erkannt')
        return output

    @staticmethod
    def _configure_output_layer(layer):
        layer.setCustomProperty('detection_type', 'line')

    def _extract_segments(self, features):
        segments = []
        segment_id = 1
        for feature in features:
            geometry = feature.geometry()
            if geometry is None or geometry.isEmpty():
                continue
            geometries = geometry.asGeometryCollection() if geometry.isMultipart() else [geometry]
            for part_geometry in geometries:
                vertices = self._geometry_vertices(part_geometry)
                if len(vertices) < 2:
                    continue
                segments.append(
                    SegmentRecord(
                        segment_id=segment_id,
                        source_feature_id=int(feature.id()),
                        vertices=tuple(vertices),
                    )
                )
                segment_id += 1
        return segments

    @staticmethod
    def _geometry_vertices(geometry):
        vertices = []
        for vertex in geometry.vertices():
            z_value = float(vertex.z())
            if math.isnan(z_value):
                z_value = 0.0
            vertices.append((float(vertex.x()), float(vertex.y()), z_value))
        return vertices

    def _build_grid(self, segments, cell_size):
        grid = {}
        for segment in segments:
            oriented = OrientedSegment(segment, False)
            midpoint = oriented.midpoint
            key = self._point_key(midpoint, cell_size)
            grid.setdefault(key, []).append(segment)
        return grid

    def _build_chains(
        self,
        segments,
        grid,
        cell_size,
        match_tolerance,
        min_direction_cosine,
        max_vertical_component,
        max_gap_cells,
        min_segments,
        feedback,
    ):
        done = set()
        chains = []
        total = max(len(segments), 1)

        for index, segment in enumerate(segments, start=1):
            if feedback.isCanceled():
                break
            if segment.segment_id in done:
                continue

            start_oriented = OrientedSegment(segment, False)
            start_key = self._point_key(start_oriented.midpoint, cell_size)
            chain = self._build_single_chain(
                start_key=start_key,
                start_segment=start_oriented,
                grid=grid,
                done=done,
                cell_size=cell_size,
                match_tolerance=match_tolerance,
                min_direction_cosine=min_direction_cosine,
                max_vertical_component=max_vertical_component,
                max_gap_cells=max_gap_cells,
            )
            if chain is not None and len(chain['segment_ids']) >= min_segments:
                chains.append(chain)

            feedback.setProgress(int(index * 100 / total))

        return chains

    def _build_single_chain(
        self,
        start_key,
        start_segment,
        grid,
        done,
        cell_size,
        match_tolerance,
        min_direction_cosine,
        max_vertical_component,
        max_gap_cells,
    ):
        if start_segment.segment.segment_id in done:
            return None

        done.add(start_segment.segment.segment_id)
        backward_steps = self._extend_chain(
            key=start_key,
            current=start_segment,
            grid=grid,
            done=done,
            cell_size=cell_size,
            match_tolerance=match_tolerance,
            min_direction_cosine=min_direction_cosine,
            max_vertical_component=max_vertical_component,
            max_gap_cells=max_gap_cells,
            forward=False,
        )
        forward_steps = self._extend_chain(
            key=start_key,
            current=start_segment,
            grid=grid,
            done=done,
            cell_size=cell_size,
            match_tolerance=match_tolerance,
            min_direction_cosine=min_direction_cosine,
            max_vertical_component=max_vertical_component,
            max_gap_cells=max_gap_cells,
            forward=True,
        )

        ordered_steps = []
        if backward_steps:
            for index in range(len(backward_steps) - 1, -1, -1):
                gap_before = False if index == len(backward_steps) - 1 else backward_steps[index + 1].gap_before
                ordered_steps.append(ChainStep(backward_steps[index].oriented_segment, gap_before))
            ordered_steps.append(ChainStep(start_segment, backward_steps[0].gap_before))
        else:
            ordered_steps.append(ChainStep(start_segment, False))
        ordered_steps.extend(forward_steps)

        vertices = []
        segment_ids = []
        source_feature_ids = []
        gaps = []
        previous_end = None
        previous_segment_id = None

        for step in ordered_steps:
            oriented = step.oriented_segment
            current_vertices = oriented.vertices
            if not current_vertices:
                continue

            if vertices:
                if step.gap_before:
                    gap_start = previous_end
                    gap_end = current_vertices[0]
                    gaps.append({
                        'from_segment_id': previous_segment_id,
                        'to_segment_id': oriented.segment.segment_id,
                        'start': gap_start,
                        'end': gap_end,
                    })
                    vertices.extend(current_vertices)
                else:
                    vertices.extend(current_vertices[1:])
            else:
                vertices.extend(current_vertices)

            segment_ids.append(oriented.segment.segment_id)
            source_feature_ids.append(oriented.segment.source_feature_id)
            previous_end = current_vertices[-1]
            previous_segment_id = oriented.segment.segment_id

        if len(vertices) < 2:
            return None

        return {
            'vertices': tuple(vertices),
            'segment_ids': tuple(segment_ids),
            'source_feature_ids': tuple(source_feature_ids),
            'gaps': gaps,
        }

    def _extend_chain(
        self,
        key,
        current,
        grid,
        done,
        cell_size,
        match_tolerance,
        min_direction_cosine,
        max_vertical_component,
        max_gap_cells,
        forward,
    ):
        steps = []
        current_key = key
        current_segment = current

        while True:
            next_segment, next_key = self._find_neighbour(
                key=current_key,
                current=current_segment,
                grid=grid,
                done=done,
                match_tolerance=match_tolerance,
                min_direction_cosine=min_direction_cosine,
                max_vertical_component=max_vertical_component,
                forward=forward,
            )
            used_gap = False

            if next_segment is None and max_gap_cells > 0:
                direction = current_segment.direction if forward else self._scale_vector(current_segment.direction, -1.0)
                if direction is not None and abs(direction[2]) <= max_vertical_component:
                    for step in range(2, max_gap_cells + 2):
                        next_segment, next_key = self._find_extrapolated(
                            key=current_key,
                            current=current_segment,
                            direction=direction,
                            step=step,
                            grid=grid,
                            done=done,
                            cell_size=cell_size,
                            match_tolerance=match_tolerance,
                            min_direction_cosine=min_direction_cosine,
                            max_vertical_component=max_vertical_component,
                            forward=forward,
                        )
                        if next_segment is not None:
                            used_gap = True
                            break

            if next_segment is None:
                break

            done.add(next_segment.segment.segment_id)
            steps.append(ChainStep(next_segment, gap_before=used_gap))
            current_segment = next_segment
            current_key = next_key

        return steps

    def _find_neighbour(
        self,
        key,
        current,
        grid,
        done,
        match_tolerance,
        min_direction_cosine,
        max_vertical_component,
        forward,
    ):
        best = None
        best_score = None

        for neighbour_key in self._neighbor_keys(key):
            for segment in grid.get(neighbour_key, []):
                if segment.segment_id in done:
                    continue
                candidate = self._match_candidate(
                    current=current,
                    segment=segment,
                    match_tolerance=match_tolerance,
                    min_direction_cosine=min_direction_cosine,
                    max_vertical_component=max_vertical_component,
                    forward=forward,
                )
                if candidate is None:
                    continue
                score = self._candidate_score(current, candidate, match_tolerance, forward)
                if best_score is None or score < best_score:
                    best = (candidate, neighbour_key)
                    best_score = score

        return best if best is not None else (None, key)

    def _find_extrapolated(
        self,
        key,
        current,
        direction,
        step,
        grid,
        done,
        cell_size,
        match_tolerance,
        min_direction_cosine,
        max_vertical_component,
        forward,
    ):
        origin = current.end if forward else current.start
        expected = (
            origin[0] + direction[0] * cell_size * step,
            origin[1] + direction[1] * cell_size * step,
            origin[2] + direction[2] * cell_size * step,
        )
        expected_key = self._point_key(expected, cell_size)

        best = None
        best_score = None
        for search_key in self._neighbor_keys(expected_key):
            for segment in grid.get(search_key, []):
                if segment.segment_id in done:
                    continue
                candidate = self._match_candidate(
                    current=current,
                    segment=segment,
                    match_tolerance=match_tolerance * 2.0,
                    min_direction_cosine=min_direction_cosine,
                    max_vertical_component=max_vertical_component,
                    forward=forward,
                    preferred_direction=direction,
                )
                if candidate is None:
                    continue
                score = self._candidate_score(current, candidate, match_tolerance * 2.0, forward)
                if best_score is None or score < best_score:
                    best = (candidate, search_key)
                    best_score = score

        return best if best is not None else (None, key)

    def _match_candidate(
        self,
        current,
        segment,
        match_tolerance,
        min_direction_cosine,
        max_vertical_component,
        forward,
        preferred_direction=None,
    ):
        candidates = [OrientedSegment(segment, False), OrientedSegment(segment, True)]
        best = None
        best_score = None

        base_direction = preferred_direction or current.direction
        if base_direction is None:
            return None
        if not forward:
            base_direction = self._scale_vector(base_direction, -1.0)

        if abs(base_direction[2]) > max_vertical_component:
            return None

        for oriented in candidates:
            direction = oriented.direction
            if direction is None:
                continue
            if abs(direction[2]) > max_vertical_component:
                continue

            cosine = self._dot(direction, base_direction)
            if cosine < min_direction_cosine:
                continue

            if forward:
                ray_origin = current.end
                line_origin = oriented.start
                line_end = oriented.end
            else:
                ray_origin = current.start
                line_origin = oriented.end
                line_end = oriented.start

            if self._distance_point_to_ray(line_origin, ray_origin, base_direction) > match_tolerance:
                continue
            if self._distance_point_to_ray(line_end, ray_origin, base_direction) > match_tolerance:
                continue
            if self._dot(self._sub(line_origin, ray_origin), base_direction) < -match_tolerance:
                continue
            if self._dot(self._sub(line_end, ray_origin), base_direction) <= self._EPSILON:
                continue

            midpoint_delta = self._sub(oriented.midpoint, ray_origin)
            if self._dot(midpoint_delta, base_direction) < -match_tolerance:
                continue

            score = self._candidate_score(current, oriented, match_tolerance, forward)
            if best_score is None or score < best_score:
                best = oriented
                best_score = score

        return best

    def _candidate_score(self, current, candidate, tolerance, forward):
        direction = current.direction
        if direction is None:
            return float('inf')
        anchor = current.end if forward else current.start
        score_direction = direction if forward else self._scale_vector(direction, -1.0)
        axis_distance = self._distance_point_to_ray(candidate.midpoint, anchor, score_direction)
        endpoint = candidate.start if forward else candidate.end
        endpoint_distance = self._distance_3d(anchor, endpoint)
        return axis_distance + min(endpoint_distance, tolerance * 10.0)

    def _chain_to_feature(self, chain_id, chain, fields):
        feature = QgsFeature(fields)
        feature.setGeometry(self._vertices_to_geometry(chain['vertices']))
        lengths = [
            self._distance_3d(chain['vertices'][index - 1], chain['vertices'][index])
            for index in range(1, len(chain['vertices']))
        ]
        z_values = [vertex[2] for vertex in chain['vertices']]
        unique_source_ids = list(dict.fromkeys(chain['source_feature_ids']))

        feature.setAttribute('chain_id', int(chain_id))
        feature.setAttribute('segment_count', int(len(chain['segment_ids'])))
        feature.setAttribute('vertex_count', int(len(chain['vertices'])))
        feature.setAttribute('gap_count', int(len(chain['gaps'])))
        feature.setAttribute('total_length', float(sum(lengths)))
        feature.setAttribute('min_z', float(min(z_values)))
        feature.setAttribute('max_z', float(max(z_values)))
        feature.setAttribute('source_ids', ','.join(str(feature_id) for feature_id in unique_source_ids))
        return feature

    def _gap_to_feature(self, chain_id, gap_index, gap_id, gap, fields):
        feature = QgsFeature(fields)
        feature.setGeometry(self._vertices_to_geometry((gap['start'], gap['end'])))
        feature.setAttribute('gap_id', int(gap_id))
        feature.setAttribute('chain_id', int(chain_id))
        feature.setAttribute('gap_index', int(gap_index))
        feature.setAttribute('from_segment', int(gap['from_segment_id']))
        feature.setAttribute('to_segment', int(gap['to_segment_id']))
        feature.setAttribute('gap_length', float(self._distance_3d(gap['start'], gap['end'])))
        feature.setAttribute('min_z', float(min(gap['start'][2], gap['end'][2])))
        feature.setAttribute('max_z', float(max(gap['start'][2], gap['end'][2])))
        return feature

    @staticmethod
    def _create_chain_fields():
        fields = QgsFields()
        fields.append(QgsField('chain_id', QVariant.Int))
        fields.append(QgsField('segment_count', QVariant.Int))
        fields.append(QgsField('vertex_count', QVariant.Int))
        fields.append(QgsField('gap_count', QVariant.Int))
        fields.append(QgsField('total_length', QVariant.Double))
        fields.append(QgsField('min_z', QVariant.Double))
        fields.append(QgsField('max_z', QVariant.Double))
        fields.append(QgsField('source_ids', QVariant.String))
        return fields

    @staticmethod
    def _create_gap_fields():
        fields = QgsFields()
        fields.append(QgsField('gap_id', QVariant.Int))
        fields.append(QgsField('chain_id', QVariant.Int))
        fields.append(QgsField('gap_index', QVariant.Int))
        fields.append(QgsField('from_segment', QVariant.Int))
        fields.append(QgsField('to_segment', QVariant.Int))
        fields.append(QgsField('gap_length', QVariant.Double))
        fields.append(QgsField('min_z', QVariant.Double))
        fields.append(QgsField('max_z', QVariant.Double))
        return fields

    @staticmethod
    def _vertices_to_geometry(vertices):
        line = QgsLineString([QgsPoint(x, y, z) for x, y, z in vertices])
        return QgsGeometry(line)

    @staticmethod
    def _point_key(point, cell_size):
        return (
            int(round(point[0] / cell_size)),
            int(round(point[1] / cell_size)),
        )

    @staticmethod
    def _neighbor_keys(key):
        kx, ky = key
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                yield (kx + dx, ky + dy)

    @staticmethod
    def _segment_direction(vertices):
        if len(vertices) < 2:
            return None
        start = vertices[0]
        end = vertices[-1]
        vector = (end[0] - start[0], end[1] - start[1], end[2] - start[2])
        length = BuildLineChainsAlgorithm._vector_length(vector)
        if length <= BuildLineChainsAlgorithm._EPSILON:
            return None
        return (vector[0] / length, vector[1] / length, vector[2] / length)

    @staticmethod
    def _distance_point_to_ray(point, origin, direction):
        direction_length = BuildLineChainsAlgorithm._vector_length(direction)
        if direction_length <= BuildLineChainsAlgorithm._EPSILON:
            return float('inf')
        dir_norm = (
            direction[0] / direction_length,
            direction[1] / direction_length,
            direction[2] / direction_length,
        )
        delta = BuildLineChainsAlgorithm._sub(point, origin)
        projection = BuildLineChainsAlgorithm._dot(delta, dir_norm)
        if projection < 0.0:
            closest = origin
        else:
            closest = (
                origin[0] + dir_norm[0] * projection,
                origin[1] + dir_norm[1] * projection,
                origin[2] + dir_norm[2] * projection,
            )
        return BuildLineChainsAlgorithm._distance_3d(point, closest)

    @staticmethod
    def _distance_3d(first, second):
        return math.sqrt(
            (first[0] - second[0]) ** 2
            + (first[1] - second[1]) ** 2
            + (first[2] - second[2]) ** 2
        )

    @staticmethod
    def _dot(first, second):
        return first[0] * second[0] + first[1] * second[1] + first[2] * second[2]

    @staticmethod
    def _sub(first, second):
        return (first[0] - second[0], first[1] - second[1], first[2] - second[2])

    @staticmethod
    def _scale_vector(vector, factor):
        return (vector[0] * factor, vector[1] * factor, vector[2] * factor)

    @staticmethod
    def _vector_length(vector):
        return math.sqrt(vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2])
