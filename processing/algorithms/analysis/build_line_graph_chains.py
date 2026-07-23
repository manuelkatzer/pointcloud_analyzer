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
    start: tuple[float, float, float]
    end: tuple[float, float, float]
    direction: tuple[float, float, float]
    length: float
    min_z: float
    max_z: float
    linearity: float | None

    @property
    def midpoint(self):
        return (
            (self.start[0] + self.end[0]) / 2.0,
            (self.start[1] + self.end[1]) / 2.0,
            (self.start[2] + self.end[2]) / 2.0,
        )


@dataclass(frozen=True)
class EndpointRecord:
    segment_id: int
    is_start: bool
    point: tuple[float, float, float]
    forward_direction: tuple[float, float, float]

    @property
    def key(self):
        return (self.segment_id, 1 if self.is_start else 0)


@dataclass(frozen=True)
class CandidateEdge:
    source_endpoint: EndpointRecord
    target_endpoint: EndpointRecord
    cost: float
    gap_length: float
    axis_distance: float
    angle_deg: float
    z_offset: float


@dataclass(frozen=True)
class ResolvedPath:
    component_id: int
    path_role: str
    parent_chain_id: int
    segment_ids: tuple[int, ...]


class BuildLineGraphChainsAlgorithm(BaseProcessingAlgorithm):
    ALGORITHM_ID = 'buildlinegraphchains'
    DISPLAY_NAME = 'Linienstrukturen graphbasiert verbinden'
    GROUP_ID, GROUP_NAME = groups.STRUCTURES
    SHORT_HELP = (
        'Verbindet Liniensegmente aus der Linien-Erkennung über einen graphbasierten '
        '3D-Endpunktabgleich zu Backbone- und Branch-Pfaden. Überbrückte Luecken werden '
        'als eigener Gap-Layer ausgegeben.'
    )

    INPUT = 'INPUT'
    AXIS_TOLERANCE = 'AXIS_TOLERANCE'
    MAX_ANGLE_DEG = 'MAX_ANGLE_DEG'
    MAX_GAP_LENGTH = 'MAX_GAP_LENGTH'
    MAX_VERTICAL_COMPONENT = 'MAX_VERTICAL_COMPONENT'
    MAX_Z_OFFSET = 'MAX_Z_OFFSET'
    MIN_SEGMENTS = 'MIN_SEGMENTS'
    MAX_BRANCHES_PER_END = 'MAX_BRANCHES_PER_END'
    BRANCH_COST_RATIO = 'BRANCH_COST_RATIO'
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
                self.AXIS_TOLERANCE,
                self.tr('Maximaler Achsabstand für Anschluss (Layer-Einheiten)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=0.10,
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
                self.MAX_GAP_LENGTH,
                self.tr('Maximale Distanz zwischen Segmentenden'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=1.20,
                minValue=0.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MAX_VERTICAL_COMPONENT,
                self.tr('Maximale vertikale Richtungskomponente'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=0.30,
                minValue=0.0,
                maxValue=1.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MAX_Z_OFFSET,
                self.tr('Maximaler Z-Versatz am Anschluss'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=0.60,
                minValue=0.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MIN_SEGMENTS,
                self.tr('Minimale Segmentanzahl pro Pfad'),
                type=QgsProcessingParameterNumber.Integer,
                defaultValue=2,
                minValue=1,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MAX_BRANCHES_PER_END,
                self.tr('Maximale Kandidatenzahl pro Segmentende'),
                type=QgsProcessingParameterNumber.Integer,
                defaultValue=2,
                minValue=1,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.BRANCH_COST_RATIO,
                self.tr('Zulässiges Kostenverhältnis relativ zum besten Kandidaten'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=1.20,
                minValue=1.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterFeatureSink(
                self.OUTPUT,
                self.tr('Linienstrukturen'),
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
        deps = self._import_dependencies()
        layer = require_vector_layer(self, parameters, context, self.INPUT, 'Liniensegment-Layer')
        features = require_non_empty_features(self, layer, 'Liniensegmente')

        axis_tolerance = self.parameterAsDouble(parameters, self.AXIS_TOLERANCE, context)
        max_angle_deg = self.parameterAsDouble(parameters, self.MAX_ANGLE_DEG, context)
        max_gap_length = self.parameterAsDouble(parameters, self.MAX_GAP_LENGTH, context)
        max_vertical_component = self.parameterAsDouble(parameters, self.MAX_VERTICAL_COMPONENT, context)
        max_z_offset = self.parameterAsDouble(parameters, self.MAX_Z_OFFSET, context)
        min_segments = self.parameterAsInt(parameters, self.MIN_SEGMENTS, context)
        max_branches_per_end = self.parameterAsInt(parameters, self.MAX_BRANCHES_PER_END, context)
        branch_cost_ratio = self.parameterAsDouble(parameters, self.BRANCH_COST_RATIO, context)
        min_direction_cosine = math.cos(math.radians(max_angle_deg))

        fields = self._create_chain_fields()
        sink, dest_id = self.create_feature_sink(
            parameters,
            context,
            self.OUTPUT,
            fields,
            QgsWkbTypes.LineStringZ,
            layer.crs(),
            default_layer_name='Linienstrukturen',
            input_layer_name=layer.name(),
            error_message='Ausgabe-Sink konnte nicht erstellt werden.',
            feedback=feedback,
            configure_layer=self._configure_output_layer,
        )

        gap_fields = self._create_gap_fields()
        gap_sink, gap_dest_id = self.create_feature_sink(
            parameters,
            context,
            self.GAP_OUTPUT,
            gap_fields,
            QgsWkbTypes.LineStringZ,
            layer.crs(),
            default_layer_name='Linienstrukturen Gaps',
            input_layer_name=layer.name(),
            error_message='Gap-Ausgabe-Sink konnte nicht erstellt werden.',
            feedback=feedback,
            configure_layer=self._configure_output_layer,
        )

        segments = self._extract_segments(features, feedback)
        feedback.pushInfo(f'{len(segments)} gültige Segment(e) nach Vorprüfung')
        if not segments:
            return {self.OUTPUT: dest_id, self.GAP_OUTPUT: gap_dest_id}

        endpoints, tree, endpoint_lookup = self._build_endpoint_index(segments, deps)
        candidate_map = self._build_candidates(
            segments=segments,
            endpoints=endpoints,
            tree=tree,
            endpoint_lookup=endpoint_lookup,
            axis_tolerance=axis_tolerance,
            max_gap_length=max_gap_length,
            max_z_offset=max_z_offset,
            max_vertical_component=max_vertical_component,
            min_direction_cosine=min_direction_cosine,
            max_angle_deg=max_angle_deg,
            max_branches_per_end=max_branches_per_end,
            branch_cost_ratio=branch_cost_ratio,
        )
        graph, accepted_edge_count = self._build_graph(candidate_map, deps)
        feedback.pushInfo(f'{accepted_edge_count} reziproke Verbindung(en) akzeptiert')

        resolved_paths = self._resolve_components_to_paths(graph, segments, min_segments, deps)
        component_count = len({path.component_id for path in resolved_paths})
        feedback.pushInfo(f'{component_count} Komponente(n) erkannt')

        path_count, branch_count, gap_count = self._write_output_features(
            sink=sink,
            gap_sink=gap_sink,
            fields=fields,
            gap_fields=gap_fields,
            graph=graph,
            segments=segments,
            paths=resolved_paths,
            axis_tolerance=axis_tolerance,
        )
        feedback.pushInfo(f'{path_count - branch_count} Backbone-Pfad/Pfade erzeugt')
        feedback.pushInfo(f'{branch_count} Branch-Pfad/Pfade erzeugt')
        feedback.pushInfo(f'{gap_count} Gap(s) erkannt')

        return {self.OUTPUT: dest_id, self.GAP_OUTPUT: gap_dest_id}

    @staticmethod
    def _configure_output_layer(layer):
        layer.setCustomProperty('detection_type', 'line')

    def _import_dependencies(self):
        try:
            import networkx as nx
        except Exception as exc:
            raise QgsProcessingException(
                self.tr(
                    'Der Algorithmus benötigt das Python-Paket "networkx" in der QGIS-Python-Umgebung.'
                )
            ) from exc
        try:
            import scipy.spatial
        except Exception as exc:
            raise QgsProcessingException(
                self.tr(
                    'Der Algorithmus benötigt das Python-Paket "scipy" in der QGIS-Python-Umgebung.'
                )
            ) from exc
        return {
            'nx': nx,
            'cKDTree': scipy.spatial.cKDTree,
        }

    def _extract_segments(self, features, feedback):
        segments = {}
        next_segment_id = 1

        for feature in features:
            geometry = feature.geometry()
            if geometry is None or geometry.isEmpty():
                feedback.pushWarning(
                    f'Feature {feature.id()} hat keine gültige Geometrie und wird übersprungen.'
                )
                continue
            geometries = geometry.asGeometryCollection() if geometry.isMultipart() else [geometry]
            for part_index, part_geometry in enumerate(geometries, start=1):
                vertices = self._geometry_vertices(part_geometry)
                if len(vertices) < 2:
                    feedback.pushWarning(
                        f'Feature {feature.id()} Teil {part_index} hat weniger als 2 Vertices und wird übersprungen.'
                    )
                    continue
                if any(not self._is_finite_point(vertex) for vertex in vertices):
                    feedback.pushWarning(
                        f'Feature {feature.id()} Teil {part_index} enthält nicht-finite 3D-Werte und wird übersprungen.'
                    )
                    continue
                start = vertices[0]
                end = vertices[-1]
                direction_vector = self._sub(end, start)
                length = self._vector_length(direction_vector)
                if length <= self._EPSILON:
                    feedback.pushWarning(
                        f'Feature {feature.id()} Teil {part_index} hat Null-Länge und wird übersprungen.'
                    )
                    continue
                z_values = [vertex[2] for vertex in vertices]
                segments[next_segment_id] = SegmentRecord(
                    segment_id=next_segment_id,
                    source_feature_id=int(feature.id()),
                    vertices=tuple(vertices),
                    start=start,
                    end=end,
                    direction=(
                        direction_vector[0] / length,
                        direction_vector[1] / length,
                        direction_vector[2] / length,
                    ),
                    length=float(length),
                    min_z=float(min(z_values)),
                    max_z=float(max(z_values)),
                    linearity=self._extract_linearity(feature),
                )
                next_segment_id += 1

        return segments

    def _build_endpoint_index(self, segments, deps):
        endpoints = []
        points = []
        for segment_id in sorted(segments):
            segment = segments[segment_id]
            endpoints.append(
                EndpointRecord(
                    segment_id=segment_id,
                    is_start=True,
                    point=segment.start,
                    forward_direction=self._scale_vector(segment.direction, -1.0),
                )
            )
            points.append(segment.start)
            endpoints.append(
                EndpointRecord(
                    segment_id=segment_id,
                    is_start=False,
                    point=segment.end,
                    forward_direction=segment.direction,
                )
            )
            points.append(segment.end)

        tree = deps['cKDTree'](points)
        endpoint_lookup = {index: endpoint for index, endpoint in enumerate(endpoints)}
        return endpoints, tree, endpoint_lookup

    def _build_candidates(
        self,
        segments,
        endpoints,
        tree,
        endpoint_lookup,
        axis_tolerance,
        max_gap_length,
        max_z_offset,
        max_vertical_component,
        min_direction_cosine,
        max_angle_deg,
        max_branches_per_end,
        branch_cost_ratio,
    ):
        radius = max_gap_length + axis_tolerance
        candidate_map = {}

        for source_endpoint in endpoints:
            if abs(source_endpoint.forward_direction[2]) > max_vertical_component:
                candidate_map[source_endpoint.key] = []
                continue

            raw_candidates = []
            for candidate_index in tree.query_ball_point(source_endpoint.point, radius):
                target_endpoint = endpoint_lookup[candidate_index]
                candidate = self._build_candidate(
                    source_endpoint=source_endpoint,
                    target_endpoint=target_endpoint,
                    segments=segments,
                    axis_tolerance=axis_tolerance,
                    max_gap_length=max_gap_length,
                    max_z_offset=max_z_offset,
                    max_vertical_component=max_vertical_component,
                    min_direction_cosine=min_direction_cosine,
                    max_angle_deg=max_angle_deg,
                )
                if candidate is not None:
                    raw_candidates.append(candidate)

            raw_candidates.sort(
                key=lambda item: (
                    item.cost,
                    item.gap_length,
                    item.target_endpoint.segment_id,
                    0 if item.target_endpoint.is_start else 1,
                )
            )

            if not raw_candidates:
                candidate_map[source_endpoint.key] = []
                continue

            best_cost = raw_candidates[0].cost
            shortlist = []
            for rank, candidate in enumerate(raw_candidates, start=1):
                if rank > max_branches_per_end:
                    break
                if candidate.cost > best_cost * branch_cost_ratio + self._EPSILON:
                    break
                shortlist.append(candidate)
            candidate_map[source_endpoint.key] = shortlist

        return candidate_map

    def _build_candidate(
        self,
        source_endpoint,
        target_endpoint,
        segments,
        axis_tolerance,
        max_gap_length,
        max_z_offset,
        max_vertical_component,
        min_direction_cosine,
        max_angle_deg,
    ):
        if source_endpoint.segment_id == target_endpoint.segment_id:
            return None

        target_segment = segments[target_endpoint.segment_id]
        target_direction = (
            target_segment.direction
            if target_endpoint.is_start
            else self._scale_vector(target_segment.direction, -1.0)
        )
        if abs(target_direction[2]) > max_vertical_component:
            return None

        cosine = self._dot(source_endpoint.forward_direction, target_direction)
        if cosine < min_direction_cosine:
            return None

        gap_length = self._distance_3d(source_endpoint.point, target_endpoint.point)
        if gap_length > max_gap_length:
            return None

        far_point = target_segment.end if target_endpoint.is_start else target_segment.start
        axis_distance = max(
            self._distance_point_to_ray(
                target_endpoint.point,
                source_endpoint.point,
                source_endpoint.forward_direction,
            ),
            self._distance_point_to_ray(
                far_point,
                source_endpoint.point,
                source_endpoint.forward_direction,
            ),
        )
        if axis_distance > axis_tolerance:
            return None

        z_offset = abs(source_endpoint.point[2] - target_endpoint.point[2])
        if z_offset > max_z_offset:
            return None

        midpoint_delta = self._sub(target_segment.midpoint, source_endpoint.point)
        if self._dot(midpoint_delta, source_endpoint.forward_direction) < -self._EPSILON:
            return None

        angle_deg = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
        cost = self._connection_cost(
            source_segment=segments[source_endpoint.segment_id],
            target_segment=target_segment,
            axis_distance=axis_distance,
            gap_length=gap_length,
            angle_deg=angle_deg,
            z_offset=z_offset,
            axis_tolerance=axis_tolerance,
            max_gap_length=max_gap_length,
            max_angle_deg=max_angle_deg,
            max_z_offset=max_z_offset,
        )
        return CandidateEdge(
            source_endpoint=source_endpoint,
            target_endpoint=target_endpoint,
            cost=cost,
            gap_length=gap_length,
            axis_distance=axis_distance,
            angle_deg=angle_deg,
            z_offset=z_offset,
        )

    def _build_graph(self, candidate_map, deps):
        nx = deps['nx']
        graph = nx.Graph()
        accepted_edges = 0
        reciprocal_map = {}

        for source_key, candidates in candidate_map.items():
            reciprocal_map[source_key] = {
                candidate.target_endpoint.key: candidate for candidate in candidates
            }

        seen = set()
        for source_key, target_map in reciprocal_map.items():
            for target_key, candidate in target_map.items():
                reverse = reciprocal_map.get(target_key, {}).get(source_key)
                if reverse is None:
                    continue
                edge_key = tuple(sorted((source_key, target_key)))
                if edge_key in seen:
                    continue
                seen.add(edge_key)
                graph.add_edge(
                    candidate.source_endpoint.segment_id,
                    candidate.target_endpoint.segment_id,
                    cost=(candidate.cost + reverse.cost) / 2.0,
                    gap_length=(candidate.gap_length + reverse.gap_length) / 2.0,
                    axis_distance=(candidate.axis_distance + reverse.axis_distance) / 2.0,
                    angle_deg=(candidate.angle_deg + reverse.angle_deg) / 2.0,
                    z_offset=(candidate.z_offset + reverse.z_offset) / 2.0,
                    endpoints={
                        candidate.source_endpoint.segment_id: candidate.source_endpoint,
                        candidate.target_endpoint.segment_id: candidate.target_endpoint,
                    },
                )
                accepted_edges += 1

        return graph, accepted_edges

    def _resolve_components_to_paths(self, graph, segments, min_segments, deps):
        nx = deps['nx']
        resolved_paths = []

        for component_id, component_nodes in enumerate(nx.connected_components(graph), start=1):
            component_graph = graph.subgraph(component_nodes).copy()
            component_graph = self._open_cycles(component_graph)
            terminals = sorted(node for node, degree in component_graph.degree() if degree == 1)
            if len(terminals) < 2:
                continue

            backbone_path = self._select_backbone(component_graph, terminals, segments, deps)
            if backbone_path is None or len(backbone_path) < min_segments:
                continue

            resolved_paths.append(
                ResolvedPath(
                    component_id=component_id,
                    path_role='backbone',
                    parent_chain_id=0,
                    segment_ids=tuple(backbone_path),
                )
            )

            backbone_nodes = set(backbone_path)
            branch_targets = set(backbone_nodes)
            branch_targets.update(node for node, degree in component_graph.degree() if degree > 2)

            existing_paths = {tuple(backbone_path)}
            for terminal in terminals:
                if terminal in {backbone_path[0], backbone_path[-1]}:
                    continue
                branch_path = self._select_branch_path(
                    component_graph,
                    terminal,
                    branch_targets,
                    deps,
                )
                if branch_path is None or len(branch_path) < min_segments:
                    continue
                if branch_path[-1] not in backbone_nodes:
                    continue
                branch_key = tuple(branch_path)
                if branch_key in existing_paths:
                    continue
                existing_paths.add(branch_key)
                resolved_paths.append(
                    ResolvedPath(
                        component_id=component_id,
                        path_role='branch',
                        parent_chain_id=0,
                        segment_ids=branch_key,
                    )
                )

        return self._assign_parent_chain_ids(resolved_paths)

    def _assign_parent_chain_ids(self, paths):
        backbone_by_component = {}
        assigned = []
        for path in paths:
            if path.path_role == 'backbone':
                backbone_by_component[path.component_id] = len(assigned) + 1
            assigned.append(path)

        resolved = []
        for index, path in enumerate(assigned, start=1):
            parent_chain_id = 0
            if path.path_role == 'branch':
                parent_chain_id = backbone_by_component.get(path.component_id, 0)
            resolved.append(
                ResolvedPath(
                    component_id=path.component_id,
                    path_role=path.path_role,
                    parent_chain_id=parent_chain_id,
                    segment_ids=path.segment_ids,
                )
            )
        return resolved

    def _open_cycles(self, graph):
        opened = graph.copy()
        while self._terminal_count(opened) < 2 and opened.number_of_edges() > 0:
            removable_edges = []
            for first, second, data in opened.edges(data=True):
                if opened.degree(first) > 1 and opened.degree(second) > 1:
                    removable_edges.append((first, second, data))
            if not removable_edges:
                break
            edge_to_remove = max(
                removable_edges,
                key=lambda item: (
                    item[2].get('cost', 0.0),
                    item[2].get('gap_length', 0.0),
                    max(item[0], item[1]),
                    min(item[0], item[1]),
                ),
            )
            opened.remove_edge(edge_to_remove[0], edge_to_remove[1])
        return opened

    def _select_backbone(self, component_graph, terminals, segments, deps):
        nx = deps['nx']
        best_path = None
        best_key = None

        for index, start in enumerate(terminals):
            for end in terminals[index + 1:]:
                try:
                    path = nx.shortest_path(component_graph, start, end, weight='cost')
                except Exception:
                    continue
                total_length = sum(segments[segment_id].length for segment_id in path)
                mean_cost = self._mean_path_cost(component_graph, path)
                key = (total_length, -mean_cost, -min(path))
                if best_key is None or key > best_key:
                    best_key = key
                    best_path = path

        return best_path

    def _select_branch_path(self, component_graph, terminal, targets, deps):
        nx = deps['nx']
        best_path = None
        best_cost = None
        best_target = None

        for target in sorted(targets):
            if target == terminal:
                continue
            try:
                path = nx.shortest_path(component_graph, terminal, target, weight='cost')
            except Exception:
                continue
            path_cost = self._mean_path_cost(component_graph, path)
            if best_cost is None or path_cost < best_cost - self._EPSILON:
                best_cost = path_cost
                best_target = target
                best_path = path
            elif best_cost is not None and abs(path_cost - best_cost) <= self._EPSILON and target < best_target:
                best_target = target
                best_path = path

        return best_path

    def _write_output_features(self, sink, gap_sink, fields, gap_fields, graph, segments, paths, axis_tolerance):
        gap_id = 0
        branch_count = 0

        for chain_id, path in enumerate(paths, start=1):
            if path.path_role == 'branch':
                branch_count += 1
            chain_feature, gap_features = self._path_to_features(
                chain_id=chain_id,
                fields=fields,
                gap_fields=gap_fields,
                graph=graph,
                segments=segments,
                path=path,
                axis_tolerance=axis_tolerance,
            )
            sink.addFeature(chain_feature, QgsFeatureSink.FastInsert)
            for gap_feature in gap_features:
                gap_id += 1
                gap_feature.setAttribute('gap_id', int(gap_id))
                gap_sink.addFeature(gap_feature, QgsFeatureSink.FastInsert)

        return len(paths), branch_count, gap_id

    def _path_to_features(self, chain_id, fields, gap_fields, graph, segments, path, axis_tolerance):
        oriented_segments = self._orient_path_segments(graph, segments, path.segment_ids)
        vertices = []
        gaps = []
        source_ids = []
        edge_costs = []

        for index, oriented in enumerate(oriented_segments):
            source_ids.append(segments[oriented['segment_id']].source_feature_id)
            current_vertices = oriented['vertices']
            if not vertices:
                vertices.extend(current_vertices)
                continue

            edge_data = oriented['incoming_edge']
            previous_end = vertices[-1]
            next_start = current_vertices[0]
            edge_costs.append(edge_data.get('cost', 0.0))
            if self._distance_3d(previous_end, next_start) <= axis_tolerance:
                vertices.extend(current_vertices[1:])
                continue

            gaps.append(
                {
                    'from_segment': oriented_segments[index - 1]['segment_id'],
                    'to_segment': oriented['segment_id'],
                    'start': previous_end,
                    'end': next_start,
                    'cost': edge_data.get('cost', 0.0),
                }
            )
            vertices.extend(current_vertices)

        lengths = [
            self._distance_3d(vertices[index - 1], vertices[index])
            for index in range(1, len(vertices))
        ]
        feature = QgsFeature(fields)
        feature.setGeometry(self._vertices_to_geometry(vertices))
        feature.setAttribute('chain_id', int(chain_id))
        feature.setAttribute('component_id', int(path.component_id))
        feature.setAttribute('path_role', path.path_role)
        feature.setAttribute('parent_chain_id', int(path.parent_chain_id))
        feature.setAttribute('segment_count', int(len(path.segment_ids)))
        feature.setAttribute('vertex_count', int(len(vertices)))
        feature.setAttribute('gap_count', int(len(gaps)))
        feature.setAttribute('total_length', float(sum(lengths)))
        feature.setAttribute('min_z', float(min(vertex[2] for vertex in vertices)))
        feature.setAttribute('max_z', float(max(vertex[2] for vertex in vertices)))
        feature.setAttribute('mean_cost', float(sum(edge_costs) / len(edge_costs)) if edge_costs else 0.0)
        feature.setAttribute('source_ids', ','.join(str(value) for value in dict.fromkeys(source_ids)))

        gap_features = []
        for gap in gaps:
            gap_feature = QgsFeature(gap_fields)
            gap_feature.setGeometry(self._vertices_to_geometry((gap['start'], gap['end'])))
            gap_feature.setAttribute('gap_id', 0)
            gap_feature.setAttribute('chain_id', int(chain_id))
            gap_feature.setAttribute('component_id', int(path.component_id))
            gap_feature.setAttribute('path_role', path.path_role)
            gap_feature.setAttribute('from_segment', int(gap['from_segment']))
            gap_feature.setAttribute('to_segment', int(gap['to_segment']))
            gap_feature.setAttribute('gap_length', float(self._distance_3d(gap['start'], gap['end'])))
            gap_feature.setAttribute('edge_cost', float(gap['cost']))
            gap_feature.setAttribute('min_z', float(min(gap['start'][2], gap['end'][2])))
            gap_feature.setAttribute('max_z', float(max(gap['start'][2], gap['end'][2])))
            gap_features.append(gap_feature)

        return feature, gap_features

    def _orient_path_segments(self, graph, segments, segment_ids):
        if len(segment_ids) == 1:
            segment = segments[segment_ids[0]]
            return [{'segment_id': segment.segment_id, 'vertices': segment.vertices, 'incoming_edge': None}]

        oriented = []
        for index, segment_id in enumerate(segment_ids):
            segment = segments[segment_id]
            previous_id = segment_ids[index - 1] if index > 0 else None
            next_id = segment_ids[index + 1] if index + 1 < len(segment_ids) else None
            incoming_data = graph.get_edge_data(previous_id, segment_id) if previous_id is not None else None
            outgoing_data = graph.get_edge_data(segment_id, next_id) if next_id is not None else None

            if previous_id is None:
                endpoint = outgoing_data['endpoints'][segment_id]
                reverse = bool(endpoint.is_start)
            elif next_id is None:
                endpoint = incoming_data['endpoints'][segment_id]
                reverse = not endpoint.is_start
            else:
                incoming_endpoint = incoming_data['endpoints'][segment_id]
                outgoing_endpoint = outgoing_data['endpoints'][segment_id]
                reverse = (not incoming_endpoint.is_start) and outgoing_endpoint.is_start
                if incoming_endpoint.is_start == outgoing_endpoint.is_start:
                    reverse = not incoming_endpoint.is_start

            vertices = tuple(reversed(segment.vertices)) if reverse else segment.vertices
            oriented.append(
                {
                    'segment_id': segment.segment_id,
                    'vertices': vertices,
                    'incoming_edge': incoming_data,
                }
            )

        return oriented

    def _connection_cost(
        self,
        source_segment,
        target_segment,
        axis_distance,
        gap_length,
        angle_deg,
        z_offset,
        axis_tolerance,
        max_gap_length,
        max_angle_deg,
        max_z_offset,
    ):
        linearity_term = 0.01
        if source_segment.linearity is not None and target_segment.linearity is not None:
            mean_linearity = (source_segment.linearity + target_segment.linearity) / 2.0
            linearity_term = 0.05 * max(0.0, min(1.0, 1.0 - mean_linearity))
        return (
            0.45 * self._safe_ratio(axis_distance, axis_tolerance)
            + 0.25 * self._safe_ratio(gap_length, max_gap_length)
            + 0.15 * self._safe_ratio(angle_deg, max_angle_deg)
            + 0.10 * self._safe_ratio(z_offset, max_z_offset)
            + linearity_term
        )

    @staticmethod
    def _geometry_vertices(geometry):
        vertices = []
        for vertex in geometry.vertices():
            vertices.append((float(vertex.x()), float(vertex.y()), float(vertex.z())))
        return vertices

    @staticmethod
    def _extract_linearity(feature):
        try:
            value = float(feature['linearity'])
        except Exception:
            return None
        return value if math.isfinite(value) else None

    @classmethod
    def _terminal_count(cls, graph):
        return sum(1 for _node, degree in graph.degree() if degree == 1)

    @staticmethod
    def _mean_path_cost(graph, path):
        if len(path) < 2:
            return 0.0
        total = 0.0
        for index in range(1, len(path)):
            edge_data = graph.get_edge_data(path[index - 1], path[index]) or {}
            total += float(edge_data.get('cost', 0.0))
        return total / max(len(path) - 1, 1)

    @staticmethod
    def _safe_ratio(value, scale):
        return value / scale if scale > BuildLineGraphChainsAlgorithm._EPSILON else 0.0

    @staticmethod
    def _create_chain_fields():
        fields = QgsFields()
        fields.append(QgsField('chain_id', QVariant.Int))
        fields.append(QgsField('component_id', QVariant.Int))
        fields.append(QgsField('path_role', QVariant.String))
        fields.append(QgsField('parent_chain_id', QVariant.Int))
        fields.append(QgsField('segment_count', QVariant.Int))
        fields.append(QgsField('vertex_count', QVariant.Int))
        fields.append(QgsField('gap_count', QVariant.Int))
        fields.append(QgsField('total_length', QVariant.Double))
        fields.append(QgsField('min_z', QVariant.Double))
        fields.append(QgsField('max_z', QVariant.Double))
        fields.append(QgsField('mean_cost', QVariant.Double))
        fields.append(QgsField('source_ids', QVariant.String))
        return fields

    @staticmethod
    def _create_gap_fields():
        fields = QgsFields()
        fields.append(QgsField('gap_id', QVariant.Int))
        fields.append(QgsField('chain_id', QVariant.Int))
        fields.append(QgsField('component_id', QVariant.Int))
        fields.append(QgsField('path_role', QVariant.String))
        fields.append(QgsField('from_segment', QVariant.Int))
        fields.append(QgsField('to_segment', QVariant.Int))
        fields.append(QgsField('gap_length', QVariant.Double))
        fields.append(QgsField('edge_cost', QVariant.Double))
        fields.append(QgsField('min_z', QVariant.Double))
        fields.append(QgsField('max_z', QVariant.Double))
        return fields

    @staticmethod
    def _vertices_to_geometry(vertices):
        return QgsGeometry(QgsLineString([QgsPoint(x, y, z) for x, y, z in vertices]))

    @staticmethod
    def _is_finite_point(point):
        return all(math.isfinite(value) for value in point)

    @staticmethod
    def _sub(first, second):
        return (first[0] - second[0], first[1] - second[1], first[2] - second[2])

    @staticmethod
    def _dot(first, second):
        return first[0] * second[0] + first[1] * second[1] + first[2] * second[2]

    @staticmethod
    def _scale_vector(vector, factor):
        return (vector[0] * factor, vector[1] * factor, vector[2] * factor)

    @staticmethod
    def _vector_length(vector):
        return math.sqrt(vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2])

    @staticmethod
    def _distance_3d(first, second):
        return math.sqrt(
            (first[0] - second[0]) ** 2
            + (first[1] - second[1]) ** 2
            + (first[2] - second[2]) ** 2
        )

    @classmethod
    def _distance_point_to_ray(cls, point, origin, direction):
        direction_length = cls._vector_length(direction)
        if direction_length <= cls._EPSILON:
            return float('inf')
        unit = (
            direction[0] / direction_length,
            direction[1] / direction_length,
            direction[2] / direction_length,
        )
        delta = cls._sub(point, origin)
        projection = cls._dot(delta, unit)
        if projection < 0.0:
            closest = origin
        else:
            closest = (
                origin[0] + unit[0] * projection,
                origin[1] + unit[1] * projection,
                origin[2] + unit[2] * projection,
            )
        return cls._distance_3d(point, closest)
