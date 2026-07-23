# -*- coding: utf-8 -*-
from dataclasses import dataclass
import math

import numpy as np
from qgis.PyQt.QtCore import QVariant
from qgis.core import (
    QgsFeature,
    QgsField,
    QgsProcessingException,
    QgsProcessingParameterMultipleLayers,
    QgsProcessingParameterNumber,
)

from ....export.xyz import PointCloudBoxIndex
from ...framework import groups
from ...framework.feature_source import require_pointcloud_layers
from ...framework.object_volume import build_object_volume, build_volume_work_item
from ...framework.pointcloud_chunking import build_spatial_chunks
from ...framework.pointcloud_source import PointCloudSource, PointCloudSourceError
from ...framework.vector_transform_algorithm import BaseVectorTransformAlgorithm


@dataclass(frozen=True)
class LineFitMetrics:
    status: str
    point_count: int
    score: float | None = None
    mean_distance: float | None = None
    rms_distance: float | None = None
    max_distance: float | None = None
    span: float | None = None

    def as_attributes(self):
        return {
            'line_fit_score': self.score,
            'line_fit_pts': int(self.point_count),
            'line_fit_mean': self.mean_distance,
            'line_fit_rms': self.rms_distance,
            'line_fit_max': self.max_distance,
            'line_fit_span': self.span,
            'line_fit_status': self.status,
        }


class ScoreObjectLinearityAlgorithm(BaseVectorTransformAlgorithm):
    ALGORITHM_ID = 'scoreobjectlinearity'
    DISPLAY_NAME = 'Geradlinigkeit von Objektpunkten bewerten'
    GROUP_ID, GROUP_NAME = groups.STRUCTURES
    SHORT_HELP = (
        'Bewertet pro Objekt, wie gut die Punkte innerhalb des 3D-Objektvolumens einer '
        'Geraden entsprechen. Die Best-Fit-Linie wird per PCA geschätzt, danach werden '
        'mittlere, RMS- und maximale Abweichung sowie ein normierter line_fit_score in '
        'einen neuen Ausgabe-Layer geschrieben. Zylinder mit start_*/end_* und '
        'radius/diameter werden als echter 3D-Zylinder ausgewertet; sonst wird die '
        'Footprint-Geometrie zusammen mit min_z/max_z als 3D-Prisma verwendet.'
    )

    INPUT_LABEL = '3D-Objekt-Layer'
    OUTPUT_LABEL = 'Objekt-Layer mit Linien-Score'
    DEFAULT_OUTPUT_NAME = 'Objekte mit Linien-Score'

    POINT_CLOUD = 'POINT_CLOUD'
    MIN_POINTS = 'MIN_POINTS'
    MAX_POINTS = 'MAX_POINTS'

    FIELD_SPECS = (
        ('line_fit_score', QVariant.Double),
        ('line_fit_pts', getattr(QVariant, 'LongLong', QVariant.Int)),
        ('line_fit_mean', QVariant.Double),
        ('line_fit_rms', QVariant.Double),
        ('line_fit_max', QVariant.Double),
        ('line_fit_span', QVariant.Double),
        ('line_fit_status', QVariant.String),
    )

    _EPSILON = 1e-9
    DEFAULT_CHUNK_ITEM_COUNT = 32

    def build_parameters(self):
        self.addParameter(
            QgsProcessingParameterMultipleLayers(
                self.POINT_CLOUD,
                self.tr('Quell-Punktwolken'),
                self.pointcloud_input_type(),
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MIN_POINTS,
                self.tr('Minimale Punktanzahl pro Objekt'),
                type=QgsProcessingParameterNumber.Integer,
                defaultValue=10,
                minValue=2,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MAX_POINTS,
                self.tr('Maximale Punkte pro Objekt (0 = alle)'),
                type=QgsProcessingParameterNumber.Integer,
                defaultValue=50000,
                minValue=0,
            )
        )

    def prepare_transform(self, parameters, context, layer, feedback):
        pointcloud_layers = require_pointcloud_layers(self, parameters, context, self.POINT_CLOUD, 'Quell-Punktwolke')
        pointcloud_paths = []
        for pointcloud_layer in pointcloud_layers:
            pointcloud_path = pointcloud_layer.source() if hasattr(pointcloud_layer, 'source') else ''
            if not pointcloud_path:
                raise QgsProcessingException(self.tr('Eine der Quell-Punktwolken hat keinen Dateipfad.'))
            pointcloud_paths.append(pointcloud_path)

        self._pointcloud_paths = pointcloud_paths
        self._min_points = max(self.parameterAsInt(parameters, self.MIN_POINTS, context), 2)
        raw_max_points = self.parameterAsInt(parameters, self.MAX_POINTS, context)
        self._max_points = raw_max_points if raw_max_points > 0 else None
        self._load_modes_logged = set()
        self._sampled_feature_count = 0
        self._feature_metrics = {}
        self._status_counts = {
            'ok': 0,
            'no_points': 0,
            'too_few_points': 0,
            'degenerate': 0,
            'invalid_geometry': 0,
        }
        if len(self._pointcloud_paths) == 1:
            feedback.pushInfo(f'Verwende Punktwolke: {self._pointcloud_paths[0]}')
        else:
            feedback.pushInfo(f'Verwende {len(self._pointcloud_paths)} Punktwolken.')
        self._prepare_feature_metrics(layer, feedback)

    def output_fields(self, layer):
        fields = self.clone_fields(layer.fields())
        existing_names = {fields.at(index).name() for index in range(fields.count())}
        for field_name, field_type in self.FIELD_SPECS:
            if field_name not in existing_names:
                fields.append(QgsField(field_name, field_type))
                existing_names.add(field_name)
        return fields

    def transform_features(self, feature, layer, fields, context, feedback):
        metrics = self._feature_metrics.get(
            int(feature.id()),
            LineFitMetrics(status='invalid_geometry', point_count=0),
        )

        out_feature = QgsFeature(fields)
        out_feature.setGeometry(feature.geometry())
        self._copy_attributes(feature, out_feature)
        for field_name, value in metrics.as_attributes().items():
            out_feature.setAttribute(field_name, value)
        return out_feature

    def after_transform(self, layer, created_count: int, feedback):
        feedback.pushInfo(f'{created_count} Objekt(e) verarbeitet.')
        feedback.pushInfo(f"{self._status_counts['ok']} Objekt(e) mit gültigem Linien-Score bewertet.")
        if self._status_counts['no_points']:
            feedback.pushInfo(f"{self._status_counts['no_points']} Objekt(e) ohne Punkte im Volumen.")
        if self._status_counts['too_few_points']:
            feedback.pushInfo(
                f"{self._status_counts['too_few_points']} Objekt(e) mit weniger als {self._min_points} Punkt(en)."
            )
        if self._status_counts['degenerate']:
            feedback.pushInfo(f"{self._status_counts['degenerate']} Objekt(e) mit degenerierter Punktverteilung.")
        if self._status_counts['invalid_geometry']:
            feedback.pushInfo(f"{self._status_counts['invalid_geometry']} Objekt(e) ohne auswertbare Geometrie.")
        if self._sampled_feature_count:
            feedback.pushInfo(
                f'Bei {self._sampled_feature_count} Objekt(en) wurde die Punktmenge für die Auswertung gesampelt.'
            )

    def pointcloud_chunk_item_count(self) -> int:
        return self.DEFAULT_CHUNK_ITEM_COUNT

    def _prepare_feature_metrics(self, layer, feedback):
        features = list(layer.getFeatures())
        if not features:
            return

        work_items = []
        for feature in features:
            geometry = feature.geometry()
            if geometry is None or geometry.isEmpty():
                self._feature_metrics[int(feature.id())] = self._register_status(
                    LineFitMetrics(status='invalid_geometry', point_count=0)
                )
                continue

            volume = build_object_volume(feature, geometry)
            if volume is None:
                self._feature_metrics[int(feature.id())] = self._register_status(
                    LineFitMetrics(status='invalid_geometry', point_count=0)
                )
                continue

            work_items.append(build_volume_work_item(feature.id(), volume))

        if not work_items:
            return

        chunks = build_spatial_chunks(work_items, max_chunk_items=self.pointcloud_chunk_item_count())
        feedback.pushInfo(
            f'Verarbeite {len(work_items)} Objekt(e) in {len(chunks)} räumlichen Chunk(s).'
        )

        processed = len(self._feature_metrics)
        total = max(len(features), 1)
        for chunk in chunks:
            if feedback.isCanceled():
                break

            pointcloud_xyz = self._load_chunk_points(chunk.bounds, feedback)
            point_index = PointCloudBoxIndex.build(pointcloud_xyz)

            for item in chunk.items:
                if feedback.isCanceled():
                    break

                candidate_xyz, _candidate_rgb, _mask = point_index.subset_points_and_rgb(item.export_object)
                inside_points = item.volume.filter_points(candidate_xyz)
                fit_points = self._sample_points_for_fit(inside_points, item.feature_id)
                metrics = self._register_status(self._fit_line(fit_points))
                self._feature_metrics[item.feature_id] = metrics
                processed += 1
                feedback.setProgress(int(processed * 100 / total))

    def _load_chunk_points(self, bounds, feedback) -> np.ndarray:
        chunk_arrays = []
        for pointcloud_path in self._pointcloud_paths:
            try:
                data, load_info = PointCloudSource.load_xyz(
                    pointcloud_path,
                    bounds=bounds,
                )
            except PointCloudSourceError as exc:
                raise QgsProcessingException(str(exc)) from exc

            self._log_load_info(load_info, feedback)
            xyz = np.asarray(data.xyz, dtype=np.float64)
            if xyz.size == 0:
                continue
            chunk_arrays.append(xyz)

        if not chunk_arrays:
            return np.empty((0, 3), dtype=np.float64)
        if len(chunk_arrays) == 1:
            return chunk_arrays[0]
        return np.concatenate(chunk_arrays, axis=0)

    def _log_load_info(self, load_info, feedback):
        mode = getattr(load_info, 'mode', '') or 'unknown'
        if mode in self._load_modes_logged:
            return

        self._load_modes_logged.add(mode)
        if mode == 'copc_subset':
            feedback.pushInfo('Punktwolken-Ausschnitte werden per COPC-Teilbereich geladen.')
        elif mode == 'chunk_subset':
            feedback.pushInfo('Punktwolken-Ausschnitte werden chunkweise aus der Quelldatei gelesen.')
        elif mode == 'copc_fallback':
            self._warn(
                feedback,
                'COPC-Teilbereiche sind für diese Punktwolke nicht verfügbar; verwende langsameren Fallback.'
            )
        elif mode == 'full':
            feedback.pushInfo('Die Punktwolke wird für die Objektauswertung ohne COPC-Subset geladen.')

    def _fit_line(self, xyz: np.ndarray) -> LineFitMetrics:
        if xyz.size == 0:
            return LineFitMetrics(status='no_points', point_count=0)

        finite_mask = np.all(np.isfinite(xyz), axis=1)
        points = np.asarray(xyz[finite_mask], dtype=np.float64)
        point_count = int(len(points))
        if point_count == 0:
            return LineFitMetrics(status='no_points', point_count=0)
        if point_count < self._min_points:
            return LineFitMetrics(status='too_few_points', point_count=point_count)

        centroid = np.mean(points, axis=0)
        centered = points - centroid
        total_variance = float(np.mean(np.sum(centered * centered, axis=1)))
        if total_variance <= self._EPSILON:
            return LineFitMetrics(status='degenerate', point_count=point_count)

        try:
            _u, _s, vh = np.linalg.svd(centered, full_matrices=False)
        except np.linalg.LinAlgError:
            return LineFitMetrics(status='degenerate', point_count=point_count)

        direction = np.asarray(vh[0], dtype=np.float64)
        direction_length = float(np.linalg.norm(direction))
        if direction_length <= self._EPSILON:
            return LineFitMetrics(status='degenerate', point_count=point_count)
        direction /= direction_length

        projections = centered @ direction
        closest = centroid + projections[:, None] * direction
        distances = np.linalg.norm(points - closest, axis=1)
        span = float(np.max(projections) - np.min(projections))
        orthogonal_mse = float(np.mean(distances * distances))
        score = 1.0 - (orthogonal_mse / total_variance)
        score = max(0.0, min(1.0, float(score)))

        return LineFitMetrics(
            status='ok',
            point_count=point_count,
            score=score,
            mean_distance=float(np.mean(distances)),
            rms_distance=float(math.sqrt(orthogonal_mse)),
            max_distance=float(np.max(distances)),
            span=span,
        )

    def _sample_points_for_fit(self, xyz: np.ndarray, feature_id: int) -> np.ndarray:
        if self._max_points is None or len(xyz) <= self._max_points:
            return xyz

        self._sampled_feature_count += 1
        rng = np.random.default_rng(int(feature_id) & 0xFFFFFFFF)
        indices = rng.choice(len(xyz), size=int(self._max_points), replace=False)
        indices.sort()
        return xyz[indices]

    def _register_status(self, metrics: LineFitMetrics) -> LineFitMetrics:
        self._status_counts[metrics.status] = self._status_counts.get(metrics.status, 0) + 1
        return metrics

    @staticmethod
    def _copy_attributes(source_feature, target_feature):
        fields = source_feature.fields()
        for index in range(fields.count()):
            field_name = fields.at(index).name()
            target_feature.setAttribute(field_name, source_feature[field_name])

    @staticmethod
    def _warn(feedback, message: str):
        if hasattr(feedback, 'pushWarning'):
            feedback.pushWarning(message)
        elif hasattr(feedback, 'reportError'):
            feedback.reportError(message)
        else:
            feedback.pushInfo(message)
