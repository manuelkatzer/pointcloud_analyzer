# -*- coding: utf-8 -*-
"""Voxel-CNN mast detection: classical proposal + 3D-CNN classification.

Port of the inference pipeline from the voxel-mast-detection project
(AP60). Works in two modes with identical results:

* ``detect(xyz)``       - in-memory arrays (framework default)
* ``detect_file(path)`` - streaming over LAZ chunks; the cloud is never
  held in memory as a whole, only per-cell statistics and the candidate
  voxel grids. Memory stays flat regardless of file size.

Pipeline:

1. Pass 1a (stats): coarse 2D grid over world (x, y) collects per-cell
   point count and z range; vertical continuity is rotation invariant,
   so the proposal grid does not need the track axis.
2. Pass 1b (bitmask): z-bin occupancy anchored at the per-cell minimum
   (local ground) -> vertically continuous columns become candidates
   (non-maximum suppression + 3x3 center refinement).
3. Pass 2 (voxelize): a 4 m x 4 m x 12 m voxel grid (point counts) per
   candidate, oriented along the track axis (user supplied or principal
   direction of the cloud), log1p-normalized, classified by the ONNX
   3D-CNN (softmax over Hintergrund / Winkelmast / Gittermast).
4. Threshold on mast probability (1 - P(Hintergrund)).

Pure numpy except for the injected classifier; unit-testable without QGIS.
"""

import math
from dataclasses import dataclass

import numpy as np

from ...result import DetectionResult
from .voxel_mast_attributes import VoxelMastAttributes
from .voxel_mast_options import VoxelMastOptions

#: Class order of the trained model (training_summary_2c.json).
CLASS_NAMES = ('Hintergrund', 'Winkelmast', 'Gittermast')

_MAX_Z_BINS = 64


@dataclass(frozen=True)
class StraightAxis2D:
    """Straight reference line defining the local (s, q) frame."""

    start_x: float
    start_y: float
    direction_x: float
    direction_y: float

    @classmethod
    def from_points(cls, start, end) -> 'StraightAxis2D':
        dx = float(end[0]) - float(start[0])
        dy = float(end[1]) - float(start[1])
        length = math.hypot(dx, dy)
        if length <= 0.0:
            raise ValueError('Achse benötigt zwei verschiedene Punkte')
        return cls(float(start[0]), float(start[1]), dx / length, dy / length)

    def project(self, x, y):
        rel_x = np.asarray(x) - self.start_x
        rel_y = np.asarray(y) - self.start_y
        s = rel_x * self.direction_x + rel_y * self.direction_y
        q = self.direction_x * rel_y - self.direction_y * rel_x
        return s, q

    def to_world(self, s: float, q: float) -> tuple[float, float]:
        return (
            self.start_x + s * self.direction_x - q * self.direction_y,
            self.start_y + s * self.direction_y + q * self.direction_x,
        )


@dataclass
class VoxelCandidate:
    candidate_id: int
    x: float
    y: float
    ground_z: float
    top_z: float
    occupied_bins: int
    point_count: int
    diameter: float = 0.5


class _AxisEstimator:
    """Chunk-wise accumulation of XY moments for the principal direction."""

    def __init__(self):
        self.count = 0
        self.sum_x = 0.0
        self.sum_y = 0.0
        self.sum_xx = 0.0
        self.sum_yy = 0.0
        self.sum_xy = 0.0

    def update(self, x, y):
        # Subsample large chunks; the direction is insensitive to it.
        step = max(1, len(x) // 50_000)
        xs = np.asarray(x[::step], dtype=np.float64)
        ys = np.asarray(y[::step], dtype=np.float64)
        self.count += len(xs)
        self.sum_x += float(xs.sum())
        self.sum_y += float(ys.sum())
        self.sum_xx += float((xs * xs).sum())
        self.sum_yy += float((ys * ys).sum())
        self.sum_xy += float((xs * ys).sum())

    def axis(self) -> StraightAxis2D:
        if self.count < 2:
            return StraightAxis2D(0.0, 0.0, 1.0, 0.0)
        mean_x = self.sum_x / self.count
        mean_y = self.sum_y / self.count
        cov_xx = self.sum_xx / self.count - mean_x * mean_x
        cov_yy = self.sum_yy / self.count - mean_y * mean_y
        cov_xy = self.sum_xy / self.count - mean_x * mean_y
        trace = cov_xx + cov_yy
        determinant = cov_xx * cov_yy - cov_xy ** 2
        eigenvalue = trace / 2 + math.sqrt(max(0.0, trace ** 2 / 4 - determinant))
        if abs(cov_xy) > 1e-12:
            direction = (eigenvalue - cov_yy, cov_xy)
        elif cov_xx >= cov_yy:
            direction = (1.0, 0.0)
        else:
            direction = (0.0, 1.0)
        length = math.hypot(*direction)
        if length <= 0.0:
            return StraightAxis2D(mean_x, mean_y, 1.0, 0.0)
        return StraightAxis2D(mean_x, mean_y, direction[0] / length, direction[1] / length)


class _ProposalGrid:
    """Dense per-cell statistics over world (x, y) for the candidate proposal."""

    def __init__(self, bounds_xy, options: VoxelMastOptions):
        (self.min_x, self.min_y), (max_x, max_y) = bounds_xy
        cell = options.cell_size
        self.cell = cell
        self.options = options
        self.x_cells = max(1, int(math.ceil(max(max_x - self.min_x, cell) / cell)))
        self.y_cells = max(1, int(math.ceil(max(max_y - self.min_y, cell) / cell)))
        total = self.x_cells * self.y_cells
        self.min_z = np.full(total, np.inf, dtype=np.float64)
        self.max_z = np.full(total, -np.inf, dtype=np.float64)
        self.counts = np.zeros(total, dtype=np.int64)
        self.z_bits = np.zeros(total, dtype=np.uint64)

    def _flat_index(self, x, y):
        x_index = np.clip(((x - self.min_x) / self.cell).astype(np.int64), 0, self.x_cells - 1)
        y_index = np.clip(((y - self.min_y) / self.cell).astype(np.int64), 0, self.y_cells - 1)
        return x_index * self.y_cells + y_index

    def accumulate_stats(self, x, y, z):
        flat = self._flat_index(x, y)
        np.minimum.at(self.min_z, flat, z)
        np.maximum.at(self.max_z, flat, z)
        np.add.at(self.counts, flat, 1)

    def accumulate_bitmask(self, x, y, z):
        # z bins anchored at the per-cell minimum (local ground), so slopes
        # do not shift the bitmask. Requires the stats pass to be complete.
        flat = self._flat_index(x, y)
        height = z - self.min_z[flat]
        bin_index = np.clip(
            (height / self.options.z_bin_size).astype(np.int64), 0, _MAX_Z_BINS - 1,
        )
        np.bitwise_or.at(self.z_bits, flat, np.uint64(1) << bin_index.astype(np.uint64))

    def candidates(self) -> list[VoxelCandidate]:
        """Vertically continuous local peaks with NMS and 3x3 refinement."""
        options = self.options
        occupied = _popcount(self.z_bits)
        passing = (
            (occupied >= options.min_occupied_bins)
            & (self.counts >= options.min_points)
        )

        suppression_cells = max(1, int(round(options.suppression_radius / self.cell)))
        passing_flat = np.nonzero(passing)[0]
        order = passing_flat[np.lexsort((-self.counts[passing_flat], -occupied[passing_flat]))]
        accepted: list[tuple[int, int]] = []
        candidates: list[VoxelCandidate] = []
        for cell_flat in order:
            x_i, y_i = int(cell_flat // self.y_cells), int(cell_flat % self.y_cells)
            if any(
                abs(x_i - a_x) <= suppression_cells and abs(y_i - a_y) <= suppression_cells
                for a_x, a_y in accepted
            ):
                continue
            accepted.append((x_i, y_i))

            neighborhood = [
                (n_x, n_y)
                for n_x in range(max(0, x_i - 1), min(self.x_cells - 1, x_i + 1) + 1)
                for n_y in range(max(0, y_i - 1), min(self.y_cells - 1, y_i + 1) + 1)
                if self.counts[n_x * self.y_cells + n_y] > 0
            ]
            flat_cells = np.array([n_x * self.y_cells + n_y for n_x, n_y in neighborhood])
            weights = self.counts[flat_cells].astype(np.float64)
            x_center = float(np.average(
                [self.min_x + (n_x + 0.5) * self.cell for n_x, _ in neighborhood],
                weights=weights,
            ))
            y_center = float(np.average(
                [self.min_y + (n_y + 0.5) * self.cell for _, n_y in neighborhood],
                weights=weights,
            ))
            candidates.append(
                VoxelCandidate(
                    candidate_id=len(candidates) + 1,
                    x=x_center,
                    y=y_center,
                    ground_z=float(self.min_z[flat_cells].min()),
                    top_z=float(self.max_z[flat_cells].max()),
                    occupied_bins=int(occupied[cell_flat]),
                    point_count=int(self.counts[flat_cells].sum()),
                )
            )
        return candidates


class _CandidateVoxelizer:
    """Chunk-wise rasterization of one voxel grid per candidate (s/q frame)."""

    def __init__(self, axis: StraightAxis2D, candidates, options: VoxelMastOptions):
        self.axis = axis
        self.candidates = candidates
        self.options = options
        shape = options.grid_shape
        self.grids = [np.zeros(shape, dtype=np.uint16) for _ in candidates]
        self._radial_samples: list[list] = [[] for _ in candidates]

        candidate_s = []
        candidate_q = []
        for candidate in candidates:
            s, q = axis.project(np.array([candidate.x]), np.array([candidate.y]))
            candidate_s.append(float(s[0]))
            candidate_q.append(float(q[0]))
        self.candidate_s = candidate_s
        self.candidate_q = candidate_q

        # Coarse routing grid: each (s, q) cell points to the nearest
        # candidate whose window covers it (0 = no candidate).
        route_cell = options.voxel_size * 4
        self.route_cell = route_cell
        self.s_min = min(candidate_s) - options.extent_s
        self.q_min = min(candidate_q) - options.extent_q
        s_max = max(candidate_s) + options.extent_s
        q_max = max(candidate_q) + options.extent_q
        self.s_cells = max(1, int(math.ceil((s_max - self.s_min) / route_cell)))
        self.q_cells = max(1, int(math.ceil((q_max - self.q_min) / route_cell)))

        self.route = np.zeros(self.s_cells * self.q_cells, dtype=np.int32)
        route_distance = np.full(self.s_cells * self.q_cells, np.inf, dtype=np.float64)
        for index, (cand_s, cand_q) in enumerate(zip(candidate_s, candidate_q), start=1):
            s_lo = max(0, int((cand_s - options.extent_s / 2 - self.s_min) / route_cell))
            s_hi = min(self.s_cells - 1, int((cand_s + options.extent_s / 2 - self.s_min) / route_cell))
            q_lo = max(0, int((cand_q - options.extent_q / 2 - self.q_min) / route_cell))
            q_hi = min(self.q_cells - 1, int((cand_q + options.extent_q / 2 - self.q_min) / route_cell))
            for s_i in range(s_lo, s_hi + 1):
                for q_i in range(q_lo, q_hi + 1):
                    cell_s = self.s_min + (s_i + 0.5) * route_cell
                    cell_q = self.q_min + (q_i + 0.5) * route_cell
                    distance = math.hypot(cell_s - cand_s, cell_q - cand_q)
                    cell_flat = s_i * self.q_cells + q_i
                    if distance < route_distance[cell_flat]:
                        route_distance[cell_flat] = distance
                        self.route[cell_flat] = index

    def accumulate(self, x, y, z):
        options = self.options
        s, q = self.axis.project(x, y)
        inside = (
            (s >= self.s_min) & (s < self.s_min + self.s_cells * self.route_cell)
            & (q >= self.q_min) & (q < self.q_min + self.q_cells * self.route_cell)
        )
        if not inside.any():
            return
        s_in, q_in, z_in = s[inside], q[inside], np.asarray(z)[inside]
        point_flat = (
            ((s_in - self.s_min) / self.route_cell).astype(np.int64) * self.q_cells
            + ((q_in - self.q_min) / self.route_cell).astype(np.int64)
        )
        routed = self.route[point_flat]

        for index in np.unique(routed):
            if index <= 0:
                continue
            candidate = self.candidates[index - 1]
            mask = routed == index
            local_s = s_in[mask] - (self.candidate_s[index - 1] - options.extent_s / 2)
            local_q = q_in[mask] - (self.candidate_q[index - 1] - options.extent_q / 2)
            local_z = z_in[mask] - candidate.ground_z
            valid = (
                (local_s >= 0) & (local_s < options.extent_s)
                & (local_q >= 0) & (local_q < options.extent_q)
                & (local_z >= 0) & (local_z < options.extent_z)
            )
            if not valid.any():
                continue
            i = (local_s[valid] / options.voxel_size).astype(np.int64)
            j = (local_q[valid] / options.voxel_size).astype(np.int64)
            k = (local_z[valid] / options.voxel_size).astype(np.int64)
            np.add.at(self.grids[index - 1], (i, j, k), 1)

            radial = np.hypot(
                local_s[valid] - options.extent_s / 2.0,
                local_q[valid] - options.extent_q / 2.0,
            )
            structure = (local_z[valid] > 1.0) & (radial <= 1.25)
            if structure.any():
                self._radial_samples[index - 1].append(radial[structure])

    def finalize_diameters(self) -> None:
        """Radial 90th percentile of structure points near the column axis."""
        for candidate, samples in zip(self.candidates, self._radial_samples):
            if not samples:
                candidate.diameter = 0.5
                continue
            radial = np.concatenate(samples)
            diameter = 2.0 * float(np.percentile(radial, 90))
            candidate.diameter = float(min(max(diameter, 0.2), 2.5))


class VoxelMastDetector:
    """Two-stage mast detector (classical proposal + ONNX 3D-CNN)."""

    def __init__(self, options: VoxelMastOptions, classifier=None):
        self.options = options
        self._classifier = classifier
        self.last_run_stats: dict = {}
        # World centers already emitted by this detector instance. The
        # detection framework reuses one detector across all layers of a
        # run, so this suppresses re-detections in overlapping tiles.
        self._emitted_centers: list[tuple[float, float]] = []

    @property
    def wants_file_input(self) -> bool:
        """The detection framework streams the file instead of preloading it."""
        return bool(getattr(self.options, 'streaming', True))

    # ------------------------------------------------------------------
    # Entry points
    # ------------------------------------------------------------------

    def detect(self, xyz) -> list[DetectionResult]:
        """In-memory detection over a complete (N, 3) array."""
        xyz = np.asarray(xyz, dtype=np.float64)
        if len(xyz) == 0:
            return []
        x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        bounds_xy = (
            (float(x.min()), float(y.min())),
            (float(x.max()), float(y.max())),
        )
        return self._run(bounds_xy, lambda: iter(((x, y, z),)))

    def detect_file(self, file_path: str) -> list[DetectionResult]:
        """Streaming detection over LAZ chunks; never loads the full cloud."""
        from ....processing.framework.pointcloud_source import PointCloudSource

        bounds_xy = self._file_bounds_xy(file_path)

        def chunks():
            for chunk in PointCloudSource.iter_xyz_rgb_chunks(file_path):
                yield chunk.x, chunk.y, chunk.z

        return self._run(bounds_xy, chunks)

    # ------------------------------------------------------------------
    # Shared pipeline
    # ------------------------------------------------------------------

    def _run(self, bounds_xy, chunk_factory) -> list[DetectionResult]:
        options = self.options
        grid = _ProposalGrid(bounds_xy, options)
        axis_estimator = _AxisEstimator()

        total_points = 0
        for x, y, z in chunk_factory():
            total_points += len(x)
            grid.accumulate_stats(x, y, z)
            if options.axis is None:
                axis_estimator.update(x, y)
        if total_points == 0:
            self.last_run_stats = {'points': 0, 'candidates': 0, 'results': 0}
            return []

        for x, y, z in chunk_factory():
            grid.accumulate_bitmask(x, y, z)

        candidates = grid.candidates()
        self.last_run_stats = {'points': total_points, 'candidates': len(candidates)}
        if not candidates:
            self.last_run_stats['results'] = 0
            return []

        if options.axis is not None:
            axis = StraightAxis2D.from_points(*options.axis)
        else:
            axis = axis_estimator.axis()

        voxelizer = _CandidateVoxelizer(axis, candidates, options)
        for x, y, z in chunk_factory():
            voxelizer.accumulate(x, y, z)
        voxelizer.finalize_diameters()

        probabilities = self._classify(voxelizer.grids)
        self.last_run_stats['scored'] = len(probabilities)

        accepted = []
        for candidate, probs in zip(candidates, probabilities):
            mast_probability = float(1.0 - probs[0])
            if mast_probability >= options.probability_threshold:
                accepted.append((candidate, probs, mast_probability))

        deduplicated, suppressed = self._suppress_duplicates(accepted)
        self.last_run_stats['duplicates_suppressed'] = suppressed

        results: list[DetectionResult] = []
        for candidate, probs, mast_probability in deduplicated:
            class_index = int(np.argmax(probs[1:])) + 1
            self._emitted_centers.append((candidate.x, candidate.y))
            results.append(
                DetectionResult(
                    object_type='column',
                    object_id=len(results) + 1,
                    center_x=candidate.x,
                    center_y=candidate.y,
                    min_z=candidate.ground_z,
                    max_z=candidate.top_z,
                    bbox_width=candidate.diameter,
                    bbox_depth=candidate.diameter,
                    point_count=candidate.point_count,
                    point_indices=[],
                    attributes=VoxelMastAttributes(
                        probability=mast_probability,
                        p_winkelmast=float(probs[1]),
                        p_gittermast=float(probs[2]),
                        predicted_type=CLASS_NAMES[class_index],
                        diameter=candidate.diameter,
                        occupied_bins=candidate.occupied_bins,
                    ),
                )
            )
        self.last_run_stats['results'] = len(results)
        return results

    def _suppress_duplicates(self, accepted):
        """Greedy distance NMS: the higher mast probability wins.

        Checks both against detections kept in this call and against
        centers already emitted for earlier layers of the same run
        (overlapping tiles detect boundary masts twice).
        Returns (kept, suppressed_count).
        """
        distance = float(self.options.duplicate_distance)
        if distance <= 0.0 or not accepted:
            return accepted, 0

        kept = []
        suppressed = 0
        blocked = list(self._emitted_centers)
        for entry in sorted(accepted, key=lambda item: -item[2]):
            candidate = entry[0]
            if any(
                math.hypot(candidate.x - bx, candidate.y - by) < distance
                for bx, by in blocked
            ):
                suppressed += 1
                continue
            kept.append(entry)
            blocked.append((candidate.x, candidate.y))
        return kept, suppressed

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _file_bounds_xy(file_path: str):
        import laspy

        with laspy.open(file_path) as reader:
            header = reader.header
            return (
                (float(header.mins[0]), float(header.mins[1])),
                (float(header.maxs[0]), float(header.maxs[1])),
            )

    def _classify(self, grids) -> np.ndarray:
        classifier = self._resolve_classifier()
        batch_size = max(1, int(self.options.batch_size))
        probabilities = np.zeros((len(grids), len(CLASS_NAMES)), dtype=np.float32)
        for start in range(0, len(grids), batch_size):
            batch_grids = grids[start:start + batch_size]
            batch = np.log1p(
                np.stack(batch_grids).astype(np.float32)
            )[:, None, :, :, :]
            probabilities[start:start + len(batch_grids)] = (
                classifier.predict_probabilities(batch)
            )
        return probabilities

    def _resolve_classifier(self):
        if self._classifier is None:
            from ....classification.onnx_voxel_classifier import OnnxVoxelClassifier
            self._classifier = OnnxVoxelClassifier(self.options.model_path)
        return self._classifier


def _popcount(values: np.ndarray) -> np.ndarray:
    as_bytes = values.view(np.uint8).reshape(values.size, 8)
    return np.unpackbits(as_bytes, axis=1).sum(axis=1)
