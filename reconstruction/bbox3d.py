# -*- coding: utf-8 -*-
"""Reconstruct 3D bounding boxes from panorama 2D detections.

Design principles
-----------------
* Closer observations are more accurate. Every aggregation step is
  distance-weighted (~ 1/d^p): pair quality, ray-intersection center,
  size estimation, confidence, and the final unique-observation selection.
* The center is solved via weighted least-squares ray intersection
  (closed-form, numpy), which respects the joint geometry of all rays
  instead of per-axis median of pair midpoints.
* Box size is computed against the converged center using the k nearest
  observations. Width/depth come from perpendicular world-extent of each
  view, height from intersecting top/bottom rays with the vertical line
  through the converged XY center -- this removes the distance
  amplification that plagues angular-width * d formulas.
* Pair-building uses spatial camera distance as the primary filter; the
  sequence-index delta stays as a coarse performance bound.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import median

import numpy as np

from .camera_projection import (
    angles_to_panorama_pixel,
    angles_to_world_ray,
    pixel_to_angles,
    project_to_angles,
    read_camera_reference_rows,
)

__all__ = [
    'CameraReference',
    'ReconstructionOptions',
    'CocoImage',
    'BBoxObservation',
    'PairEstimate',
    'ReconstructedBox',
    'read_reference_csv',
    'load_coco_document',
    'project_to_angles',
    'angles_to_world_ray',
    'angles_to_panorama_pixel',
    'pixel_to_angles',
    'build_observations_from_coco',
    'reconstruct_boxes_from_files',
    'reconstruct_boxes_from_coco',
    'triangulate_observations',
    'closest_points_between_rays',
]


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CameraReference:
    file_name: str
    roll: float
    pitch: float
    heading: float
    projected_x: float
    projected_y: float
    projected_z: float

    def distance_xy(self, other: "CameraReference") -> float:
        dx = self.projected_x - other.projected_x
        dy = self.projected_y - other.projected_y
        return math.sqrt(dx * dx + dy * dy)


@dataclass(frozen=True)
class ReconstructionOptions:
    min_observations: int = 5
    min_baseline: float = 0.5
    max_camera_distance: float = 35.0
    min_triangulation_angle_degrees: float = 1.0
    max_ray_gap: float = 3.0
    min_object_distance: float = 0.1
    max_object_distance: float = 150.0
    cluster_distance: float = 2.0
    reprojection_tolerance_pixels: float = 80.0
    default_box_size: float = 1.0
    min_box_size: float = 0.1
    max_box_size: float = 50.0
    min_result_height: float = 0.0
    max_result_height: float = 30.0
    min_result_diameter: float = 0.0
    max_result_diameter: float = 8.0
    max_pair_index_delta: int = 45
    min_projection_iou: float = 0.1
    duplicate_box_distance: float = 1.0
    duplicate_observation_ratio: float = 0.8
    seed_grid_size: float = 1.0
    # Distance weighting controls
    distance_weight_exponent: float = 2.0
    distance_weight_floor: float = 1.0
    nearest_k_refit: int = 10
    nearest_k_size: int = 6
    refine_iterations: int = 5
    center_convergence: float = 0.02
    # Cross-object false-triangulation guard: maximum allowed gap in sequence
    # indices within the final track.  Cross-object pairs produce two disjoint
    # camera groups with a large gap between them; genuine observations of one
    # object form a contiguous (or nearly contiguous) stretch.  Set to 0 to
    # disable.
    max_track_sequence_gap: int = 20


@dataclass(frozen=True)
class CocoImage:
    image_id: int
    file_name: str
    width: int
    height: int

    @property
    def stem(self) -> str:
        return _normalize_file_stem(self.file_name)


@dataclass(frozen=True)
class BBoxObservation:
    annotation_id: int
    image_id: int
    image_name: str
    category_id: int
    category_name: str
    bbox: tuple[float, float, float, float]
    image_width: int
    image_height: int
    camera: CameraReference
    sequence_index: int
    center_angles: tuple[float, float]
    ray_origin: tuple[float, float, float]
    ray_direction: tuple[float, float, float]
    angular_width: float
    angular_height: float
    azimuth_offset: float = 0.0


@dataclass(frozen=True)
class PairEstimate:
    center: tuple[float, float, float]
    ray_gap: float
    triangulation_angle_degrees: float
    reprojection_error: float
    observation_ids: frozenset[int]
    observations: tuple[BBoxObservation, BBoxObservation]
    quality: float = 0.0


@dataclass(frozen=True)
class ReconstructedBox:
    object_id: int
    category_id: int
    category_name: str
    center_x: float
    center_y: float
    center_z: float
    min_x: float
    min_y: float
    min_z: float
    max_x: float
    max_y: float
    max_z: float
    width: float
    depth: float
    height: float
    observation_count: int
    reprojection_error: float
    confidence: float
    observation_ids: frozenset[int] = frozenset()
    support_pair_count: int = 0
    support_quality: float = 0.0

    @property
    def diameter(self) -> float:
        return max(self.width, self.depth)


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------


def read_reference_csv(csv_path: str) -> list[CameraReference]:
    """Read camera references from the shared tab-separated reference.csv."""
    return [CameraReference(**row) for row in read_camera_reference_rows(csv_path)]


def load_coco_document(path: str):
    with open(path, 'r', encoding='utf-8') as handle:
        return json.load(handle)


# Panorama projection lives in reconstruction.camera_projection and is
# re-exported above for backwards compatibility.


# ---------------------------------------------------------------------------
# Observation building
# ---------------------------------------------------------------------------


def build_observations_from_coco(
    coco,
    references: list[CameraReference],
    azimuth_offset: float = 0.0,
) -> list[BBoxObservation]:
    images = {
        int(image.get('id')): CocoImage(
            image_id=int(image.get('id')),
            file_name=str(image.get('file_name', '')),
            width=int(image.get('width', 0)),
            height=int(image.get('height', 0)),
        )
        for image in coco.get('images', [])
        if image.get('id') is not None
    }
    categories = {
        int(category.get('id')): str(category.get('name', category.get('id')))
        for category in coco.get('categories', [])
        if category.get('id') is not None
    }
    reference_by_stem = {
        _normalize_file_stem(reference.file_name): (index, reference)
        for index, reference in enumerate(references)
    }

    observations: list[BBoxObservation] = []
    for annotation in coco.get('annotations', []):
        image = images.get(int(annotation.get('image_id', -1)))
        if image is None or image.width <= 0 or image.height <= 0:
            continue
        reference_entry = reference_by_stem.get(image.stem)
        if reference_entry is None:
            continue
        bbox = annotation.get('bbox') or []
        if len(bbox) < 4:
            continue
        x_value, y_value, width, height = [float(value) for value in bbox[:4]]
        if width <= 0.0 or height <= 0.0:
            continue
        sequence_index, camera = reference_entry
        category_id = int(annotation.get('category_id', 0))
        center_x = x_value + width / 2.0
        center_y = y_value + height / 2.0
        center_angles = pixel_to_angles(center_x, center_y, image.width, image.height)
        ray_angles = (center_angles[0] + float(azimuth_offset), center_angles[1])
        origin, direction = angles_to_world_ray(camera, ray_angles[0], ray_angles[1])
        left_azimuth, _ = pixel_to_angles(x_value, center_y, image.width, image.height)
        right_azimuth, _ = pixel_to_angles(x_value + width, center_y, image.width, image.height)
        _, top_elevation = pixel_to_angles(center_x, y_value, image.width, image.height)
        _, bottom_elevation = pixel_to_angles(center_x, y_value + height, image.width, image.height)
        observations.append(
            BBoxObservation(
                annotation_id=int(annotation.get('id', len(observations) + 1)),
                image_id=image.image_id,
                image_name=image.file_name,
                category_id=category_id,
                category_name=categories.get(category_id, str(category_id)),
                bbox=(x_value, y_value, width, height),
                image_width=image.width,
                image_height=image.height,
                camera=camera,
                sequence_index=sequence_index,
                center_angles=ray_angles,
                ray_origin=origin,
                ray_direction=direction,
                angular_width=abs(_angle_delta(right_azimuth, left_azimuth)),
                angular_height=abs(top_elevation - bottom_elevation),
                azimuth_offset=float(azimuth_offset),
            )
        )
    return observations


# ---------------------------------------------------------------------------
# Top-level entry points
# ---------------------------------------------------------------------------


def reconstruct_boxes_from_files(
    coco_path: str,
    reference_csv_path: str,
    options: ReconstructionOptions | None = None,
):
    return reconstruct_boxes_from_coco(
        load_coco_document(coco_path),
        read_reference_csv(reference_csv_path),
        options or ReconstructionOptions(),
    )


def reconstruct_boxes_from_coco(
    coco,
    references: list[CameraReference],
    options: ReconstructionOptions | None = None,
):
    options = options or ReconstructionOptions()
    observations = build_observations_from_coco(coco, references)
    boxes = _reconstruct_boxes_from_observations(observations, options)
    if boxes:
        return boxes

    # Heading-sign fallback: some panorama exporters store heading 180 deg off.
    opposite_observations = build_observations_from_coco(coco, references, azimuth_offset=math.pi)
    return _reconstruct_boxes_from_observations(opposite_observations, options)


def _reconstruct_boxes_from_observations(
    observations: list[BBoxObservation],
    options: ReconstructionOptions,
) -> list[ReconstructedBox]:
    if not observations:
        return []
    estimates = _build_pair_estimates(observations, options)
    candidates = _build_seed_hypotheses(observations, estimates, options)
    candidates = _merge_duplicate_hypotheses(candidates, options)
    return _select_unique_observation_boxes(candidates)


# ---------------------------------------------------------------------------
# Pair triangulation
# ---------------------------------------------------------------------------


def triangulate_observations(
    first: BBoxObservation,
    second: BBoxObservation,
    options: ReconstructionOptions | None = None,
):
    options = options or ReconstructionOptions()
    if first.category_id != second.category_id:
        return None
    baseline = first.camera.distance_xy(second.camera)
    if baseline < options.min_baseline or baseline > options.max_camera_distance:
        return None
    closest = closest_points_between_rays(
        first.ray_origin,
        first.ray_direction,
        second.ray_origin,
        second.ray_direction,
    )
    if closest is None:
        return None
    point_a, point_b, distance_a, distance_b = closest
    if distance_a < options.min_object_distance or distance_b < options.min_object_distance:
        return None
    if distance_a > options.max_object_distance or distance_b > options.max_object_distance:
        return None
    center = _midpoint(point_a, point_b)
    ray_gap = _distance(point_a, point_b)
    if ray_gap > options.max_ray_gap:
        return None
    angle = _ray_angle_degrees(first.ray_direction, second.ray_direction)
    if angle < options.min_triangulation_angle_degrees:
        return None
    if not _pair_reprojection_passes(center, first, options):
        return None
    if not _pair_reprojection_passes(center, second, options):
        return None
    reprojection_error = max(
        _reprojection_error_to_box(center, first),
        _reprojection_error_to_box(center, second),
    )

    quality = _pair_quality_score(
        parallax_degrees=angle,
        baseline=baseline,
        distances=(distance_a, distance_b),
        reprojection_error=reprojection_error,
        options=options,
    )
    return PairEstimate(
        center=center,
        ray_gap=ray_gap,
        triangulation_angle_degrees=angle,
        reprojection_error=reprojection_error,
        observation_ids=frozenset((first.annotation_id, second.annotation_id)),
        observations=(first, second),
        quality=quality,
    )


def closest_points_between_rays(origin_a, direction_a, origin_b, direction_b):
    d1 = _normalize(direction_a)
    d2 = _normalize(direction_b)
    w0 = _sub(origin_a, origin_b)
    a = _dot(d1, d1)
    b = _dot(d1, d2)
    c = _dot(d2, d2)
    d = _dot(d1, w0)
    e = _dot(d2, w0)
    denominator = a * c - b * b
    if abs(denominator) < 1e-10:
        return None
    t = (b * e - c * d) / denominator
    u = (a * e - b * d) / denominator
    if t <= 0.0 or u <= 0.0:
        return None
    point_a = _add(origin_a, _mul(d1, t))
    point_b = _add(origin_b, _mul(d2, u))
    return point_a, point_b, t, u


def distance_point_to_ray(point, origin, direction):
    direction = _normalize(direction)
    relative = _sub(point, origin)
    distance_along = _dot(relative, direction)
    closest = _add(origin, _mul(direction, distance_along))
    return _distance(point, closest)


def _pair_quality_score(
    parallax_degrees: float,
    baseline: float,
    distances: tuple[float, float],
    reprojection_error: float,
    options: ReconstructionOptions,
) -> float:
    """Geometric quality of this pair for seed sorting.

    Rewards large parallax angle, good baseline-to-distance ratio, and low
    reprojection error. Does NOT include a distance term -- distance weighting
    belongs only in the aggregation step, not here. Including it here rewards
    near-camera false-positive triangulations over geometrically sound ones."""
    d_max = max(float(distances[0]), float(distances[1]), 0.1)
    parallax_rad = math.radians(max(parallax_degrees, 0.0))
    baseline_ratio = min(1.0, baseline / d_max)
    repro_term = 1.0 / (1.0 + max(0.0, reprojection_error) / 20.0)
    return float(parallax_rad * baseline_ratio * repro_term)


def _build_pair_estimates(observations, options: ReconstructionOptions):
    estimates: list[PairEstimate] = []
    by_category: dict[int, list[BBoxObservation]] = {}
    for observation in observations:
        by_category.setdefault(observation.category_id, []).append(observation)

    max_index_delta = max(1, int(options.max_pair_index_delta))
    max_camera_distance = float(options.max_camera_distance)

    for cat_observations in by_category.values():
        ordered = sorted(cat_observations, key=lambda obs: (obs.sequence_index, obs.annotation_id))
        for index, first in enumerate(ordered):
            for second in ordered[index + 1:]:
                if second.sequence_index - first.sequence_index > max_index_delta:
                    break
                if first.camera.distance_xy(second.camera) > max_camera_distance:
                    continue
                estimate = triangulate_observations(first, second, options)
                if estimate is None:
                    continue
                if _pair_size_consistent(estimate, options):
                    estimates.append(estimate)
    return estimates


def _pair_size_consistent(estimate: PairEstimate, options: ReconstructionOptions) -> bool:
    """Reject false cross-object pairs by checking implied physical size.

    When two cameras observe different objects and their rays accidentally
    intersect near the camera (short t), the bbox angular widths imply an
    absurdly small physical object at that distance. This filter rejects such
    pairs before they pollute seed generation.

    True pairs produce implied sizes consistent with min/max_box_size."""
    min_s = float(options.min_box_size)
    max_s = float(options.max_box_size)
    center = estimate.center
    for obs in estimate.observations:
        d = _distance(center, obs.ray_origin)
        if d < 1e-6:
            return False
        implied_w = 2.0 * d * math.tan(max(float(obs.angular_width), 1e-9) / 2.0)
        if implied_w < min_s or implied_w > max_s:
            return False
    return True


# ---------------------------------------------------------------------------
# Seed hypotheses & iterative refit
# ---------------------------------------------------------------------------


def _build_seed_hypotheses(
    observations: list[BBoxObservation],
    estimates: list[PairEstimate],
    options: ReconstructionOptions,
) -> list[ReconstructedBox]:
    observations_by_category: dict[int, list[BBoxObservation]] = {}
    for observation in observations:
        observations_by_category.setdefault(observation.category_id, []).append(observation)

    # Greedy: process seeds best-first and immediately mark observations as
    # claimed.  Skipping seeds whose founding pair is already fully covered
    # eliminates the O(seeds × pool) work for redundant near-duplicate seeds
    # that would otherwise dominate runtime on large datasets.
    used_ann_ids: set[int] = set()
    candidates: list[ReconstructedBox] = []

    for estimate in _deduplicate_seed_estimates(estimates, options):
        # Both founding observations already claimed by a previously-built box.
        if estimate.observation_ids <= used_ann_ids:
            continue

        category_id = estimate.observations[0].category_id
        full_pool = observations_by_category.get(category_id, [])

        # Narrow the pool to cameras physically reachable from the seed center.
        # This is the main performance win: reduces a global N-observation pool
        # to the ~K cameras that could plausibly see this object.
        local_pool = _filter_pool_by_camera_proximity(full_pool, estimate.center, options)

        box = _refine_box_from_seed(len(candidates) + 1, estimate, local_pool, options)
        if box is None:
            continue
        if not _passes_result_size_filters(box, options):
            continue
        if box.observation_count < max(1, int(options.min_observations)):
            continue

        candidates.append(box)
        used_ann_ids.update(box.observation_ids)
    return candidates


def _filter_pool_by_camera_proximity(
    pool: list[BBoxObservation],
    center: tuple[float, float, float],
    options: ReconstructionOptions,
) -> list[BBoxObservation]:
    """Return observations whose camera is within max_camera_distance (XY) of
    the seed center.  This is the tightest practical pre-filter for mobile-
    mapping data where cameras move along a road and objects are close to it.

    A 2× margin ensures that the forced (seed) observations are always
    included even when the triangulated center is somewhat off from the true
    object position."""
    cx = center[0]
    cy = center[1]
    max_d_sq = (float(options.max_camera_distance) * 2.0) ** 2
    return [
        obs for obs in pool
        if (obs.camera.projected_x - cx) ** 2 + (obs.camera.projected_y - cy) ** 2 <= max_d_sq
    ]


def _deduplicate_seed_estimates(
    estimates: list[PairEstimate],
    options: ReconstructionOptions,
) -> list[PairEstimate]:
    grid_size = max(0.01, float(options.seed_grid_size))
    buckets: dict[tuple[int, int, int, int], PairEstimate] = {}
    for estimate in estimates:
        key = (
            estimate.observations[0].category_id,
            int(round(estimate.center[0] / grid_size)),
            int(round(estimate.center[1] / grid_size)),
            int(round(estimate.center[2] / grid_size)),
        )
        current = buckets.get(key)
        if current is None or _seed_sort_key(estimate) < _seed_sort_key(current):
            buckets[key] = estimate
    return sorted(buckets.values(), key=_seed_sort_key)


def _seed_sort_key(estimate: PairEstimate):
    # Best quality first, then lowest reprojection error, then biggest parallax.
    return (
        -float(estimate.quality),
        float(estimate.reprojection_error),
        -float(estimate.triangulation_angle_degrees),
    )


def _refine_box_from_seed(
    object_id: int,
    seed_estimate: PairEstimate,
    pool: list[BBoxObservation],
    options: ReconstructionOptions,
) -> ReconstructedBox | None:
    """Iterative WLS refit: assign best observation per image, solve weighted
    ray intersection on the k nearest, repeat until the center stops moving.
    """
    if not pool:
        return None
    forced = {obs.image_id: obs for obs in seed_estimate.observations}
    center = seed_estimate.center

    selected: list[BBoxObservation] = []
    for _ in range(max(1, int(options.refine_iterations))):
        track = _assign_track_to_center(center, pool, forced, options)
        if len(track) < max(2, int(options.min_observations)):
            return None
        distances = [_distance(center, obs.ray_origin) for obs in track]
        weights = _distance_weights(distances, options)

        # k nearest used for the solve. The full track stays available for the
        # final size/height estimation so that we keep all matching evidence.
        order = sorted(range(len(track)), key=lambda i: distances[i])
        k = int(options.nearest_k_refit) if options.nearest_k_refit > 0 else len(track)
        k = max(2, min(k, len(track)))
        solver_indices = order[:k]

        new_center = _weighted_ray_intersection(
            [track[i].ray_origin for i in solver_indices],
            [track[i].ray_direction for i in solver_indices],
            [weights[i] for i in solver_indices],
        )
        if new_center is None:
            return None

        moved = _distance(new_center, center)
        center = new_center
        selected = track
        if moved < float(options.center_convergence):
            break

    if len(selected) < max(2, int(options.min_observations)):
        return None

    # Reject boxes whose observations come from two disjoint camera groups
    # (cross-object false triangulations).  True objects produce a contiguous
    # stretch of sequence indices; false centers draw from two clusters with
    # a large gap in between.
    max_gap_allowed = int(options.max_track_sequence_gap)
    if max_gap_allowed > 0 and _max_sequence_gap(selected) > max_gap_allowed:
        return None

    return _build_robust_box(object_id, center, selected, options)


def _assign_track_to_center(
    center: tuple[float, float, float],
    pool: list[BBoxObservation],
    forced_by_image: dict[int, BBoxObservation],
    options: ReconstructionOptions,
) -> list[BBoxObservation]:
    """Pick at most one observation per image: the one whose 2D bbox is
    closest to the projection of the current center. Forced (seed) entries
    are kept even if the score is borderline.

    The 3D distance check is intentionally first -- it is cheap and filters
    the majority of observations before the expensive project_to_angles call."""
    min_d = float(options.min_object_distance)
    max_d = float(options.max_object_distance)
    best_per_image: dict[int, tuple[float, BBoxObservation]] = {}
    for observation in pool:
        d = _distance(center, observation.ray_origin)
        if d < min_d or d > max_d:
            continue
        score = _point_to_observation_score(center, observation, options)
        if score == float('inf'):
            continue
        current = best_per_image.get(observation.image_id)
        if current is None or score < current[0]:
            best_per_image[observation.image_id] = (score, observation)

    for image_id, observation in forced_by_image.items():
        if image_id not in best_per_image:
            best_per_image[image_id] = (0.0, observation)
    return [entry[1] for entry in best_per_image.values()]


def _distance_weights(distances, options: ReconstructionOptions) -> list[float]:
    floor = max(float(options.distance_weight_floor), 1e-3)
    exponent = float(options.distance_weight_exponent)
    return [1.0 / (max(float(d), floor) ** exponent) for d in distances]


# ---------------------------------------------------------------------------
# Weighted least-squares 3D ray intersection
# ---------------------------------------------------------------------------


def _weighted_ray_intersection(origins, directions, weights):
    """Closed-form weighted LSQ intersection of N rays in 3D.

    Each ray contributes ``A_i = I - d_i d_i^T`` (orthogonal projection
    onto the plane perpendicular to its direction). The solution
    minimises ``sum_i w_i || A_i (x - o_i) ||^2``, which corresponds to
    the weighted sum of squared perpendicular distances from x to each
    ray. Solving ``(sum w_i A_i) x = sum w_i A_i o_i``.
    """
    if not origins:
        return None
    origins_array = np.asarray(origins, dtype=np.float64)
    directions_array = np.asarray(directions, dtype=np.float64)
    weights_array = np.asarray(weights, dtype=np.float64)

    norms = np.linalg.norm(directions_array, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    directions_unit = directions_array / safe_norms

    eye = np.eye(3, dtype=np.float64)
    # A_i = I - d_i d_i^T  for each ray, shape (N, 3, 3)
    outer = directions_unit[:, :, None] * directions_unit[:, None, :]
    a_i = eye - outer
    w = weights_array.reshape(-1, 1, 1)
    wa = w * a_i

    m = wa.sum(axis=0)
    # A_i @ o_i
    a_origin = np.einsum('nij,nj->ni', a_i, origins_array)
    b = (weights_array[:, None] * a_origin).sum(axis=0)

    try:
        x = np.linalg.solve(m + 1e-9 * eye, b)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(x)):
        return None
    return float(x[0]), float(x[1]), float(x[2])


# ---------------------------------------------------------------------------
# Robust box builder
# ---------------------------------------------------------------------------


def _build_robust_box(
    object_id: int,
    center: tuple[float, float, float],
    observations: list[BBoxObservation],
    options: ReconstructionOptions,
) -> ReconstructedBox | None:
    if not observations:
        return None
    cx, cy, cz = center

    distances = [_distance(center, obs.ray_origin) for obs in observations]
    weights = _distance_weights(distances, options)

    diameter = _estimate_perpendicular_extent(center, observations, distances, weights, options)
    diameter = _clamp(diameter, float(options.min_box_size), float(options.max_box_size))

    min_z, max_z = _estimate_height_extent(center, observations, weights, options)
    if min_z is None or max_z is None:
        # Fall back to a small symmetric height around the solved Z.
        min_z = cz - 0.5
        max_z = cz + 0.5
    if max_z <= min_z:
        max_z = min_z + float(options.min_box_size)
    height = _clamp(float(max_z - min_z), float(options.min_box_size), float(options.max_box_size))
    cz_final = (float(min_z) + float(max_z)) / 2.0

    # Reprojection error of the final center, weighted by distance.
    repro_errors = []
    repro_weights = []
    for obs, w in zip(observations, weights):
        err = _reprojection_error_to_box(center, obs)
        if math.isfinite(err):
            repro_errors.append(err)
            repro_weights.append(w)
    median_repro = _weighted_median(repro_errors, repro_weights) if repro_errors else 0.0

    support_quality = float(sum(weights))
    confidence = _confidence(
        observation_count=len(observations),
        reprojection_error=float(median_repro),
        support_quality=support_quality,
    )

    width = float(diameter)
    depth = float(diameter)
    return ReconstructedBox(
        object_id=object_id,
        category_id=observations[0].category_id,
        category_name=observations[0].category_name,
        center_x=float(cx),
        center_y=float(cy),
        center_z=float(cz_final),
        min_x=float(cx - width / 2.0),
        min_y=float(cy - depth / 2.0),
        min_z=float(min_z),
        max_x=float(cx + width / 2.0),
        max_y=float(cy + depth / 2.0),
        max_z=float(max_z),
        width=width,
        depth=depth,
        height=height,
        observation_count=len(observations),
        reprojection_error=float(median_repro),
        confidence=float(confidence),
        observation_ids=frozenset(obs.annotation_id for obs in observations),
        support_pair_count=0,
        support_quality=support_quality,
    )


def _estimate_perpendicular_extent(
    center: tuple[float, float, float],
    observations: list[BBoxObservation],
    distances: list[float],
    weights: list[float],
    options: ReconstructionOptions,
) -> float:
    """Diameter = robust upper-quantile of perpendicular world chord across the
    k nearest observations. For each view, the chord is the bbox-width angle
    fanned out at the camera-to-center distance in the XY plane (the cross-
    section of a vertical cylinder seen from a horizontal camera)."""
    cx, cy, _ = center
    if not observations:
        return float(options.default_box_size)

    origins = np.asarray([obs.ray_origin[:2] for obs in observations], dtype=np.float64)
    d_xy = np.hypot(cx - origins[:, 0], cy - origins[:, 1])
    angles = np.maximum(
        np.asarray([obs.angular_width for obs in observations], dtype=np.float64),
        1e-6,
    )
    weights_array = np.asarray(weights, dtype=np.float64)

    valid = d_xy >= 1e-6
    if not np.any(valid):
        return float(options.default_box_size)
    chords = 2.0 * d_xy[valid] * np.tan(angles[valid] / 2.0)
    chord_weights = weights_array[valid]

    k = int(options.nearest_k_size) if options.nearest_k_size > 0 else len(chords)
    if k < len(chords):
        keep = np.argsort(-chord_weights, kind='stable')[:k]
        chords = chords[keep]
        chord_weights = chord_weights[keep]
    return float(_weighted_quantile(list(chords), list(chord_weights), 0.6))


def _estimate_height_extent(
    center: tuple[float, float, float],
    observations: list[BBoxObservation],
    weights: list[float],
    options: ReconstructionOptions,
):
    """Top/bottom world-Z derived from intersecting the top and bottom rays
    of each observation's bbox with the vertical line through the converged
    XY center. This decouples the height estimate from the noisy
    angular_height * distance product."""
    cx, cy, _ = center
    top_values: list[float] = []
    bottom_values: list[float] = []
    z_weights: list[float] = []
    for obs, w in zip(observations, weights):
        top_elev = obs.center_angles[1] + obs.angular_height / 2.0
        bottom_elev = obs.center_angles[1] - obs.angular_height / 2.0
        az = obs.center_angles[0]
        _, top_dir = angles_to_world_ray(obs.camera, az, top_elev)
        _, bottom_dir = angles_to_world_ray(obs.camera, az, bottom_elev)
        top_z = _intersect_ray_with_vertical(obs.ray_origin, top_dir, (cx, cy))
        bottom_z = _intersect_ray_with_vertical(obs.ray_origin, bottom_dir, (cx, cy))
        if top_z is None or bottom_z is None:
            continue
        top_values.append(max(top_z, bottom_z))
        bottom_values.append(min(top_z, bottom_z))
        z_weights.append(w)
    if not top_values:
        return None, None
    max_z = _weighted_quantile(top_values, z_weights, 0.6)
    min_z = _weighted_quantile(bottom_values, z_weights, 0.4)
    return float(min_z), float(max_z)


def _intersect_ray_with_vertical(origin, direction, center_xy):
    """Closest point on the ray to the vertical line through ``center_xy``,
    expressed as a world Z value. Returns None for near-vertical rays or
    intersections behind the camera."""
    cx, cy = center_xy
    ox, oy, oz = origin
    dx, dy, dz = direction
    denom = dx * dx + dy * dy
    if denom < 1e-9:
        return None
    t = ((cx - ox) * dx + (cy - oy) * dy) / denom
    if t <= 0.0:
        return None
    return oz + t * dz


def _confidence(observation_count: int, reprojection_error: float, support_quality: float) -> float:
    count_score = min(1.0, observation_count / 5.0)
    reprojection_score = 1.0 / (1.0 + max(0.0, reprojection_error) / 100.0)
    quality_score = min(1.0, max(0.0, support_quality) / 2.0)
    return _clamp(count_score * 0.4 + reprojection_score * 0.35 + quality_score * 0.25, 0.0, 1.0)


def _passes_result_size_filters(box: ReconstructedBox, options: ReconstructionOptions) -> bool:
    if options.min_result_height > 0.0 and box.height < options.min_result_height:
        return False
    if options.max_result_height > 0.0 and box.height > options.max_result_height:
        return False
    if options.min_result_diameter > 0.0 and box.diameter < options.min_result_diameter:
        return False
    if options.max_result_diameter > 0.0 and box.diameter > options.max_result_diameter:
        return False
    return True


# ---------------------------------------------------------------------------
# Observation <-> box matching
# ---------------------------------------------------------------------------


def _point_to_observation_score(point, observation: BBoxObservation, options: ReconstructionOptions) -> float:
    """Lower = better. Combines outside-distance penalty and a normalised
    pull-to-bbox-center term. The pull term uses the inverse of bbox diagonal
    so that *small* bboxes (far cameras) pull more weakly than the original
    design -- consistent with the rest of the pipeline.

    Per-axis tolerance: azimuth (x) scales with bbox width only; elevation
    (y) scales with bbox height. This prevents tall narrow bboxes (poles)
    from inflating the azimuth tolerance via the elevation dimension, which
    otherwise allows cross-object false triangulations to survive because
    their false centers lie on the exact azimuth ray of each camera.

    The azimuth tolerance uses a small floor (not reprojection_tolerance_pixels
    which is designed for wide objects) so that narrow pole annotations
    enforce tight azimuth consistency."""
    projected = _project_point_to_observation_pixel(point, observation)
    if projected is None:
        return float('inf')
    pixel_x, pixel_y = projected
    min_x, min_y, width, height = observation.bbox
    max_x = min_x + width
    max_y = min_y + height
    base_tol = float(options.reprojection_tolerance_pixels)
    x_tol = max(5.0, width * 1.0)
    y_tol = max(base_tol, height * 0.75)
    dx = 0.0
    if pixel_x < min_x:
        dx = min_x - pixel_x
    elif pixel_x > max_x:
        dx = pixel_x - max_x
    dy = 0.0
    if pixel_y < min_y:
        dy = min_y - pixel_y
    elif pixel_y > max_y:
        dy = pixel_y - max_y
    if dx > x_tol or dy > y_tol:
        return float('inf')
    outside_distance = math.sqrt(dx * dx + dy * dy)
    center_x = min_x + width / 2.0
    center_y = min_y + height / 2.0
    diagonal = max(1.0, math.sqrt(width * width + height * height))
    pull = math.sqrt((pixel_x - center_x) ** 2 + (pixel_y - center_y) ** 2) / diagonal
    return outside_distance + pull


def _point_inside_observation_box(point, observation: BBoxObservation) -> bool:
    projected = _project_point_to_observation_pixel(point, observation)
    if projected is None:
        return False
    x_value, y_value = projected
    min_x, min_y, width, height = observation.bbox
    epsilon = 1e-6
    return (
        x_value >= min_x - epsilon
        and x_value <= min_x + width + epsilon
        and y_value >= min_y - epsilon
        and y_value <= min_y + height + epsilon
    )


def _observation_matches_box(
    box: ReconstructedBox,
    observation: BBoxObservation,
    options: ReconstructionOptions,
) -> bool:
    center = (box.center_x, box.center_y, box.center_z)
    if not _point_inside_observation_box(center, observation):
        return False
    projected_box = _project_reconstructed_box_to_observation(box, observation)
    if projected_box is None:
        return False
    return _projection_iou(projected_box, observation.bbox) >= options.min_projection_iou


def _project_reconstructed_box_to_observation(
    box: ReconstructedBox,
    observation: BBoxObservation,
) -> tuple[float, float, float, float] | None:
    pixels: list[tuple[float, float]] = []
    for corner in _reconstructed_box_corners(box):
        projected = _project_point_to_observation_pixel(corner, observation)
        if projected is None:
            continue
        pixels.append(projected)
    if len(pixels) < 2:
        return None
    xs = [pixel[0] for pixel in pixels]
    ys = [pixel[1] for pixel in pixels]
    min_x = max(0.0, min(xs))
    max_x = min(float(observation.image_width), max(xs))
    min_y = max(0.0, min(ys))
    max_y = min(float(observation.image_height), max(ys))
    if max_x <= min_x or max_y <= min_y:
        return None
    return min_x, min_y, max_x - min_x, max_y - min_y


def _projection_iou(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    first_x, first_y, first_w, first_h = first
    second_x, second_y, second_w, second_h = second
    first_max_x = first_x + first_w
    first_max_y = first_y + first_h
    second_max_x = second_x + second_w
    second_max_y = second_y + second_h
    inter_w = max(0.0, min(first_max_x, second_max_x) - max(first_x, second_x))
    inter_h = max(0.0, min(first_max_y, second_max_y) - max(first_y, second_y))
    intersection = inter_w * inter_h
    if intersection <= 0.0:
        return 0.0
    first_area = max(0.0, first_w) * max(0.0, first_h)
    second_area = max(0.0, second_w) * max(0.0, second_h)
    union = first_area + second_area - intersection
    if union <= 0.0:
        return 0.0
    return intersection / union


def _reconstructed_box_corners(box: ReconstructedBox):
    x0, y0, z0 = box.min_x, box.min_y, box.min_z
    x1, y1, z1 = box.max_x, box.max_y, box.max_z
    return (
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    )


def _pair_reprojection_passes(point, observation: BBoxObservation, options: ReconstructionOptions) -> bool:
    """Per-axis reprojection check for pair formation. Same per-axis
    tolerance as _point_to_observation_score."""
    projected = _project_point_to_observation_pixel(point, observation)
    if projected is None:
        return False
    x_value, y_value = projected
    min_x, min_y, width, height = observation.bbox
    max_x = min_x + width
    max_y = min_y + height
    base_tol = float(options.reprojection_tolerance_pixels)
    dx = max(0.0, min_x - x_value, x_value - max_x)
    dy = max(0.0, min_y - y_value, y_value - max_y)
    return dx <= max(5.0, width * 1.0) and dy <= max(base_tol, height * 0.75)


def _reprojection_error_to_box(point, observation: BBoxObservation):
    projected = _project_point_to_observation_pixel(point, observation)
    if projected is None:
        return float('inf')
    x_value, y_value = projected
    min_x, min_y, width, height = observation.bbox
    max_x = min_x + width
    max_y = min_y + height
    dx = 0.0
    if x_value < min_x:
        dx = min_x - x_value
    elif x_value > max_x:
        dx = x_value - max_x
    dy = 0.0
    if y_value < min_y:
        dy = min_y - y_value
    elif y_value > max_y:
        dy = y_value - max_y
    return math.sqrt(dx * dx + dy * dy)


def _project_point_to_observation_pixel(point, observation: BBoxObservation):
    angles = project_to_angles(point, observation.camera)
    if angles is None:
        return None
    return angles_to_panorama_pixel(
        angles[0] - float(observation.azimuth_offset),
        angles[1],
        observation.image_width,
        observation.image_height,
    )


# ---------------------------------------------------------------------------
# Duplicate merge & unique-observation selection
# ---------------------------------------------------------------------------


def _merge_duplicate_hypotheses(
    boxes: list[ReconstructedBox],
    options: ReconstructionOptions,
) -> list[ReconstructedBox]:
    ordered = sorted(boxes, key=_quality_sort_key)
    groups: list[list[ReconstructedBox]] = []
    for box in ordered:
        matched_group = None
        for group in groups:
            representative = _best_duplicate_representative(0, group)
            if _boxes_are_duplicate_tracks(representative, box, options):
                matched_group = group
                break
        if matched_group is None:
            groups.append([box])
        else:
            matched_group.append(box)
    return [
        _best_duplicate_representative(index, group)
        for index, group in enumerate(groups, start=1)
    ]


def _best_duplicate_representative(object_id: int, boxes: list[ReconstructedBox]) -> ReconstructedBox:
    best = sorted(boxes, key=_quality_sort_key)[0]
    return replace(best, object_id=object_id)


def _boxes_are_duplicate_tracks(
    first: ReconstructedBox,
    second: ReconstructedBox,
    options: ReconstructionOptions,
) -> bool:
    if first.category_id != second.category_id:
        return False
    dx = first.center_x - second.center_x
    dy = first.center_y - second.center_y
    dz = first.center_z - second.center_z
    if math.sqrt(dx * dx + dy * dy + dz * dz) > max(0.0, float(options.duplicate_box_distance)):
        return False
    first_ids = set(first.observation_ids)
    second_ids = set(second.observation_ids)
    denominator = max(1, max(len(first_ids), len(second_ids)))
    return len(first_ids & second_ids) / float(denominator) >= max(0.0, min(1.0, float(options.duplicate_observation_ratio)))


def _select_unique_observation_boxes(
    boxes: list[ReconstructedBox],
    options: ReconstructionOptions | None = None,
) -> list[ReconstructedBox]:
    ordered = sorted(boxes, key=_quality_sort_key)
    used_observation_ids: set[int] = set()
    selected: list[ReconstructedBox] = []
    for box in ordered:
        observation_ids = set(box.observation_ids)
        if not observation_ids:
            continue
        if used_observation_ids & observation_ids:
            continue
        selected.append(box)
        used_observation_ids.update(observation_ids)

    return [
        replace(box, object_id=index)
        for index, box in enumerate(selected, start=1)
    ]


def _quality_sort_key(box: ReconstructedBox):
    """Higher support_quality + observation_count + support_pair_count win.
    Falls back to lowest reprojection error and confidence."""
    return (
        -float(box.support_quality),
        -int(box.observation_count),
        -int(box.support_pair_count),
        float(box.reprojection_error),
        -float(box.confidence),
        int(box.object_id),
    )


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _normalize_file_stem(file_name: str) -> str:
    text = str(file_name or '').strip().replace('\\', '/')
    stem = Path(os.path.basename(text)).stem.lower()
    panorama_match = re.search(r'pano_\d+_\d+', stem)
    if panorama_match is not None:
        return panorama_match.group(0)
    return stem


def _angle_delta(a: float, b: float) -> float:
    return math.atan2(math.sin(a - b), math.cos(a - b))


def _normalize(vector):
    length = math.sqrt(_dot(vector, vector))
    if length <= 1e-12:
        return (0.0, 0.0, 0.0)
    return (float(vector[0]) / length, float(vector[1]) / length, float(vector[2]) / length)


def _dot(a, b):
    return float(a[0]) * float(b[0]) + float(a[1]) * float(b[1]) + float(a[2]) * float(b[2])


def _sub(a, b):
    return (float(a[0]) - float(b[0]), float(a[1]) - float(b[1]), float(a[2]) - float(b[2]))


def _add(a, b):
    return (float(a[0]) + float(b[0]), float(a[1]) + float(b[1]), float(a[2]) + float(b[2]))


def _mul(a, scalar: float):
    return (float(a[0]) * scalar, float(a[1]) * scalar, float(a[2]) * scalar)


def _midpoint(a, b):
    return (
        (float(a[0]) + float(b[0])) / 2.0,
        (float(a[1]) + float(b[1])) / 2.0,
        (float(a[2]) + float(b[2])) / 2.0,
    )


def _distance(a, b) -> float:
    dx = float(a[0]) - float(b[0])
    dy = float(a[1]) - float(b[1])
    dz = float(a[2]) - float(b[2])
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _ray_angle_degrees(first, second) -> float:
    dot = _clamp(abs(_dot(_normalize(first), _normalize(second))), -1.0, 1.0)
    return math.degrees(math.acos(dot))


def _safe_median(values, default):
    values = [float(value) for value in values if math.isfinite(float(value))]
    if not values:
        return float(default)
    return float(median(values))


def _weighted_median(values, weights):
    return _weighted_quantile(values, weights, 0.5)


def _weighted_quantile(values, weights, quantile: float) -> float:
    pairs = [
        (float(v), float(w))
        for v, w in zip(values, weights)
        if math.isfinite(float(v)) and float(w) > 0.0 and math.isfinite(float(w))
    ]
    if not pairs:
        return 0.0
    pairs.sort(key=lambda p: p[0])
    total_weight = sum(weight for _, weight in pairs)
    if total_weight <= 0.0:
        return float(pairs[len(pairs) // 2][0])
    target = quantile * total_weight
    cumulative = 0.0
    for value, weight in pairs:
        cumulative += weight
        if cumulative >= target:
            return float(value)
    return float(pairs[-1][0])


def _max_sequence_gap(observations: list[BBoxObservation]) -> int:
    """Largest gap between consecutive sequence indices in the track.

    A small gap (≤ a few frames) is normal (occlusion, missed annotations).
    A large gap indicates two disjoint camera groups, which is the signature
    of cross-object false triangulations in mobile-mapping data."""
    indices = sorted(obs.sequence_index for obs in observations)
    if len(indices) < 2:
        return 0
    return max(indices[i + 1] - indices[i] for i in range(len(indices) - 1))


def _clamp(value: float, min_value: float, max_value: float) -> float:
    return max(float(min_value), min(float(max_value), float(value)))
