# -*- coding: utf-8 -*-
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class BoundsPoint:
    x: float
    y: float
    z: float


@dataclass(frozen=True)
class BoundsBox:
    min: BoundsPoint
    max: BoundsPoint


@dataclass(frozen=True)
class BoundsObject:
    box: BoundsBox


@dataclass(frozen=True)
class ObjectVolumeWorkItem:
    feature_id: int
    volume: object
    export_object: BoundsObject


@dataclass(frozen=True)
class CylinderVolume:
    start: np.ndarray
    end: np.ndarray
    radius: float
    bounds: tuple[np.ndarray, np.ndarray]
    fallback_z_min: float
    fallback_z_max: float

    _EPSILON = 1e-9

    def mask_points(self, xyz: np.ndarray) -> np.ndarray:
        if xyz.size == 0:
            return np.zeros(len(xyz), dtype=bool)

        axis = self.end - self.start
        axis_length_sq = float(np.dot(axis, axis))
        radius_sq = float(self.radius * self.radius)

        if axis_length_sq <= self._EPSILON:
            z_mask = (
                (xyz[:, 2] >= self.fallback_z_min - self._EPSILON)
                & (xyz[:, 2] <= self.fallback_z_max + self._EPSILON)
            )
            if not np.any(z_mask):
                return z_mask

            deltas_xy = xyz[:, :2] - self.start[:2]
            radial_sq = np.sum(deltas_xy * deltas_xy, axis=1)
            return z_mask & (radial_sq <= radius_sq + self._EPSILON)

        rel = xyz - self.start
        t = rel @ axis / axis_length_sq
        segment_mask = (t >= -self._EPSILON) & (t <= 1.0 + self._EPSILON)
        if not np.any(segment_mask):
            return segment_mask

        closest = self.start + t[:, None] * axis
        deltas = xyz - closest
        radial_sq = np.sum(deltas * deltas, axis=1)
        return segment_mask & (radial_sq <= radius_sq + self._EPSILON)

    def filter_points(self, xyz: np.ndarray) -> np.ndarray:
        return xyz[self.mask_points(xyz)]


@dataclass(frozen=True)
class PolygonPrismVolume:
    polygons: tuple[tuple[np.ndarray, tuple[np.ndarray, ...]], ...]
    bounds: tuple[np.ndarray, np.ndarray]
    min_z: float
    max_z: float

    _EPSILON = 1e-9

    def mask_points(self, xyz: np.ndarray) -> np.ndarray:
        if xyz.size == 0:
            return np.zeros(len(xyz), dtype=bool)

        z_mask = (
            (xyz[:, 2] >= self.min_z - self._EPSILON)
            & (xyz[:, 2] <= self.max_z + self._EPSILON)
        )
        if not np.any(z_mask):
            return z_mask

        candidate_indices = np.flatnonzero(z_mask)
        candidate_xy = xyz[candidate_indices, :2]
        inside = np.zeros(len(candidate_xy), dtype=bool)
        for outer_ring, hole_rings in self.polygons:
            polygon_mask = self._points_in_ring(candidate_xy, outer_ring)
            if not np.any(polygon_mask):
                continue
            for hole_ring in hole_rings:
                polygon_mask &= ~self._points_in_ring(candidate_xy, hole_ring)
            inside |= polygon_mask

        mask = np.zeros(len(xyz), dtype=bool)
        mask[candidate_indices] = inside
        return mask

    def filter_points(self, xyz: np.ndarray) -> np.ndarray:
        return xyz[self.mask_points(xyz)]

    @classmethod
    def _points_in_ring(cls, xy: np.ndarray, ring: np.ndarray) -> np.ndarray:
        if len(ring) < 4:
            return np.zeros(len(xy), dtype=bool)

        x = xy[:, 0][:, None]
        y = xy[:, 1][:, None]
        x1 = ring[:-1, 0][None, :]
        y1 = ring[:-1, 1][None, :]
        x2 = ring[1:, 0][None, :]
        y2 = ring[1:, 1][None, :]

        with np.errstate(divide='ignore', invalid='ignore'):
            intersections = ((y1 > y) != (y2 > y)) & (
                x <= (((x2 - x1) * (y - y1)) / ((y2 - y1) + cls._EPSILON)) + x1
            )

        inside = (
            np.bitwise_xor.reduce(intersections, axis=1)
            if intersections.shape[1]
            else np.zeros(len(xy), dtype=bool)
        )
        return inside | cls._points_on_segments(xy, ring)

    @classmethod
    def _points_on_segments(cls, xy: np.ndarray, ring: np.ndarray) -> np.ndarray:
        if len(ring) < 4:
            return np.zeros(len(xy), dtype=bool)

        seg_start = ring[:-1]
        seg_end = ring[1:]
        seg = seg_end - seg_start
        seg_len_sq = np.sum(seg * seg, axis=1)
        seg_len_sq = np.where(seg_len_sq <= cls._EPSILON, 1.0, seg_len_sq)

        rel = xy[:, None, :] - seg_start[None, :, :]
        cross = np.abs(seg[None, :, 0] * rel[:, :, 1] - seg[None, :, 1] * rel[:, :, 0])
        dot = np.sum(rel * seg[None, :, :], axis=2)
        on_segment = (
            (cross <= cls._EPSILON)
            & (dot >= -cls._EPSILON)
            & (dot <= seg_len_sq[None, :] + cls._EPSILON)
        )
        return np.any(on_segment, axis=1)


def build_object_volume(feature, geometry):
    cylinder = _build_cylinder_volume(feature)
    if cylinder is not None:
        return cylinder

    min_z, max_z = _feature_z_range(feature, geometry)
    polygons = _extract_polygons(geometry)
    if not polygons:
        return None

    bbox = _geometry_bbox(geometry)
    if bbox is None:
        return None

    try:
        bounds = (
            np.array([_bbox_min_x(bbox), _bbox_min_y(bbox), min_z], dtype=np.float64),
            np.array([_bbox_max_x(bbox), _bbox_max_y(bbox), max_z], dtype=np.float64),
        )
    except ValueError:
        return None

    return PolygonPrismVolume(
        polygons=polygons,
        bounds=bounds,
        min_z=float(min_z),
        max_z=float(max_z),
    )


def build_volume_work_item(feature_id: int, volume) -> ObjectVolumeWorkItem:
    mins, maxs = volume.bounds
    return ObjectVolumeWorkItem(
        feature_id=int(feature_id),
        volume=volume,
        export_object=BoundsObject(
            box=BoundsBox(
                min=BoundsPoint(float(mins[0]), float(mins[1]), float(mins[2])),
                max=BoundsPoint(float(maxs[0]), float(maxs[1]), float(maxs[2])),
            )
        ),
    )


def _build_cylinder_volume(feature):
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
    min_z, max_z = min(start_z, end_z), max(start_z, end_z)
    bounds = (
        np.minimum(start, end) - float(radius) - CylinderVolume._EPSILON,
        np.maximum(start, end) + float(radius) + CylinderVolume._EPSILON,
    )
    return CylinderVolume(
        start=start,
        end=end,
        radius=float(radius),
        bounds=bounds,
        fallback_z_min=float(min_z),
        fallback_z_max=float(max_z),
    )


def _extract_polygons(geometry):
    polygons = _extract_geometry_polygons(geometry)
    if polygons:
        return polygons

    bbox = _geometry_bbox(geometry)
    if bbox is None:
        return ()

    try:
        ring = np.array(
            [
                [_bbox_min_x(bbox), _bbox_min_y(bbox)],
                [_bbox_max_x(bbox), _bbox_min_y(bbox)],
                [_bbox_max_x(bbox), _bbox_max_y(bbox)],
                [_bbox_min_x(bbox), _bbox_max_y(bbox)],
                [_bbox_min_x(bbox), _bbox_min_y(bbox)],
            ],
            dtype=np.float64,
        )
    except ValueError:
        return ()
    return ((ring, tuple()),)


def _extract_geometry_polygons(geometry):
    raw_polygons = []
    try:
        is_multipart = geometry.isMultipart()
    except Exception:
        is_multipart = False

    if is_multipart and hasattr(geometry, 'asMultiPolygon'):
        try:
            raw_polygons = geometry.asMultiPolygon() or []
        except Exception:
            raw_polygons = []
    elif hasattr(geometry, 'asPolygon'):
        try:
            polygon = geometry.asPolygon() or []
        except Exception:
            polygon = []
        if polygon:
            raw_polygons = [polygon]

    polygons = []
    for polygon in raw_polygons:
        if not polygon:
            continue
        outer_ring = _ring_to_array(polygon[0])
        if len(outer_ring) < 4:
            continue
        holes = tuple(
            hole_ring
            for hole_ring in (_ring_to_array(ring) for ring in polygon[1:])
            if len(hole_ring) >= 4
        )
        polygons.append((outer_ring, holes))
    return tuple(polygons)


def _ring_to_array(ring):
    coordinates = []
    for point in ring:
        x_value = _point_coord(point, 'x')
        y_value = _point_coord(point, 'y')
        if x_value is None or y_value is None:
            continue
        coordinates.append((x_value, y_value))

    if len(coordinates) < 3:
        return np.empty((0, 2), dtype=np.float64)

    array = np.asarray(coordinates, dtype=np.float64)
    if not np.allclose(array[0], array[-1], atol=PolygonPrismVolume._EPSILON):
        array = np.vstack((array, array[0]))
    return array


def _point_coord(point, axis_name: str):
    accessor = getattr(point, axis_name, None)
    if callable(accessor):
        try:
            return float(accessor())
        except Exception:
            return None
    if accessor is not None:
        try:
            return float(accessor)
        except Exception:
            return None
    return None


def _feature_z_range(feature, geometry):
    min_z = _attribute_float(feature, 'min_z')
    max_z = _attribute_float(feature, 'max_z')

    geometry_min_z = None
    geometry_max_z = None
    try:
        for vertex in geometry.vertices():
            z_value = _point_coord(vertex, 'z')
            if z_value is None or math.isnan(z_value):
                continue
            geometry_min_z = z_value if geometry_min_z is None else min(geometry_min_z, z_value)
            geometry_max_z = z_value if geometry_max_z is None else max(geometry_max_z, z_value)
    except Exception:
        pass

    if min_z is None:
        min_z = geometry_min_z if geometry_min_z is not None else 0.0
    if max_z is None:
        height = _attribute_float(feature, 'height')
        if height is not None:
            max_z = min_z + height
        elif geometry_max_z is not None:
            max_z = geometry_max_z
        else:
            max_z = min_z

    if max_z < min_z:
        max_z = min_z
    return float(min_z), float(max_z)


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


def _geometry_bbox(geometry):
    if geometry is None or not hasattr(geometry, 'boundingBox'):
        return None
    try:
        return geometry.boundingBox()
    except Exception:
        return None


def _bbox_min_x(bbox):
    return _call_or_attr(bbox, 'xMinimum', 'xmin', 'x_min')


def _bbox_max_x(bbox):
    return _call_or_attr(bbox, 'xMaximum', 'xmax', 'x_max')


def _bbox_min_y(bbox):
    return _call_or_attr(bbox, 'yMinimum', 'ymin', 'y_min')


def _bbox_max_y(bbox):
    return _call_or_attr(bbox, 'yMaximum', 'ymax', 'y_max')


def _call_or_attr(obj, *names):
    for name in names:
        value = getattr(obj, name, None)
        if callable(value):
            try:
                return float(value())
            except Exception:
                continue
        if value is not None:
            try:
                return float(value)
            except Exception:
                continue
    raise ValueError('Bounding-Box der Objektgeometrie konnte nicht gelesen werden.')
