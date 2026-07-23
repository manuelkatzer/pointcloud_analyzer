# -*- coding: utf-8 -*-
from dataclasses import dataclass

import numpy as np

from .naming import EXPORT_KIND_POINT_SUBSET, build_object_export_file_path


@dataclass(frozen=True)
class PointCloudBoxIndex:
    xyz: np.ndarray
    rgb: np.ndarray | None
    sorted_indices: np.ndarray
    sorted_x: np.ndarray

    @classmethod
    def build(cls, xyz, rgb=None):
        order = np.argsort(xyz[:, 0], kind='mergesort')
        return cls(
            xyz=xyz,
            rgb=rgb,
            sorted_indices=order,
            sorted_x=xyz[order, 0],
        )

    def subset_points_and_rgb(self, export_object):
        box = export_object.box
        start = int(np.searchsorted(self.sorted_x, box.min.x, side='left'))
        end = int(np.searchsorted(self.sorted_x, box.max.x, side='right'))
        if start >= end:
            empty_xyz = self.xyz[:0]
            empty_rgb = self.rgb[:0] if self.rgb is not None else None
            return empty_xyz, empty_rgb, None

        candidate_indices = self.sorted_indices[start:end]
        candidate_xyz = self.xyz[candidate_indices]
        mask = (
            (candidate_xyz[:, 1] >= box.min.y) & (candidate_xyz[:, 1] <= box.max.y)
            & (candidate_xyz[:, 2] >= box.min.z) & (candidate_xyz[:, 2] <= box.max.z)
        )
        subset_xyz = candidate_xyz[mask]
        subset_rgb = None
        if self.rgb is not None:
            subset_rgb = self.rgb[candidate_indices][mask]
        return subset_xyz, subset_rgb, None


def box_mask(xyz, export_object):
    box = export_object.box
    return (
        (xyz[:, 0] >= box.min.x) & (xyz[:, 0] <= box.max.x)
        & (xyz[:, 1] >= box.min.y) & (xyz[:, 1] <= box.max.y)
        & (xyz[:, 2] >= box.min.z) & (xyz[:, 2] <= box.max.z)
    )


def points_in_box(xyz, export_object):
    return xyz[box_mask(xyz, export_object)]


def subset_points_and_rgb(xyz, export_object, rgb=None):
    if isinstance(xyz, PointCloudBoxIndex):
        return xyz.subset_points_and_rgb(export_object)

    mask = box_mask(xyz, export_object)
    subset_xyz = xyz[mask]
    subset_rgb = rgb[mask] if rgb is not None else None
    return subset_xyz, subset_rgb, mask


def write_xyz_points(file_path: str, points):
    with open(file_path, 'w', encoding='utf-8') as handle:
        for x, y, z in points:
            handle.write(f'{float(x):.3f} {float(y):.3f} {float(z):.3f}\n')


def build_xyz_file_path(output_folder: str, export_object, pointcloud_name: str | None = None):
    return build_object_export_file_path(
        output_folder,
        export_object,
        EXPORT_KIND_POINT_SUBSET,
        'xyz',
        source_name=pointcloud_name,
    )
