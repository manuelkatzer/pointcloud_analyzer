# -*- coding: utf-8 -*-
from dataclasses import dataclass


@dataclass(frozen=True)
class VoxelMastOptions:
    """Options for the voxel-CNN mast detector.

    The grid geometry (extents, voxel size) must match the training of the
    ONNX model; the defaults correspond to voxel_classifier_2c_full from the
    voxel-mast-detection project (4 m x 4 m x 12 m at 0.125 m = 32x32x96).
    """

    model_path: str = ''
    probability_threshold: float = 0.5

    # Pass 1: classical high-recall proposal of vertical columns.
    cell_size: float = 0.5
    z_bin_size: float = 0.5
    min_occupied_bins: int = 6
    min_points: int = 30
    suppression_radius: float = 1.0

    # Pass 2: CNN input volume (must match the trained model).
    extent_s: float = 4.0
    extent_q: float = 4.0
    extent_z: float = 12.0
    voxel_size: float = 0.125

    batch_size: int = 64

    # Optional straight axis ((x1, y1), (x2, y2)) defining the s direction;
    # when None the principal axis of the point cloud is used.
    axis: tuple | None = None

    # Stream the LAZ file in chunks (three passes) instead of loading the
    # whole cloud into memory. Keeps memory flat for large files.
    streaming: bool = True

    # Suppress duplicate detections closer than this distance (m) - both
    # within one file (e.g. shaft + cantilever peaks of the same mast) and
    # across overlapping tiles of a multi-layer run. 0 disables.
    duplicate_distance: float = 1.5

    @property
    def grid_shape(self) -> tuple[int, int, int]:
        return (
            int(round(self.extent_s / self.voxel_size)),
            int(round(self.extent_q / self.voxel_size)),
            int(round(self.extent_z / self.voxel_size)),
        )
