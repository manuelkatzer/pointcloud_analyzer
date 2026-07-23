# -*- coding: utf-8 -*-
import numpy as np


class PointCloudGrid:
    """2D XY grid that bins point cloud points into cells.

    Uses a flat sorted index array with an offset table for fast,
    vectorized construction and O(1) cell lookups.
    Reusable by all grid-based detectors (Column, Line, etc.).
    """

    NEIGHBOR_OFFSETS = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    ]

    def __init__(self, xyz: np.ndarray, cell_size: float = 0.5):
        self.xyz = xyz
        self.cell_size = cell_size

        # Flat storage: _sorted_indices[_offsets[i]:_offsets[i+1]] = point indices for cell i
        self._sorted_indices: np.ndarray = np.empty(0, dtype=np.int64)
        self._offsets: np.ndarray = np.empty(0, dtype=np.int64)

        # Cell keys: _cell_keys_x[i], _cell_keys_y[i] = grid coords of cell i
        self._cell_keys_x: np.ndarray = np.empty(0, dtype=np.int64)
        self._cell_keys_y: np.ndarray = np.empty(0, dtype=np.int64)
        self._n_cells: int = 0

        # Cached keys list and lookup dict
        self._keys: list[tuple[int, int]] = []
        self._key_to_cell: dict[tuple[int, int], int] = {}

        # Pre-computed z values in cell-grouped order (avoids repeated fancy indexing)
        self._z_grouped: np.ndarray = np.empty(0, dtype=np.float64)

        # Lazy cache for z-sorted indices
        self._cell_z_sorted_cache: dict[int, np.ndarray] = {}

        self._build()

    def _build(self):
        """Bin all points into XY cells using a single argsort on a composite key."""
        n = len(self.xyz)
        if n == 0:
            self._n_cells = 0
            return

        scale = 1.0 / self.cell_size
        kx = np.floor(self.xyz[:, 0] * scale).astype(np.int64)
        ky = np.floor(self.xyz[:, 1] * scale).astype(np.int64)

        # Composite key: pack (kx, ky) into a single int64 for sorting.
        kx_min = int(kx.min())
        ky_min = int(ky.min())
        kx_shifted = kx - kx_min
        ky_shifted = ky - ky_min
        ky_range = int(ky_shifted.max()) + 1

        composite = kx_shifted * ky_range + ky_shifted
        order = np.argsort(composite, kind='quicksort')
        sorted_composite = composite[order]

        # Find cell boundaries
        boundaries = np.flatnonzero(np.diff(sorted_composite)) + 1
        offsets = np.empty(len(boundaries) + 2, dtype=np.int64)
        offsets[0] = 0
        offsets[1:-1] = boundaries
        offsets[-1] = n

        self._sorted_indices = order
        self._offsets = offsets
        self._n_cells = len(offsets) - 1

        # Pre-compute z values in cell-grouped order
        self._z_grouped = self.xyz[order, 2]

        # Extract unique cell keys
        first_indices = order[offsets[:-1]]
        self._cell_keys_x = kx[first_indices]
        self._cell_keys_y = ky[first_indices]

        # Build cached keys list and lookup dict
        self._keys = [
            (int(self._cell_keys_x[i]), int(self._cell_keys_y[i]))
            for i in range(self._n_cells)
        ]
        self._key_to_cell = {key: i for i, key in enumerate(self._keys)}

    @property
    def keys(self) -> list[tuple[int, int]]:
        return self._keys

    def get_cell_indices(self, key: tuple[int, int]) -> np.ndarray:
        """Return point indices for a given cell key."""
        cell_idx = self._key_to_cell.get(key)
        if cell_idx is None:
            return np.empty(0, dtype=np.int64)
        return self._sorted_indices[self._offsets[cell_idx]:self._offsets[cell_idx + 1]]

    def get_cell_index_array(self, key: tuple[int, int]) -> np.ndarray:
        """Return cached point indices as a numpy array for a given cell key."""
        return self.get_cell_indices(key)

    def get_cell_indices_sorted_by_z(self, key: tuple[int, int]) -> np.ndarray:
        """Return cached point indices sorted by ascending Z for a given cell key."""
        cell_idx = self._key_to_cell.get(key)
        if cell_idx is None:
            return np.empty(0, dtype=np.int64)

        cached = self._cell_z_sorted_cache.get(cell_idx)
        if cached is not None:
            return cached

        start = self._offsets[cell_idx]
        end = self._offsets[cell_idx + 1]
        index_array = self._sorted_indices[start:end]

        if len(index_array) == 0:
            self._cell_z_sorted_cache[cell_idx] = index_array
            return index_array

        z_order = np.argsort(self._z_grouped[start:end], kind='mergesort')
        sorted_indices = index_array[z_order]
        self._cell_z_sorted_cache[cell_idx] = sorted_indices
        return sorted_indices

    def get_cell_points(self, key: tuple[int, int]) -> np.ndarray:
        """Return xyz array for all points in a cell."""
        indices = self.get_cell_indices(key)
        if len(indices) == 0:
            return np.empty((0, 3))
        return self.xyz[indices]

    def get_neighbors(self, key: tuple[int, int]) -> list[tuple[int, int]]:
        """Return 8-connectivity neighbor keys (only those that exist in grid)."""
        kx, ky = key
        lookup = self._key_to_cell
        return [
            (kx + dx, ky + dy)
            for dx, dy in self.NEIGHBOR_OFFSETS
            if (kx + dx, ky + dy) in lookup
        ]

    def get_combined_indices(self, keys: list[tuple[int, int]]) -> np.ndarray:
        """Return combined point indices for multiple cells."""
        lookup = self._key_to_cell
        arrays = []
        for key in keys:
            cell_idx = lookup.get(key)
            if cell_idx is not None:
                start = self._offsets[cell_idx]
                end = self._offsets[cell_idx + 1]
                if end > start:
                    arrays.append(self._sorted_indices[start:end])
        if not arrays:
            return np.empty(0, dtype=np.int64)
        if len(arrays) == 1:
            return arrays[0]
        return np.concatenate(arrays)

    @property
    def n_cells(self) -> int:
        """Number of occupied cells."""
        return self._n_cells

    @property
    def cell_counts(self) -> np.ndarray:
        """Point count per cell as array of length n_cells."""
        return np.diff(self._offsets[:self._n_cells + 1])

    def cell_key(self, cell_idx: int) -> tuple[int, int]:
        """Return (kx, ky) for a cell by its internal index."""
        return self._keys[cell_idx]

    def cell_indices_by_idx(self, cell_idx: int) -> np.ndarray:
        """Return point indices for a cell by its internal index (no dict lookup)."""
        return self._sorted_indices[self._offsets[cell_idx]:self._offsets[cell_idx + 1]]

    def __len__(self) -> int:
        return self._n_cells

    def __contains__(self, key: tuple[int, int]) -> bool:
        return key in self._key_to_cell
