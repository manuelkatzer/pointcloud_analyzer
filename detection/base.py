# -*- coding: utf-8 -*-
from abc import ABC, abstractmethod
import time
from typing import Generic, TypeVar

import numpy as np

from .grid import PointCloudGrid
from .cluster_builder import ClusterBuilder
from .result import DetectionResult


TAttributes = TypeVar('TAttributes')


class BaseGridDetector(ABC, Generic[TAttributes]):
    """Base class for detectors that work directly on point cloud data.

    Provides the standard pipeline: Grid -> Cell Analysis -> Neighbor Boost -> BFS -> Validation.
    Subclasses implement _analyze_cells() and _validate_clusters().
    """

    @property
    @abstractmethod
    def cell_size(self) -> float:
        """Grid cell size in meters."""

    @property
    @abstractmethod
    def object_type(self) -> str:
        """Type identifier for DetectionResult (e.g. 'column', 'line')."""

    def detect(self, xyz: np.ndarray) -> list[DetectionResult[TAttributes]]:
        """Run the full detection pipeline.

        Args:
            xyz: (N, 3) point cloud array.

        Returns:
            List of DetectionResult objects.
        """
        self.last_run_stats = {
            'input_points': int(len(xyz)),
            'prepared_points': 0,
            'grid_cells': 0,
            'candidate_cells': 0,
            'boosted_cells': 0,
            'clusters': 0,
            'results': 0,
            'prepare_seconds': 0.0,
            'grid_seconds': 0.0,
            'analyze_seconds': 0.0,
            'boost_seconds': 0.0,
            'cluster_seconds': 0.0,
            'validate_seconds': 0.0,
        }

        prepare_started = time.perf_counter()
        prepared_xyz = self._prepare_xyz(xyz)
        self.last_run_stats['prepare_seconds'] = time.perf_counter() - prepare_started
        self.last_run_stats['prepared_points'] = int(len(prepared_xyz))
        if len(prepared_xyz) == 0:
            return []

        grid_started = time.perf_counter()
        grid = PointCloudGrid(prepared_xyz, self.cell_size)
        self.last_run_stats['grid_seconds'] = time.perf_counter() - grid_started
        self.last_run_stats['grid_cells'] = int(len(grid))

        analyze_started = time.perf_counter()
        candidates = self._analyze_cells(grid)
        self.last_run_stats['analyze_seconds'] = time.perf_counter() - analyze_started
        self.last_run_stats['candidate_cells'] = int(len(candidates))

        boost_started = time.perf_counter()
        candidates = self._boost_neighbors(candidates, grid)
        self.last_run_stats['boost_seconds'] = time.perf_counter() - boost_started
        self.last_run_stats['boosted_cells'] = int(len(candidates))

        cluster_started = time.perf_counter()
        clusters = self._build_clusters(candidates, grid)
        self.last_run_stats['cluster_seconds'] = time.perf_counter() - cluster_started
        self.last_run_stats['clusters'] = int(len(clusters))

        validate_started = time.perf_counter()
        results = self._validate_clusters(clusters, grid, prepared_xyz)
        self.last_run_stats['validate_seconds'] = time.perf_counter() - validate_started

        for i, result in enumerate(results):
            result.object_id = i + 1

        self.last_run_stats['results'] = int(len(results))
        return results

    def _prepare_xyz(self, xyz: np.ndarray) -> np.ndarray:
        """Optional preprocessing hook before grid generation."""
        return xyz

    def _build_clusters(
        self,
        candidates: dict[tuple[int, int], dict],
        grid: PointCloudGrid,
    ) -> list[list[tuple[int, int]]]:
        """Build candidate clusters before cluster-level validation."""
        return ClusterBuilder.build_clusters(set(candidates.keys()), grid)

    @abstractmethod
    def _analyze_cells(self, grid: PointCloudGrid) -> dict[tuple[int, int], dict]:
        """Analyze individual grid cells. Return candidate keys with their metrics.

        Returns:
            Dict mapping cell key -> cell metrics dict.
        """

    def _boost_neighbors(
        self,
        candidates: dict[tuple[int, int], dict],
        grid: PointCloudGrid,
    ) -> dict[tuple[int, int], dict]:
        """Recover weak cells adjacent to strong candidates.

        Default implementation re-analyzes non-candidate cells that neighbor
        at least one candidate, using combined point sets. Override if needed.
        """
        boosted = dict(candidates)

        # Only check non-candidate neighbors of candidates (not all grid keys)
        neighbor_candidates = set()
        for key in candidates:
            for neighbor in grid.get_neighbors(key):
                if neighbor not in candidates:
                    neighbor_candidates.add(neighbor)

        for key in neighbor_candidates:
            candidate_neighbor = None
            for neighbor in grid.get_neighbors(key):
                if neighbor in candidates:
                    candidate_neighbor = neighbor
                    break
            if candidate_neighbor is None:
                continue

            own_indices = grid.get_cell_index_array(key)
            neighbor_indices = grid.get_cell_index_array(candidate_neighbor)
            if len(own_indices) == 0:
                combined_indices = neighbor_indices
            elif len(neighbor_indices) == 0:
                combined_indices = own_indices
            else:
                combined_indices = np.concatenate((own_indices, neighbor_indices))
            combined_xyz = grid.xyz[combined_indices]
            cell_metrics = self._evaluate_single_cell(combined_xyz)
            if cell_metrics is not None:
                boosted[key] = cell_metrics

        return boosted

    def _evaluate_single_cell(self, xyz: np.ndarray) -> dict | None:
        """Evaluate a single point set against cell-level filters.

        Override in subclass. Return metrics dict if passes, None if not.
        Used by _boost_neighbors.
        """
        return None

    @abstractmethod
    def _validate_clusters(
        self,
        clusters: list[list[tuple[int, int]]],
        grid: PointCloudGrid,
        xyz: np.ndarray,
    ) -> list[DetectionResult[TAttributes]]:
        """Validate and filter clusters, produce final DetectionResults."""


class BaseDerivedDetector(ABC, Generic[TAttributes]):
    """Base class for detectors that work on output of other detectors.

    Examples: StripDetector (chains line segments), GapAnalyzer (finds gaps).
    """

    @property
    @abstractmethod
    def object_type(self) -> str:
        """Type identifier for DetectionResult."""

    @abstractmethod
    def detect(self, results: list[DetectionResult[TAttributes]]) -> list[DetectionResult[TAttributes]]:
        """Process detection results from a previous stage."""
