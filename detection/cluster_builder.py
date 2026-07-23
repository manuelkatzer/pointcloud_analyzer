# -*- coding: utf-8 -*-
from collections import deque

from .grid import PointCloudGrid


class ClusterBuilder:
    """BFS-based clustering of adjacent grid cells.

    Groups candidate cells into connected components using 8-connectivity.
    Reusable by all grid-based detectors.
    """

    @staticmethod
    def build_clusters(
        candidate_keys: set[tuple[int, int]],
        grid: PointCloudGrid,
    ) -> list[list[tuple[int, int]]]:
        """Group adjacent candidate cells into clusters via BFS.

        Args:
            candidate_keys: Set of grid keys that passed cell-level filtering.
            grid: The PointCloudGrid for neighbor lookup.

        Returns:
            List of clusters, each cluster is a list of grid keys.
        """
        visited = set()
        clusters = []

        for key in candidate_keys:
            if key in visited:
                continue

            cluster = []
            queue = deque([key])
            visited.add(key)

            while queue:
                current = queue.popleft()
                cluster.append(current)

                for neighbor in grid.get_neighbors(current):
                    if neighbor not in visited and neighbor in candidate_keys:
                        visited.add(neighbor)
                        queue.append(neighbor)

            clusters.append(cluster)

        return clusters
