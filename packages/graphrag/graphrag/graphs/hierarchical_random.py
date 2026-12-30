# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Hierarchical Random clustering on edge lists."""

import math
import random

from graphrag.config.models.cluster_graph_config import RandomClusterGraphConfig
from graphrag.graphs.clustering.base_clustering_algorithm import IClusteringAlgorithm
from graphrag.graphs.types import Cluster, Edge


class HierarchicalRandom(IClusteringAlgorithm[RandomClusterGraphConfig]):
    """Hierarchical Random clustering on edge lists."""

    def __init__(self, config: RandomClusterGraphConfig) -> None:
        """Create the random clustering adapter."""
        super().__init__(config)

    async def cluster(
        self,
        edges: list[Edge],
    ) -> list[Cluster]:
        """Partition a shuffled node list into balanced hierarchical groups."""
        nodes: list[str] = []
        seen: set[str] = set()

        for edge in edges:
            for node in (edge.source, edge.dest):
                if node not in seen:
                    seen.add(node)
                    nodes.append(node)

        if not nodes:
            return []

        shuffled = list(nodes)
        random.Random(self.config.seed).shuffle(shuffled)

        clusters: list[Cluster] = []
        next_cluster_id = 0
        level = 0
        current_level: list[tuple[int, list[str]]] = []

        for chunk in self._balanced_chunks(
            shuffled, min(self.config.top_level_group_count, len(shuffled))
        ):
            clusters.append(
                Cluster(
                    level=level,
                    cluster_id=next_cluster_id,
                    parent_cluster_id=-1,
                    nodes=chunk,
                )
            )
            current_level.append((next_cluster_id, chunk))
            next_cluster_id += 1

        while self.config.max_levels is None or level + 1 < self.config.max_levels:
            next_level: list[tuple[int, list[str]]] = []

            for parent_id, group in current_level:
                if len(group) <= self.config.minimum_group_size:
                    continue

                subgroup_count = min(
                    self.config.split_factor,
                    math.ceil(len(group) / self.config.minimum_group_size),
                )

                for chunk in self._balanced_chunks(group, subgroup_count):
                    clusters.append(
                        Cluster(
                            level=level + 1,
                            cluster_id=next_cluster_id,
                            parent_cluster_id=parent_id,
                            nodes=chunk,
                        )
                    )
                    next_level.append((next_cluster_id, chunk))
                    next_cluster_id += 1

            if not next_level:
                break

            current_level = next_level
            level += 1

        return clusters

    def _balanced_chunks(self, nodes: list[str], count: int) -> list[list[str]]:
        """Split nodes into balanced contiguous chunks, first remainders larger."""
        base_size, remainder = divmod(len(nodes), count)

        chunks: list[list[str]] = []
        start = 0

        for index in range(count):
            size = base_size + (1 if index < remainder else 0)
            chunks.append(nodes[start : start + size])
            start += size

        return chunks
