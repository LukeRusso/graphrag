# Copyright (C) 2026 luke russo -- ruff complaining

"""Tests specific to Random clustering adapter."""

from graphrag.config.models.cluster_graph_config import RandomClusterGraphConfig
from graphrag.graphs.hierarchical_random import HierarchicalRandom
from graphrag.graphs.types import Cluster, Edge

from tests.unit.graph_utils import by_level


def _chain(node_count: int) -> list[Edge]:
    return [Edge(f"N{index}", f"N{index + 1}", 1.0) for index in range(node_count - 1)]


async def _cluster(edges: list[Edge], **config_kwargs) -> list[Cluster]:
    config = RandomClusterGraphConfig(use_lcc=False, **config_kwargs)
    return await HierarchicalRandom(config).cluster(edges)


class TestLevelZero:
    """Level 0 covers every node exactly once in balanced chunks."""

    async def test_level_zero_coverage_and_balanced_sizes(self):
        clusters = await _cluster(_chain(20), top_level_group_count=3)

        level_zero = by_level(clusters)[0]
        members = [node for cluster in level_zero for node in cluster.nodes]

        assert set(members) == {f"N{index}" for index in range(20)}
        assert len(members) == 20
        assert [len(cluster.nodes) for cluster in level_zero] == [7, 7, 6]
        assert all(cluster.parent_cluster_id == -1 for cluster in level_zero)


class TestNesting:
    """Every deeper cluster is contained in its parent cluster."""

    async def test_deeper_clusters_are_subsets_of_their_parents(self):
        clusters = await _cluster(
            _chain(20), top_level_group_count=2, split_factor=3, minimum_group_size=4
        )
        by_id = {cluster.cluster_id: cluster for cluster in clusters}

        assert max(cluster.level for cluster in clusters) > 0
        for cluster in clusters:
            if cluster.level > 0:
                parent = by_id[cluster.parent_cluster_id]
                assert set(cluster.nodes) <= set(parent.nodes)


class TestDeterminism:
    """The seed fixes membership; a different seed changes it."""

    async def test_same_seed_identical_and_different_seed_changes_membership(self):
        edges = _chain(20)
        kwargs = {"top_level_group_count": 2, "split_factor": 3}

        first = await _cluster(edges, seed=42, **kwargs)
        repeated = await _cluster(edges, seed=42, **kwargs)
        other = await _cluster(edges, seed=43, **kwargs)

        assert first == repeated
        assert [len(cluster.nodes) for cluster in other] == [
            len(cluster.nodes) for cluster in first
        ]
        assert {frozenset(cluster.nodes) for cluster in other} != {
            frozenset(cluster.nodes) for cluster in first
        }


class TestStopRule:
    """Splitting stops at the minimum group size and at max_levels."""

    async def test_stop_rule_and_max_levels_cap(self):
        at_minimum = await _cluster(
            _chain(20), top_level_group_count=2, minimum_group_size=20
        )
        capped = await _cluster(
            _chain(100),
            top_level_group_count=2,
            split_factor=5,
            minimum_group_size=4,
            max_levels=2,
        )

        assert {cluster.level for cluster in at_minimum} == {0}
        assert {cluster.level for cluster in capped} == {0, 1}


class TestTinyGraphs:
    """Tiny and empty inputs still produce well-formed output."""

    async def test_tiny_and_empty_graphs(self):
        clusters = await _cluster([Edge("A", "B", 1.0)])

        assert [cluster.level for cluster in clusters] == [0, 0]
        assert sorted(cluster.nodes[0] for cluster in clusters) == ["A", "B"]
        assert await _cluster([]) == []
