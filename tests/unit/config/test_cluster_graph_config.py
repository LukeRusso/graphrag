# Copyright (C) 2026 luke russo -- ruff complaining

import pytest
from graphrag.config.enums import CommunityUpdateMode
from graphrag.config.models.cluster_graph_config import (
    BaseClusterGraphConfig,
    LeidenClusterGraphConfig,
    RandomClusterGraphConfig,
    VDStarClusterGraphConfig,
)
from graphrag.config.models.graph_clustering_config_types import (
    GraphClusteringAlgorithmType,
)
from pydantic import ValidationError


def test_base_cluster_graph_config_cant_be_initialised():
    with pytest.raises(
        TypeError,
        match="BaseClusterGraphConfig cannot be instantiated",
    ):
        BaseClusterGraphConfig(algorithm="Leiden")


def test_leiden_cluster_graph_config_defaults():
    config: LeidenClusterGraphConfig = LeidenClusterGraphConfig()
    assert config.algorithm == GraphClusteringAlgorithmType.LEIDEN
    assert config.use_lcc
    assert config.max_cluster_size == 10
    assert config.seed == 0xDEADBEEF
    assert config.update_mode == CommunityUpdateMode.Additive


def test_vdstar_cluster_graph_config_defaults():
    expected_epsilon_levels = [0.25, 0.5, 0.75]
    expected_mu = 2
    expected_rho = 0.05

    config: VDStarClusterGraphConfig = VDStarClusterGraphConfig()

    assert config.algorithm == GraphClusteringAlgorithmType.VDSTAR
    assert config.use_lcc
    assert config.epsilon_levels == expected_epsilon_levels
    assert config.mu == expected_mu
    assert config.rho == expected_rho
    assert config.seed is None
    assert config.update_mode == CommunityUpdateMode.Incremental


def test_random_cluster_graph_config_defaults():
    config: RandomClusterGraphConfig = RandomClusterGraphConfig()
    assert config.algorithm == GraphClusteringAlgorithmType.RANDOM
    assert config.seed == 42
    assert config.top_level_group_count == 18
    assert config.split_factor == 5
    assert config.minimum_group_size == 4
    assert config.max_levels is None

    with pytest.raises(ValidationError):
        RandomClusterGraphConfig(split_factor=1)


def test_vdstar_cluster_graph_config_seed_parses():
    config: VDStarClusterGraphConfig = VDStarClusterGraphConfig(seed=42)

    assert config.seed == 42


def test_vdstar_cluster_graph_config_update_mode_can_be_overridden_to_additive():
    config: VDStarClusterGraphConfig = VDStarClusterGraphConfig(
        update_mode=CommunityUpdateMode.Additive
    )

    assert config.update_mode == CommunityUpdateMode.Additive


def test_vdstar_cluster_graph_config_update_mode_rejects_unknown_value():
    with pytest.raises(ValidationError):
        VDStarClusterGraphConfig(update_mode="bogus")


def test_leiden_cluster_graph_config_rejects_incremental_update_mode():
    with pytest.raises(ValidationError):
        LeidenClusterGraphConfig(update_mode=CommunityUpdateMode.Incremental)
