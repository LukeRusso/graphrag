# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Parameterization settings for the default configuration."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field

from graphrag.config.defaults import graphrag_config_defaults
from graphrag.config.enums import CommunityUpdateMode
from graphrag.config.models.graph_clustering_config_types import (
    GraphClusteringAlgorithmType,
)

INSTANTIATION_ERROR = "BaseClusterGraphConfig cannot be instantiated"


class BaseClusterGraphConfig[GraphClusteringAlgorithmType](BaseModel):
    """General shared configuration section for clustering graphs."""

    algorithm: GraphClusteringAlgorithmType = Field(
        ..., description="The unique identifier of the graph clustering algorithm."
    )

    use_lcc: bool = Field(
        description="Whether to use the largest connected component.",
        default=graphrag_config_defaults.cluster_graph.use_lcc,
    )

    update_mode: CommunityUpdateMode = Field(
        description="How communities are updated on an update run.",
        default=graphrag_config_defaults.cluster_graph.community_update_mode,
    )

    def __init__(self, **data):
        if type(self) is BaseClusterGraphConfig:
            raise TypeError(INSTANTIATION_ERROR)

        super().__init__(**data)


class LeidenClusterGraphConfig(BaseClusterGraphConfig):
    """Configuration section for clustering graphs using the Leiden algorithm."""

    algorithm: Literal[GraphClusteringAlgorithmType.LEIDEN] = Field(
        description="Leiden graph clustering algorithm configuration.",
        default=graphrag_config_defaults.cluster_graph.algorithm,
    )

    max_cluster_size: int = Field(
        description="The maximum cluster size to use.",
        default=graphrag_config_defaults.cluster_graph.max_cluster_size,
    )

    seed: int = Field(
        description="The seed to use for the clustering.",
        default=graphrag_config_defaults.cluster_graph.seed,
    )

    update_mode: Literal[CommunityUpdateMode.Additive] = Field(
        description="How communities are updated on an update run.",
        default=CommunityUpdateMode.Additive,
    )


class VDStarClusterGraphConfig(BaseClusterGraphConfig):
    """Configuration section for clustering graphs using the VDStar algorithm."""

    algorithm: Literal[GraphClusteringAlgorithmType.VDSTAR] = Field(
        description="VDStar graph clustering algorithm configuration.",
        default=GraphClusteringAlgorithmType.VDSTAR,
    )

    epsilon_levels: list[float] = Field(
        description="A list of epsilon values representing the similarity threshold for each level of the hierarchical clustering.",
        default=[0.25, 0.5, 0.75],
    )

    mu: int = Field(
        description="The number of similar edges required to be classified as a core node.",
        default=2,
    )

    rho: float = Field(description="The desired error margin.", default=0.05)

    seed: int | None = Field(
        description="The seed to use for the clustering, or None for a random seed.",
        default=graphrag_config_defaults.cluster_graph.vdstar_seed,
    )

    update_mode: CommunityUpdateMode = Field(
        description="How communities are updated on an update run.",
        default=CommunityUpdateMode.Incremental,
    )


class RandomClusterGraphConfig(BaseClusterGraphConfig):
    """Configuration section for clustering graphs using the Random algorithm."""

    algorithm: Literal[GraphClusteringAlgorithmType.RANDOM] = Field(
        description="Random graph clustering algorithm configuration.",
        default=GraphClusteringAlgorithmType.RANDOM,
    )

    seed: int = Field(
        description="The seed to use for the clustering.",
        default=42,
    )

    top_level_group_count: int = Field(
        description="The number of groups at the top level of the hierarchy.",
        default=18,
        gt=0,
    )

    split_factor: int = Field(
        description="The maximum number of subgroups a group splits into.",
        default=5,
        gt=1,
    )

    minimum_group_size: int = Field(
        description="Groups at or below this size are not split further.",
        default=4,
        gt=0,
    )

    max_levels: int | None = Field(
        description="The maximum number of hierarchy levels, or None for no cap.",
        default=None,
        gt=0,
    )


ClusterGraphConfig = Annotated[
    LeidenClusterGraphConfig | VDStarClusterGraphConfig | RandomClusterGraphConfig,
    Field(discriminator="algorithm"),
]
