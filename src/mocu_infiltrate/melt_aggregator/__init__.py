"""Public facade for deterministic cross-shard Mo-Cu conductivity uniformity reduction."""

from .contracts import (
    ExactStatsAccumulator,
    ShardAggregate,
    UniformityEstimate,
)
from .service import MeltAggregatorService

__all__ = [
    "ExactStatsAccumulator",
    "MeltAggregatorService",
    "ShardAggregate",
    "UniformityEstimate",
]
