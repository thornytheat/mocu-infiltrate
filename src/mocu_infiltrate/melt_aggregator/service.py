"""Service facade for deterministic microbatch and multi-shard conductivity reduction."""

from __future__ import annotations

from typing import Sequence

from ..porosity_align.contracts import AlignedBillet, AlignedMicroBatch
from .contracts import ShardAggregate, UniformityEstimate
from .exact_reduce import (
    compute_aggregate_digest,
    empty_stats,
    finalize_uniformity,
    merge_many_aggregates,
    reduce_aligned_billets,
)


class MeltAggregatorService:
    """Executes associative, order-invariant cross-shard reduction of Mo-Cu billets."""

    def empty_aggregate(self, furnace_run: str, version_id: str) -> ShardAggregate:
        stats = empty_stats()
        return ShardAggregate(furnace_run, version_id, stats, (), compute_aggregate_digest(furnace_run, version_id, stats, ()))

    def reduce_microbatch(self, batch: AlignedMicroBatch) -> ShardAggregate:
        return reduce_aligned_billets(batch.billets, batch.furnace_run, batch.version_id)

    def reduce_billets(self, billets: Sequence[AlignedBillet], furnace_run: str, version_id: str) -> ShardAggregate:
        return reduce_aligned_billets(billets, furnace_run, version_id)

    def merge_aggregates(
        self,
        aggregates: Sequence[ShardAggregate],
        furnace_run: str | None = None,
        version_id: str | None = None,
    ) -> ShardAggregate:
        if not aggregates:
            if furnace_run is None or version_id is None:
                raise ValueError("furnace_run and version_id required when merging empty sequence")
            return self.empty_aggregate(furnace_run, version_id)
        return merge_many_aggregates(aggregates)

    def reduce_microbatches(
        self,
        batches: Sequence[AlignedMicroBatch],
        furnace_run: str,
        version_id: str,
    ) -> tuple[ShardAggregate, UniformityEstimate]:
        partials = [self.reduce_microbatch(mb) for mb in batches]
        merged = self.merge_aggregates(partials, furnace_run=furnace_run, version_id=version_id)
        return merged, finalize_uniformity(merged)

    def estimate(self, aggregate: ShardAggregate) -> UniformityEstimate:
        return finalize_uniformity(aggregate)

    def group_by_tray(
        self,
        batches: Sequence[AlignedMicroBatch],
        furnace_run: str,
        version_id: str,
    ) -> dict[str, tuple[ShardAggregate, UniformityEstimate]]:
        by_tray: dict[str, list[AlignedBillet]] = {}
        for mb in batches:
            for b in mb.billets:
                if b.valid and b.effective_weight > 0.0:
                    by_tray.setdefault(b.tray_slot, []).append(b)
        result: dict[str, tuple[ShardAggregate, UniformityEstimate]] = {}
        for tray_slot in sorted(by_tray):
            agg = reduce_aligned_billets(by_tray[tray_slot], furnace_run, version_id)
            result[tray_slot] = (agg, finalize_uniformity(agg))
        return result
