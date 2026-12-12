"""Contracts for reconciliation audits, five-mode batch-invariance replay, and O(N) benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ReconcileReport:
    """Pre-vs-post batch reconciliation summary across alignment, aggregation, and checkpointing."""

    batch_id: str
    furnace_run: str
    version_id: str
    input_total: int
    valid_count: int
    padded_count: int
    sentinel_fault_count: int
    quarantined_trays: tuple[str, ...]
    drift_status: str
    mean_iacs_pct: float
    var_iacs_pct: float
    std_iacs_pct: float
    uniformity_cv: float
    mean_iacs_exact: str
    pre_post_count_match: bool
    pre_post_mean_diff: float
    reconcile_digest: str
    checkpoint_revision: int
    replayed: bool

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["quarantined_trays"] = list(self.quarantined_trays)
        return out


@dataclass(frozen=True)
class ModeSnapshot:
    """Captured reduction and parameter step output for one execution partitioning mode."""

    mode_name: str
    valid_count: int
    mean_iacs_pct: float
    var_iacs_pct: float
    mean_iacs_exact: str
    var_iacs_exact: str
    params_after: tuple[float, float, float, float]
    digest_hex: str

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["params_after"] = list(self.params_after)
        return out


@dataclass(frozen=True)
class FiveModeReplayReport:
    """Equivalence report across single, microbatch, full-batch, shuffled, and multi-shard padded runs."""

    furnace_run: str
    version_id: str
    snapshots: tuple[ModeSnapshot, ...]
    all_digests_match: bool
    max_mean_diff: float
    max_var_diff: float
    max_param_diff: float
    stale_version_rejected: bool
    rollback_purged_runs: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "furnace_run": self.furnace_run,
            "version_id": self.version_id,
            "snapshots": [s.to_dict() for s in self.snapshots],
            "all_digests_match": self.all_digests_match,
            "max_mean_diff": self.max_mean_diff,
            "max_var_diff": self.max_var_diff,
            "max_param_diff": self.max_param_diff,
            "stale_version_rejected": self.stale_version_rejected,
            "rollback_purged_runs": list(self.rollback_purged_runs),
        }


@dataclass(frozen=True)
class BenchmarkReport:
    """Throughput, P95 microbatch latency, and peak memory footprint for O(N) verification."""

    items: int
    batch_size: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_latency_ms: float
    peak_memory_kb: float
    half_size_elapsed_ms: float
    linear_scale_ratio: float
    digest_hex: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": self.items,
            "batch_size": self.batch_size,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p95_batch_latency_ms": round(self.p95_batch_latency_ms, 4),
            "peak_memory_kb": round(self.peak_memory_kb, 2),
            "half_size_elapsed_ms": round(self.half_size_elapsed_ms, 3),
            "linear_scale_ratio": round(self.linear_scale_ratio, 3),
            "digest_hex": self.digest_hex,
        }
