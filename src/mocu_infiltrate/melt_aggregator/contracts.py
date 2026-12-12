"""Contracts for exact rational shard aggregates and conductivity uniformity estimates."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ExactStatsAccumulator:
    """Fixed-denominator integer sufficient statistics guaranteeing associative shard merges."""

    valid_count: int
    weight_q: int
    weighted_iacs_shift_q2: int
    weighted_iacs_shift_sq_q3: int
    weighted_feat_q2: tuple[int, int, int, int]
    min_iacs_q: int | None
    max_iacs_q: int | None

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["weighted_feat_q2"] = list(self.weighted_feat_q2)
        return out

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ExactStatsAccumulator":
        wf = raw["weighted_feat_q2"]
        return cls(
            valid_count=int(raw["valid_count"]),
            weight_q=int(raw["weight_q"]),
            weighted_iacs_shift_q2=int(raw["weighted_iacs_shift_q2"]),
            weighted_iacs_shift_sq_q3=int(raw["weighted_iacs_shift_sq_q3"]),
            weighted_feat_q2=(int(wf[0]), int(wf[1]), int(wf[2]), int(wf[3])),
            min_iacs_q=None if raw["min_iacs_q"] is None else int(raw["min_iacs_q"]),
            max_iacs_q=None if raw["max_iacs_q"] is None else int(raw["max_iacs_q"]),
        )


@dataclass(frozen=True)
class ShardAggregate:
    """Order-invariant reduction unit over one or more aligned Mo-Cu billet microbatches."""

    furnace_run: str
    version_id: str
    stats: ExactStatsAccumulator
    canonical_keys: tuple[tuple[str, str, int], ...]
    digest_hex: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "furnace_run": self.furnace_run,
            "version_id": self.version_id,
            "stats": self.stats.to_dict(),
            "canonical_keys": [list(k) for k in self.canonical_keys],
            "digest_hex": self.digest_hex,
        }


@dataclass(frozen=True)
class UniformityEstimate:
    """Finalized batch-invariant conductivity uniformity report for a furnace run."""

    furnace_run: str
    version_id: str
    valid_count: int
    total_weight: float
    mean_iacs_pct: float
    var_iacs_pct: float
    std_iacs_pct: float
    uniformity_cv: float
    iacs_span: float
    mean_iacs_exact: str
    var_iacs_exact: str
    feature_means: tuple[float, float, float, float]
    digest_hex: str

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["feature_means"] = list(self.feature_means)
        return out
