"""Contracts for Mo-Cu infiltration control parameters and microbatch gradient accumulators."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from ..melt_aggregator.contracts import ShardAggregate


@dataclass(frozen=True)
class ControlParams:
    """Four-axis vacuum infiltration control offsets tuned across furnace runs."""

    porosity_bias: float = 0.0
    temp_gain: float = 0.0
    vacuum_gain: float = 0.0
    cu_fill_gain: float = 0.0

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.porosity_bias, self.temp_gain, self.vacuum_gain, self.cu_fill_gain)

    @classmethod
    def from_tuple(cls, values: tuple[float, float, float, float]) -> "ControlParams":
        return cls(float(values[0]), float(values[1]), float(values[2]), float(values[3]))

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class MicrobatchGradAccum:
    """Lossless microbatch sufficient-statistic accumulator bound to a single rule version."""

    furnace_run: str
    version_id: str
    version_epoch: int
    microbatch_count: int
    aggregate: ShardAggregate
    weighted_err_q2: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "furnace_run": self.furnace_run,
            "version_id": self.version_id,
            "version_epoch": self.version_epoch,
            "microbatch_count": self.microbatch_count,
            "valid_count": self.aggregate.stats.valid_count,
            "weighted_err_q2": self.weighted_err_q2,
            "digest_hex": self.aggregate.digest_hex,
        }


@dataclass(frozen=True)
class StepUpdateReport:
    """Deterministic output of one finalized furnace control update step."""

    checkpoint_key: str
    furnace_run: str
    version_id: str
    step_index: int
    revision: int
    furnace_cycle: int
    effective_lr: float
    raw_grad_norm: float
    clipped_grad_norm: float
    clip_factor: float
    raw_grad: tuple[float, float, float, float]
    clipped_grad: tuple[float, float, float, float]
    params_before: ControlParams
    params_after: ControlParams
    mean_iacs_pct: float
    var_iacs_pct: float
    digest_hex: str

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["raw_grad"] = list(self.raw_grad)
        out["clipped_grad"] = list(self.clipped_grad)
        return out
