"""Contracts for eddy-current drift gating, tray quarantine, retraction, and rollback isolation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class DriftDecision:
    """Cross-batch conductivity uniformity gate verdict against active furnace rule."""

    furnace_run: str
    version_id: str
    status: str
    mean_iacs_pct: float
    target_iacs_pct: float
    drift_delta: float
    std_iacs_pct: float
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["reasons"] = list(self.reasons)
        return out


@dataclass(frozen=True)
class TrayAuditResult:
    """Per-tray infiltration quality verdict and effective weight multiplier."""

    tray_slot: str
    valid_count: int
    mean_iacs_pct: float
    std_iacs_pct: float
    quarantined: bool
    penalty_weight: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RetractionReceipt:
    """Receipt emitted after retracting a late eddy-current re-inspection batch."""

    retracted_batch_id: str
    furnace_run: str
    version_id: str
    remaining_batch_count: int
    remaining_valid_count: int
    recomputed_mean_iacs_pct: float
    recomputed_var_iacs_pct: float
    recomputed_mean_exact: str
    recomputed_digest_hex: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RollbackReport:
    """Audit report of a rule version rollback and stale accumulator purge."""

    previous_version_id: str | None
    active_version_id: str
    version_epoch: int
    purged_accumulator_runs: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["purged_accumulator_runs"] = list(self.purged_accumulator_runs)
        return out
