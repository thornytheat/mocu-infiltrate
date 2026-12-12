"""Contracts and domain exceptions for persistent furnace rule and ledger state."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


class FurnaceStateError(Exception):
    """Base error for persistent furnace ledger and version operations."""


class IdempotencyConflictError(FurnaceStateError):
    """Raised when a batch_id is reused with a different payload digest."""


class OptimisticLockError(FurnaceStateError):
    """Raised when a checkpoint update observes a stale revision."""


class VersionMismatchError(FurnaceStateError):
    """Raised when an incoming batch or accumulator targets an inactive rule version."""


class UnknownVersionError(FurnaceStateError):
    """Raised when referencing a furnace rule version that does not exist."""


@dataclass(frozen=True)
class FurnaceRuleVersion:
    """Versioned Mo-Cu vacuum infiltration normalization and control rule."""

    version_id: str
    target_iacs_pct: float = 42.5
    porosity_center: float = 0.28
    porosity_scale: float = 0.04
    temp_center_c: float = 1280.0
    temp_scale_c: float = 25.0
    vacuum_center_pa: float = 2.5
    vacuum_scale_pa: float = 0.8
    cu_center_pct: float = 25.0
    cu_scale_pct: float = 3.5
    lr_base: float = 0.08
    clip_norm: float = 1.5
    drift_tol_iacs: float = 1.2
    active_flag: bool = False
    rolled_back: bool = False
    created_ts: int = 0
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BatchLedgerEntry:
    """Idempotent record of a committed, retracted, or quarantined billet batch."""

    batch_id: str
    furnace_run: str
    version_id: str
    payload_digest: str
    item_count: int
    valid_count: int
    status: str
    summary: dict[str, Any] = field(default_factory=dict)
    created_ts: int = 0
    replayed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CheckpointRecord:
    """Optimistic-lock versioned infiltration parameter checkpoint."""

    checkpoint_key: str
    furnace_run: str
    version_id: str
    revision: int
    step_index: int
    param_vector: tuple[float, float, float, float]
    mean_iacs_str: str
    var_iacs_str: str
    digest_hex: str
    updated_ts: int

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["param_vector"] = list(self.param_vector)
        return out


@dataclass(frozen=True)
class QuarantineRecord:
    """Audit record for an under-infiltrated or anomalous furnace tray."""

    quarantine_id: str
    furnace_run: str
    tray_slot: str
    batch_id: str
    version_id: str
    reason: str
    penalty_weight: float
    created_ts: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
