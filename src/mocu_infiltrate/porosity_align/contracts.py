"""Data contracts for normalized Mo-Cu billet features and sensor sentinel isolation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AlignedBillet:
    """Feature-aligned billet entry with explicit validity flag and zero-contribution guard."""

    billet_sn: str
    furnace_run: str
    tray_slot: str
    sample_ts: int
    version_id: str
    valid: bool
    effective_weight: float
    iacs_pct: float
    norm_porosity: float
    norm_temp: float
    norm_vacuum: float
    norm_cu_mass: float
    cu_mass_pct: float
    fault_code: str = ""

    def feature_vector(self) -> tuple[float, float, float, float]:
        return (self.norm_porosity, self.norm_temp, self.norm_vacuum, self.norm_cu_mass)

    def canonical_key(self) -> tuple[str, str, int]:
        return (self.billet_sn, self.tray_slot, self.sample_ts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "billet_sn": self.billet_sn,
            "furnace_run": self.furnace_run,
            "tray_slot": self.tray_slot,
            "sample_ts": self.sample_ts,
            "version_id": self.version_id,
            "valid": self.valid,
            "effective_weight": self.effective_weight,
            "iacs_pct": self.iacs_pct,
            "norm_porosity": self.norm_porosity,
            "norm_temp": self.norm_temp,
            "norm_vacuum": self.norm_vacuum,
            "norm_cu_mass": self.norm_cu_mass,
            "cu_mass_pct": self.cu_mass_pct,
            "fault_code": self.fault_code,
        }


@dataclass(frozen=True)
class SentinelReport:
    """Summary of padded slots and faulty probe readings isolated during alignment."""

    total_slots: int
    valid_slots: int
    padded_slots: int
    sentinel_fault_slots: int
    fault_breakdown: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_slots": self.total_slots,
            "valid_slots": self.valid_slots,
            "padded_slots": self.padded_slots,
            "sentinel_fault_slots": self.sentinel_fault_slots,
            "fault_breakdown": dict(self.fault_breakdown),
        }


@dataclass(frozen=True)
class AlignedMicroBatch:
    """Version-tagged aligned microbatch ready for deterministic reduction."""

    batch_id: str
    furnace_run: str
    shard_id: int
    version_id: str
    billets: tuple[AlignedBillet, ...]
    sentinel_report: SentinelReport

    @property
    def valid_billets(self) -> tuple[AlignedBillet, ...]:
        return tuple(b for b in self.billets if b.valid and b.effective_weight > 0.0)
