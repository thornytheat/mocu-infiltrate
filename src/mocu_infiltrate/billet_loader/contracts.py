"""Data contracts for Mo-Cu green-body billet readings, furnace windows, and padded microbatches."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class BilletReading:
    """Single Mo-Cu substrate billet measurement inside a vacuum infiltration furnace tray."""

    billet_sn: str
    furnace_run: str
    tray_slot: str
    sample_ts: int
    skeleton_porosity: float
    vacuum_pa: float
    soak_temp_c: float
    cu_mass_pct: float
    iacs_pct: float
    is_pad: bool = False
    sample_weight: float = 1.0

    def canonical_key(self) -> tuple[str, str, int]:
        return (self.billet_sn, self.tray_slot, self.sample_ts)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "BilletReading":
        return cls(
            str(raw["billet_sn"]), str(raw["furnace_run"]), str(raw["tray_slot"]), int(raw["sample_ts"]),
            float(raw["skeleton_porosity"]), float(raw["vacuum_pa"]), float(raw["soak_temp_c"]),
            float(raw["cu_mass_pct"]), float(raw["iacs_pct"]), bool(raw.get("is_pad", False)),
            float(raw.get("sample_weight", 1.0)),
        )


@dataclass(frozen=True)
class FurnaceWindow:
    """Half-open [start_ts, end_ts) time window for one vacuum infiltration furnace run."""

    furnace_run: str
    start_ts: int
    end_ts: int

    def contains(self, sample_ts: int) -> bool:
        return self.start_ts <= sample_ts < self.end_ts


@dataclass(frozen=True)
class TrayMicroBatch:
    """Fixed-length padded microbatch with explicit boolean mask for active billet slots."""

    batch_id: str
    furnace_run: str
    shard_id: int
    micro_index: int
    items: tuple[BilletReading, ...]
    valid_mask: tuple[bool, ...]
    pad_count: int

    @property
    def active_count(self) -> int:
        return sum(1 for flag in self.valid_mask if flag)


@dataclass(frozen=True)
class ShardPartition:
    """Deterministic tray-shard subset carrying padded microbatches for parallel reduction."""

    shard_id: int
    furnace_run: str
    tray_slots: tuple[str, ...]
    microbatches: tuple[TrayMicroBatch, ...]
    total_active: int
    total_padded: int
