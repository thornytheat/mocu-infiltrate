"""Core windowing, deterministic padding, and tray sharding kernel for Mo-Cu billets."""

from __future__ import annotations

import hashlib
from typing import Iterable, Sequence

from .contracts import BilletReading, FurnaceWindow, ShardPartition, TrayMicroBatch


def make_pad_billet(furnace_run: str, shard_id: int, slot_idx: int) -> BilletReading:
    """Create an explicit zero-weight padding slot placeholder for fixed-width microbatches."""
    return BilletReading(
        billet_sn=f"__PAD__S{shard_id:02d}_{slot_idx:04d}",
        furnace_run=furnace_run,
        tray_slot="PAD-SLOT",
        sample_ts=0,
        skeleton_porosity=0.0,
        vacuum_pa=0.0,
        soak_temp_c=0.0,
        cu_mass_pct=0.0,
        iacs_pct=0.0,
        is_pad=True,
        sample_weight=0.0,
    )


def filter_by_furnace_window(
    readings: Iterable[BilletReading],
    window: FurnaceWindow,
) -> tuple[list[BilletReading], list[BilletReading]]:
    """Assign readings strictly under half-open [start_ts, end_ts) to prevent boundary double counting."""
    in_window: list[BilletReading] = []
    out_of_window: list[BilletReading] = []
    for item in readings:
        if item.is_pad:
            continue
        if item.furnace_run == window.furnace_run and window.contains(item.sample_ts):
            in_window.append(item)
        else:
            out_of_window.append(item)
    return in_window, out_of_window


def assign_window_sequence(
    readings: Iterable[BilletReading],
    windows: Sequence[FurnaceWindow],
) -> dict[str, list[BilletReading]]:
    """Partition a stream across contiguous half-open furnace windows with zero overlap."""
    buckets: dict[str, list[BilletReading]] = {w.furnace_run: [] for w in windows}
    for item in readings:
        if item.is_pad:
            continue
        for win in windows:
            if win.contains(item.sample_ts):
                buckets[win.furnace_run].append(item)
                break
    return buckets


def build_padded_microbatches(
    readings: Sequence[BilletReading],
    furnace_run: str,
    batch_size: int,
    shard_id: int = 0,
    pad_to_full: bool = True,
    batch_prefix: str = "mb",
) -> list[TrayMicroBatch]:
    """Slice readings into microbatches with explicit valid_mask and zero-weight tail padding."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if not readings:
        return []
    out: list[TrayMicroBatch] = []
    total = len(readings)
    micro_idx = 0
    for offset in range(0, total, batch_size):
        chunk = list(readings[offset : offset + batch_size])
        pad_count = 0
        if pad_to_full and len(chunk) < batch_size:
            needed = batch_size - len(chunk)
            for p_idx in range(needed):
                chunk.append(make_pad_billet(furnace_run, shard_id, offset + len(chunk) + p_idx))
            pad_count = needed
        mask = tuple((not item.is_pad) and (item.sample_weight > 0.0) for item in chunk)
        batch_id = f"{batch_prefix}-{furnace_run}-s{shard_id:02d}-m{micro_idx:03d}"
        out.append(
            TrayMicroBatch(
                batch_id=batch_id,
                furnace_run=furnace_run,
                shard_id=shard_id,
                micro_index=micro_idx,
                items=tuple(chunk),
                valid_mask=mask,
                pad_count=pad_count,
            )
        )
        micro_idx += 1
    return out


def partition_into_shards(
    readings: Sequence[BilletReading],
    furnace_run: str,
    num_shards: int,
    batch_size: int,
    pad_to_full: bool = True,
) -> list[ShardPartition]:
    """Deterministically distribute billets across shards by hashed tray_slot + billet_sn."""
    if num_shards <= 0:
        raise ValueError(f"num_shards must be positive, got {num_shards}")
    buckets: list[list[BilletReading]] = [[] for _ in range(num_shards)]
    for item in readings:
        if item.is_pad:
            continue
        key = f"{item.tray_slot}|{item.billet_sn}".encode("utf-8")
        shard_idx = int(hashlib.blake2b(key, digest_size=4).hexdigest(), 16) % num_shards
        buckets[shard_idx].append(item)

    partitions: list[ShardPartition] = []
    for shard_id, bucket in enumerate(buckets):
        microbatches = build_padded_microbatches(
            bucket,
            furnace_run=furnace_run,
            batch_size=batch_size,
            shard_id=shard_id,
            pad_to_full=pad_to_full,
        )
        tray_slots = tuple(sorted({item.tray_slot for item in bucket}))
        total_active = sum(mb.active_count for mb in microbatches)
        total_padded = sum(mb.pad_count for mb in microbatches)
        partitions.append(
            ShardPartition(
                shard_id=shard_id,
                furnace_run=furnace_run,
                tray_slots=tray_slots,
                microbatches=tuple(microbatches),
                total_active=total_active,
                total_padded=total_padded,
            )
        )
    return partitions
