"""Service facade for furnace-window slicing, microbatching, and multi-tray sharding."""

from __future__ import annotations

import hashlib
import random
from typing import Iterable, Sequence

from .contracts import BilletReading, FurnaceWindow, ShardPartition, TrayMicroBatch
from .tray_sharding import (
    assign_window_sequence,
    build_padded_microbatches,
    filter_by_furnace_window,
    make_pad_billet,
    partition_into_shards,
)


class BilletLoaderService:
    """Loads, filters, shards, and pads Mo-Cu vacuum infiltration billet records."""

    def filter_window(
        self,
        readings: Iterable[BilletReading],
        window: FurnaceWindow,
    ) -> tuple[list[BilletReading], list[BilletReading]]:
        return filter_by_furnace_window(readings, window)

    def split_windows(
        self,
        readings: Iterable[BilletReading],
        windows: Sequence[FurnaceWindow],
    ) -> dict[str, list[BilletReading]]:
        return assign_window_sequence(readings, windows)

    def make_microbatches(
        self,
        readings: Sequence[BilletReading],
        furnace_run: str,
        batch_size: int,
        shard_id: int = 0,
        pad_to_full: bool = True,
        batch_prefix: str = "mb",
    ) -> list[TrayMicroBatch]:
        return build_padded_microbatches(
            readings=readings,
            furnace_run=furnace_run,
            batch_size=batch_size,
            shard_id=shard_id,
            pad_to_full=pad_to_full,
            batch_prefix=batch_prefix,
        )

    def shard_billets(
        self,
        readings: Sequence[BilletReading],
        furnace_run: str,
        num_shards: int,
        batch_size: int,
        pad_to_full: bool = True,
    ) -> list[ShardPartition]:
        return partition_into_shards(
            readings=readings,
            furnace_run=furnace_run,
            num_shards=num_shards,
            batch_size=batch_size,
            pad_to_full=pad_to_full,
        )

    def inject_extra_padding(
        self,
        batch: TrayMicroBatch,
        extra_pads: int,
    ) -> TrayMicroBatch:
        if extra_pads <= 0:
            return batch
        items = list(batch.items)
        mask = list(batch.valid_mask)
        base_idx = len(items)
        for idx in range(extra_pads):
            items.append(make_pad_billet(batch.furnace_run, batch.shard_id, base_idx + idx))
            mask.append(False)
        return TrayMicroBatch(
            batch_id=batch.batch_id,
            furnace_run=batch.furnace_run,
            shard_id=batch.shard_id,
            micro_index=batch.micro_index,
            items=tuple(items),
            valid_mask=tuple(mask),
            pad_count=batch.pad_count + extra_pads,
        )

    def deterministic_shuffle(
        self,
        readings: Sequence[BilletReading],
        seed: int = 202611,
    ) -> list[BilletReading]:
        copied = list(readings)
        rng = random.Random(seed)
        rng.shuffle(copied)
        return copied

    def payload_digest(self, readings: Sequence[BilletReading]) -> str:
        """Compute an order-invariant digest over non-pad billet readings for idempotency."""
        active = sorted(
            (r for r in readings if not r.is_pad),
            key=lambda r: r.canonical_key(),
        )
        h = hashlib.sha256()
        for r in active:
            line = (
                f"{r.billet_sn}|{r.furnace_run}|{r.tray_slot}|{r.sample_ts}|"
                f"{r.skeleton_porosity:.9f}|{r.vacuum_pa:.9f}|{r.soak_temp_c:.9f}|"
                f"{r.cu_mass_pct:.9f}|{r.iacs_pct:.9f}|{r.sample_weight:.9f}\n"
            )
            h.update(line.encode("utf-8"))
        return h.hexdigest()
