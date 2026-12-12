"""Service facade for batch feature alignment, sentinel quarantine, and padding isolation."""

from __future__ import annotations

from typing import Sequence

from ..billet_loader.contracts import BilletReading, TrayMicroBatch
from ..furnace_state.contracts import FurnaceRuleVersion
from .contracts import AlignedBillet, AlignedMicroBatch, SentinelReport
from .skeleton_norm import align_single_billet


class PorosityAlignService:
    """Transforms padded billet microbatches into clean, version-bound aligned features."""

    def align_microbatch(
        self,
        microbatch: TrayMicroBatch,
        rule: FurnaceRuleVersion,
    ) -> AlignedMicroBatch:
        if len(microbatch.items) != len(microbatch.valid_mask):
            raise ValueError(
                f"Microbatch {microbatch.batch_id} items ({len(microbatch.items)}) "
                f"and valid_mask ({len(microbatch.valid_mask)}) length mismatch"
            )
        aligned_items: list[AlignedBillet] = []
        valid_slots = 0
        padded_slots = 0
        sentinel_slots = 0
        breakdown: dict[str, int] = {}

        for reading, mask_flag in zip(microbatch.items, microbatch.valid_mask):
            aligned = align_single_billet(reading, mask_flag, rule)
            aligned_items.append(aligned)
            if aligned.valid:
                valid_slots += 1
            elif aligned.fault_code == "PAD_SLOT":
                padded_slots += 1
            else:
                sentinel_slots += 1
                breakdown[aligned.fault_code] = breakdown.get(aligned.fault_code, 0) + 1

        report = SentinelReport(
            total_slots=len(aligned_items),
            valid_slots=valid_slots,
            padded_slots=padded_slots,
            sentinel_fault_slots=sentinel_slots,
            fault_breakdown=breakdown,
        )
        return AlignedMicroBatch(
            batch_id=microbatch.batch_id,
            furnace_run=microbatch.furnace_run,
            shard_id=microbatch.shard_id,
            version_id=rule.version_id,
            billets=tuple(aligned_items),
            sentinel_report=report,
        )

    def align_sequence(
        self,
        microbatches: Sequence[TrayMicroBatch],
        rule: FurnaceRuleVersion,
    ) -> list[AlignedMicroBatch]:
        return [self.align_microbatch(mb, rule) for mb in microbatches]

    def align_raw_readings(
        self,
        readings: Sequence[BilletReading],
        furnace_run: str,
        rule: FurnaceRuleVersion,
        batch_id: str = "raw-align",
    ) -> AlignedMicroBatch:
        mask = tuple((not r.is_pad) and (r.sample_weight > 0.0) for r in readings)
        pad_count = sum(1 for r in readings if r.is_pad)
        synthetic = TrayMicroBatch(
            batch_id=batch_id,
            furnace_run=furnace_run,
            shard_id=0,
            micro_index=0,
            items=tuple(readings),
            valid_mask=mask,
            pad_count=pad_count,
        )
        return self.align_microbatch(synthetic, rule)
