"""End-to-end reconciliation, five-mode equivalence replay, and O(N) benchmark service."""

from __future__ import annotations

import math
import time
import tracemalloc
from typing import Sequence

from ..billet_loader.contracts import BilletReading, FurnaceWindow
from ..billet_loader.service import BilletLoaderService
from ..conduct_filter.service import ConductFilterService
from ..furnace_state.contracts import FurnaceRuleVersion, VersionMismatchError
from ..furnace_state.service import FurnaceStateService
from ..melt_aggregator.service import MeltAggregatorService
from ..porosity_align.service import PorosityAlignService
from ..sinter_stepper.contracts import ControlParams
from ..sinter_stepper.service import SinterStepperService
from .contracts import BenchmarkReport, FiveModeReplayReport, ModeSnapshot, ReconcileReport


class SubstrateCheckService:
    """Orchestrates end-to-end Mo-Cu billet reconciliation, five-mode replay, and O(N) benchmarks."""

    def __init__(
        self,
        state_service: FurnaceStateService | None = None,
        loader_service: BilletLoaderService | None = None,
        align_service: PorosityAlignService | None = None,
        aggregator_service: MeltAggregatorService | None = None,
        stepper_service: SinterStepperService | None = None,
        filter_service: ConductFilterService | None = None,
    ) -> None:
        self.state = state_service if state_service is not None else FurnaceStateService(":memory:")
        self.loader = loader_service if loader_service is not None else BilletLoaderService()
        self.aligner = align_service if align_service is not None else PorosityAlignService()
        self.aggregator = aggregator_service if aggregator_service is not None else MeltAggregatorService()
        self.stepper = stepper_service if stepper_service is not None else SinterStepperService(self.state, self.aggregator)
        self.filter = filter_service if filter_service is not None else ConductFilterService(self.state, self.stepper)

    def build_sample_billets(
        self,
        furnace_run: str = "RUN-MOCU-2612-A",
        count: int = 48,
        base_ts: int = 1_765_400_000_000,
        include_faults: bool = True,
        include_under_infiltrated_tray: bool = False,
    ) -> list[BilletReading]:
        """Generate deterministic realistic Mo-Cu vacuum infiltration readings across 4 graphite trays."""
        readings: list[BilletReading] = []
        trays = ("T01", "T02", "T03", "T04")
        for idx in range(count):
            tray = trays[idx % 4]
            wave, cos_w = math.sin(idx * 0.41), math.cos(idx * 0.27)
            cu_pct = 18.4 + 0.3 * cos_w if (include_under_infiltrated_tray and tray == "T04") else 25.1 + 0.9 * cos_w
            iacs = 37.8 + 0.2 * wave if (include_under_infiltrated_tray and tray == "T04") else 42.55 + 0.42 * wave + 0.18 * cos_w
            readings.append(
                BilletReading(
                    f"MCB-{furnace_run[-4:]}-{idx + 1:05d}", furnace_run, f"{tray}-S{(idx // 4) + 1:02d}",
                    base_ts + idx * 1000, round(0.278 + 0.014 * wave, 6), round(2.4 + 0.35 * cos_w, 6),
                    round(1281.0 + 5.5 * wave, 4), round(cu_pct, 4), round(iacs, 6), False, round(1.0 + 0.25 * (idx % 3), 4),
                )
            )
        if include_faults:
            readings.extend([
                BilletReading(f"MCB-{furnace_run[-4:]}-FAULT-TC", furnace_run, "T02-S99", base_ts + count * 1000, 0.28, 2.3, -999.0, 25.0, 42.1),
                BilletReading(f"MCB-{furnace_run[-4:]}-FAULT-VAC", furnace_run, "T03-S99", base_ts + (count + 1) * 1000, 0.28, -5.0, 1280.0, 25.0, float("nan")),
            ])
        return readings

    def reconcile_batch(
        self, readings: Sequence[BilletReading], furnace_run: str, batch_id: str,
        batch_size: int = 8, furnace_cycle: int = 0, window: FurnaceWindow | None = None,
    ) -> ReconcileReport:
        """Execute full pipeline on a batch and emit a pre-vs-post exact reconciliation report."""
        rule = self.state.get_active_version()
        scoped = self.loader.filter_window(readings, window)[0] if window is not None else list(readings)
        microbatches = self.loader.make_microbatches(scoped, furnace_run, batch_size=batch_size, pad_to_full=True)
        aligned_batches = self.aligner.align_sequence(microbatches, rule)
        agg, est = self.aggregator.reduce_microbatches(aligned_batches, furnace_run, rule.version_id)

        tray_map = self.aggregator.group_by_tray(aligned_batches, furnace_run, rule.version_id)
        tray_audits, _ = self.filter.audit_and_quarantine_trays(batch_id, furnace_run, rule.version_id, tray_map)
        quarantined_trays = tuple(a.tray_slot for a in tray_audits if a.quarantined)

        entry, decision = self.filter.commit_audited_batch(
            batch_id, self.loader.payload_digest(scoped), len(scoped), agg, est, list(quarantined_trays)
        )
        if not entry.replayed and est.valid_count > 0:
            self.stepper.start_accumulator(furnace_run)
            for aligned_mb in aligned_batches:
                self.stepper.accumulate_microbatch(self.aggregator.reduce_microbatch(aligned_mb))
            ckpt_rev = self.stepper.finalize_step(furnace_run, furnace_cycle=furnace_cycle, persist=True).revision
        else:
            existing_ckpt = self.state.get_checkpoint(self.stepper.checkpoint_key(furnace_run, rule.version_id))
            ckpt_rev = existing_ckpt.revision if existing_ckpt is not None else 0

        padded_total = sum(mb.sentinel_report.padded_slots for mb in aligned_batches)
        fault_total = sum(mb.sentinel_report.sentinel_fault_slots for mb in aligned_batches)
        valid_billets = [b for mb in aligned_batches for b in mb.valid_billets]
        ref_weight = sum(b.effective_weight for b in valid_billets)
        ref_mean = sum(b.effective_weight * b.iacs_pct for b in valid_billets) / ref_weight if ref_weight > 0.0 else 0.0

        return ReconcileReport(
            batch_id, furnace_run, rule.version_id, len(scoped), est.valid_count, padded_total, fault_total,
            quarantined_trays, decision.status, est.mean_iacs_pct, est.var_iacs_pct, est.std_iacs_pct,
            est.uniformity_cv, est.mean_iacs_exact, len(valid_billets) == est.valid_count,
            abs(ref_mean - est.mean_iacs_pct), est.digest_hex, ckpt_rev, entry.replayed,
        )

    def _run_mode_snapshot(self, mode_name: str, microbatches_seq: Sequence, furnace_run: str, rule: FurnaceRuleVersion) -> ModeSnapshot:
        aligned = self.aligner.align_sequence(microbatches_seq, rule)
        local_state = FurnaceStateService(":memory:", bootstrap_default=False)
        local_state.register_version(rule, activate=True)
        local_stepper = SinterStepperService(local_state, self.aggregator)
        local_stepper.start_accumulator(furnace_run)
        partials = []
        for mb in aligned:
            p = self.aggregator.reduce_microbatch(mb)
            partials.append(p)
            local_stepper.accumulate_microbatch(p)
        est = self.aggregator.estimate(self.aggregator.merge_aggregates(partials, furnace_run, rule.version_id))
        step = local_stepper.finalize_step(furnace_run, furnace_cycle=3, initial_params=ControlParams(0.1, -0.05, 0.02, 0.04), persist=False)
        local_state.close()
        return ModeSnapshot(mode_name, est.valid_count, est.mean_iacs_pct, est.var_iacs_pct, est.mean_iacs_exact, est.var_iacs_exact, step.params_after.as_tuple(), est.digest_hex)

    def run_five_mode_replay(self, readings: Sequence[BilletReading] | None = None, furnace_run: str = "RUN-REPLAY-01") -> FiveModeReplayReport:
        """Verify bit-identical equivalence across 5 batching/sharding modes plus rollback isolation."""
        rule = self.state.get_active_version()
        data = list(readings) if readings is not None else self.build_sample_billets(furnace_run=furnace_run, count=43, include_faults=True)
        shuffled = self.loader.deterministic_shuffle(data, seed=91705)
        shards = self.loader.shard_billets(shuffled, furnace_run, num_shards=4, batch_size=6, pad_to_full=True)
        m_micro = self.loader.make_microbatches(data, furnace_run, batch_size=7, pad_to_full=True)
        snapshots = (
            self._run_mode_snapshot("single_item", self.loader.make_microbatches(data, furnace_run, 1, pad_to_full=False), furnace_run, rule),
            self._run_mode_snapshot("microbatch", m_micro, furnace_run, rule),
            self._run_mode_snapshot("full_batch", self.loader.make_microbatches(data, furnace_run, max(len(data), 1), pad_to_full=False), furnace_run, rule),
            self._run_mode_snapshot("shuffled_order", self.loader.make_microbatches(shuffled, furnace_run, 5, pad_to_full=True), furnace_run, rule),
            self._run_mode_snapshot("multi_shard_padded", [self.loader.inject_extra_padding(mb, 2) for p in shards for mb in p.microbatches], furnace_run, rule),
        )
        ref = snapshots[0]
        iso_state = FurnaceStateService(":memory:", bootstrap_default=True)
        v1 = iso_state.get_active_version()
        v2 = iso_state.register_version(FurnaceRuleVersion("v2.0-mocu85-hot", target_iacs_pct=43.2, temp_center_c=1295.0, lr_base=0.06, clip_norm=1.2, drift_tol_iacs=1.0), activate=True)
        iso_stepper = SinterStepperService(iso_state, self.aggregator)
        iso_filter = ConductFilterService(iso_state, iso_stepper)
        v2_agg = self.aggregator.reduce_microbatch(self.aligner.align_microbatch(m_micro[0], v2))
        iso_stepper.accumulate_microbatch(v2_agg)
        rb_report = iso_filter.rollback_and_isolate(v1.version_id, reason="fault_replay_drill")
        stale_rejected = False
        try:
            iso_stepper.accumulate_microbatch(v2_agg)
        except VersionMismatchError:
            stale_rejected = True
        iso_state.close()

        return FiveModeReplayReport(
            furnace_run, rule.version_id, snapshots,
            all(s.digest_hex == ref.digest_hex for s in snapshots),
            max(abs(s.mean_iacs_pct - ref.mean_iacs_pct) for s in snapshots),
            max(abs(s.var_iacs_pct - ref.var_iacs_pct) for s in snapshots),
            max(abs(s.params_after[i] - ref.params_after[i]) for s in snapshots for i in range(4)),
            stale_rejected, rb_report.purged_accumulator_runs,
        )

    def _bench_pass(self, items: int, batch_size: int) -> tuple[float, list[float], str]:
        rule = self.state.get_active_version()
        run_id = f"RUN-BENCH-{items}"
        mbs = self.loader.make_microbatches(self.build_sample_billets(run_id, count=items, include_faults=False), run_id, batch_size, pad_to_full=True)
        latencies_ms: list[float] = []
        partials = []
        t0 = time.perf_counter()
        for mb in mbs:
            b0 = time.perf_counter()
            partials.append(self.aggregator.reduce_microbatch(self.aligner.align_microbatch(mb, rule)))
            latencies_ms.append((time.perf_counter() - b0) * 1000.0)
        est = self.aggregator.estimate(self.aggregator.merge_aggregates(partials, run_id, rule.version_id))
        return (time.perf_counter() - t0) * 1000.0, latencies_ms, est.digest_hex

    def run_scaling_benchmark(self, items: int = 1000, batch_size: int = 32) -> BenchmarkReport:
        """Measure throughput, P95 batch latency, peak memory KB, and O(N) scaling ratio."""
        half_n = max(items // 2, 1)
        half_ms, _, _ = self._bench_pass(half_n, batch_size)
        full_ms, latencies, digest_hex = self._bench_pass(items, batch_size)
        tracemalloc.start()
        try:
            self._bench_pass(items, batch_size)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        sorted_lat = sorted(latencies) if latencies else [0.0]
        p95_idx = min(int(math.ceil(0.95 * len(sorted_lat))) - 1, len(sorted_lat) - 1)
        return BenchmarkReport(
            items, batch_size, full_ms, items / max(full_ms / 1000.0, 1e-6),
            sorted_lat[max(p95_idx, 0)], peak_bytes / 1024.0, half_ms, full_ms / max(half_ms, 1e-6), digest_hex,
        )
