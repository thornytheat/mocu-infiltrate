"""Unit tests for sinter_stepper microbatch accumulation equivalence, clipping, and version guards."""

from __future__ import annotations

import unittest

from mocu_infiltrate.billet_loader import BilletLoaderService, BilletReading
from mocu_infiltrate.furnace_state import (
    FurnaceRuleVersion,
    FurnaceStateService,
    OptimisticLockError,
    VersionMismatchError,
)
from mocu_infiltrate.melt_aggregator import MeltAggregatorService
from mocu_infiltrate.porosity_align import PorosityAlignService
from mocu_infiltrate.sinter_stepper import ControlParams, SinterStepperService


def _mk_billets(n: int, iacs_offset: float = 3.5) -> list[BilletReading]:
    return [
        BilletReading(
            billet_sn=f"MCB-STP-{i:04d}",
            furnace_run="RUN-STP-01",
            tray_slot=f"T{(i % 3) + 1:02d}-S{i + 1:02d}",
            sample_ts=20_000 + i * 100,
            skeleton_porosity=0.29 + 0.005 * (i % 3),
            vacuum_pa=2.8 + 0.1 * (i % 4),
            soak_temp_c=1285.0 + float(i % 5),
            cu_mass_pct=25.5 + 0.3 * (i % 3),
            iacs_pct=42.5 + iacs_offset + 0.2 * (i % 4),
            sample_weight=1.0 + 0.2 * (i % 2),
        )
        for i in range(n)
    ]


class TestSinterStepper(unittest.TestCase):
    def setUp(self) -> None:
        self.loader = BilletLoaderService()
        self.aligner = PorosityAlignService()
        self.agg = MeltAggregatorService()
        self.state = FurnaceStateService(":memory:", bootstrap_default=True)
        self.stepper = SinterStepperService(self.state, self.agg)

    def tearDown(self) -> None:
        self.state.close()

    def test_microbatch_accumulation_with_clipping_matches_full_batch_exactly(self) -> None:
        rule = self.state.get_active_version()
        billets = _mk_billets(19, iacs_offset=4.2)
        init = ControlParams(0.15, -0.05, 0.08, -0.02)

        full_mb = self.loader.make_microbatches(billets, "RUN-STP-01", batch_size=19, pad_to_full=False)
        full_agg = self.agg.reduce_microbatch(self.aligner.align_microbatch(full_mb[0], rule))
        self.stepper.start_accumulator("RUN-STP-01")
        self.stepper.accumulate_microbatch(full_agg)
        rep_full = self.stepper.finalize_step("RUN-STP-01", furnace_cycle=4, initial_params=init, persist=False)

        micro_mbs = self.loader.make_microbatches(billets, "RUN-STP-01", batch_size=4, pad_to_full=True)
        self.stepper.start_accumulator("RUN-STP-01")
        for mb in micro_mbs:
            al = self.aligner.align_microbatch(mb, rule)
            self.stepper.accumulate_microbatch(self.agg.reduce_microbatch(al))
        rep_micro = self.stepper.finalize_step("RUN-STP-01", furnace_cycle=4, initial_params=init, persist=False)

        self.assertLess(rep_full.clip_factor, 1.0)
        self.assertEqual(rep_full.raw_grad, rep_micro.raw_grad)
        self.assertEqual(rep_full.clipped_grad, rep_micro.clipped_grad)
        self.assertEqual(rep_full.params_after, rep_micro.params_after)
        self.assertEqual(rep_full.digest_hex, rep_micro.digest_hex)

    def test_furnace_age_schedule_monotonically_decays_lr(self) -> None:
        rule = self.state.get_active_version()
        billets = _mk_billets(6, iacs_offset=1.0)
        mb = self.loader.make_microbatches(billets, "RUN-STP-01", batch_size=6)[0]
        agg = self.agg.reduce_microbatch(self.aligner.align_microbatch(mb, rule))

        lrs: list[float] = []
        for cyc in (0, 5, 20):
            self.stepper.start_accumulator("RUN-STP-01")
            self.stepper.accumulate_microbatch(agg)
            rep = self.stepper.finalize_step("RUN-STP-01", furnace_cycle=cyc, persist=False)
            lrs.append(rep.effective_lr)
        self.assertGreater(lrs[0], lrs[1])
        self.assertGreater(lrs[1], lrs[2])

    def test_zero_gradient_batch_handles_clipping_without_nan(self) -> None:
        rule = self.state.get_active_version()
        exact_target = [
            BilletReading("ZERO-1", "RUN-ZERO", "T01-S01", 1, 0.28, 2.5, 1280.0, 25.0, rule.target_iacs_pct),
        ]
        agg = self.agg.reduce_microbatch(self.aligner.align_raw_readings(exact_target, "RUN-ZERO", rule))
        self.stepper.start_accumulator("RUN-ZERO")
        self.stepper.accumulate_microbatch(agg)
        rep = self.stepper.finalize_step("RUN-ZERO", initial_params=ControlParams(), persist=False)
        self.assertEqual(rep.raw_grad_norm, 0.0)
        self.assertEqual(rep.clipped_grad, (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(rep.params_after, ControlParams())

    def test_checkpoint_persists_and_enforces_optimistic_lock(self) -> None:
        rule = self.state.get_active_version()
        agg = self.agg.reduce_microbatch(self.aligner.align_raw_readings(_mk_billets(5), "RUN-STP-01", rule))
        self.stepper.accumulate_microbatch(agg)
        r1 = self.stepper.finalize_step("RUN-STP-01", persist=True)
        self.assertEqual(r1.revision, 1)

        self.stepper.accumulate_microbatch(agg)
        with self.assertRaises(OptimisticLockError):
            self.stepper.finalize_step("RUN-STP-01", expected_revision=0, persist=True)

        r2 = self.stepper.finalize_step("RUN-STP-01", expected_revision=1, persist=True)
        self.assertEqual(r2.revision, 2)
        self.assertEqual(r2.step_index, 2)

    def test_stale_version_accumulator_rejected_after_version_swap(self) -> None:
        v1 = self.state.get_active_version()
        agg_v1 = self.agg.reduce_microbatch(self.aligner.align_raw_readings(_mk_billets(4), "RUN-STP-01", v1))
        self.stepper.accumulate_microbatch(agg_v1)

        self.state.register_version(FurnaceRuleVersion(version_id="v2.0-new", target_iacs_pct=43.0), activate=True)
        with self.assertRaises(VersionMismatchError):
            self.stepper.finalize_step("RUN-STP-01", persist=True)
        with self.assertRaises(VersionMismatchError):
            self.stepper.accumulate_microbatch(agg_v1)

    def test_clear_stale_accumulators_removes_inactive_version_entries(self) -> None:
        v1 = self.state.get_active_version()
        agg_v1 = self.agg.reduce_microbatch(self.aligner.align_raw_readings(_mk_billets(4), "RUN-STP-01", v1))
        self.stepper.accumulate_microbatch(agg_v1)
        self.state.register_version(FurnaceRuleVersion(version_id="v2.1-new"), activate=True)
        removed = self.stepper.clear_stale_accumulators()
        self.assertEqual(removed, ["RUN-STP-01"])
        self.assertIsNone(self.stepper.get_accumulator("RUN-STP-01"))


if __name__ == "__main__":
    unittest.main()
