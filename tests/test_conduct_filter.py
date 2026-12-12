"""Unit tests for conduct_filter drift gating, tray quarantine, late retraction, and rollback."""

from __future__ import annotations

import unittest

from mocu_infiltrate.billet_loader import BilletLoaderService, BilletReading
from mocu_infiltrate.conduct_filter import ConductFilterService
from mocu_infiltrate.furnace_state import (
    FurnaceRuleVersion,
    FurnaceStateService,
    VersionMismatchError,
)
from mocu_infiltrate.melt_aggregator import MeltAggregatorService
from mocu_infiltrate.porosity_align import PorosityAlignService
from mocu_infiltrate.sinter_stepper import SinterStepperService


def _tray_billets(
    prefix: str,
    tray: str,
    iacs_values: list[float],
    run_id: str = "RUN-CF-01",
) -> list[BilletReading]:
    return [
        BilletReading(
            billet_sn=f"{prefix}-{idx:03d}",
            furnace_run=run_id,
            tray_slot=tray,
            sample_ts=30_000 + idx * 10,
            skeleton_porosity=0.28,
            vacuum_pa=2.5,
            soak_temp_c=1280.0,
            cu_mass_pct=25.0,
            iacs_pct=val,
        )
        for idx, val in enumerate(iacs_values)
    ]


class TestConductFilter(unittest.TestCase):
    def setUp(self) -> None:
        self.loader = BilletLoaderService()
        self.aligner = PorosityAlignService()
        self.agg = MeltAggregatorService()
        self.state = FurnaceStateService(":memory:", bootstrap_default=True)
        self.stepper = SinterStepperService(self.state, self.agg)
        self.flt = ConductFilterService(self.state, self.stepper)

    def tearDown(self) -> None:
        self.state.close()

    def test_in_tolerance_batch_is_accepted(self) -> None:
        rule = self.state.get_active_version()
        billets = _tray_billets("OK", "T01-S01", [42.3, 42.6, 42.4, 42.7])
        al = self.aligner.align_raw_readings(billets, "RUN-CF-01", rule)
        agg = self.agg.reduce_microbatch(al)
        est = self.agg.estimate(agg)
        decision = self.flt.evaluate_drift(est)
        self.assertEqual(decision.status, "ACCEPT")
        self.assertEqual(decision.reasons, ())

    def test_severe_mean_drift_triggers_quarantine_verdict(self) -> None:
        rule = self.state.get_active_version()
        billets = _tray_billets("LOW", "T02-S01", [38.2, 38.4, 38.1, 38.3])
        al = self.aligner.align_raw_readings(billets, "RUN-CF-01", rule)
        agg = self.agg.reduce_microbatch(al)
        est = self.agg.estimate(agg)
        entry, decision = self.flt.commit_audited_batch(
            batch_id="batch-low-01",
            payload_digest=self.loader.payload_digest(billets),
            item_count=len(billets),
            aggregate=agg,
            estimate=est,
        )
        self.assertEqual(decision.status, "QUARANTINE_DRIFT")
        self.assertEqual(entry.status, "QUARANTINED")

    def test_under_infiltrated_tray_is_quarantined_and_persisted(self) -> None:
        rule = self.state.get_active_version()
        billets = (
            _tray_billets("G", "T01-S01", [42.4, 42.6, 42.5])
            + _tray_billets("BAD", "T04-S01", [37.5, 37.8, 37.6])
        )
        al = self.aligner.align_raw_readings(billets, "RUN-CF-01", rule)
        tray_map = self.agg.group_by_tray([al], "RUN-CF-01", rule.version_id)
        audits, logged = self.flt.audit_and_quarantine_trays(
            batch_id="batch-tray-01",
            furnace_run="RUN-CF-01",
            version_id=rule.version_id,
            tray_map=tray_map,
        )
        by_slot = {a.tray_slot: a for a in audits}
        self.assertFalse(by_slot["T01-S01"].quarantined)
        self.assertTrue(by_slot["T04-S01"].quarantined)
        self.assertEqual(by_slot["T04-S01"].penalty_weight, 0.0)
        self.assertEqual(len(logged), 1)
        self.assertEqual(len(self.state.list_quarantines("RUN-CF-01")), 1)

    def test_late_batch_retraction_restores_exact_remaining_mean_without_residual(self) -> None:
        rule = self.state.get_active_version()
        b1 = _tray_billets("B1", "T01-S01", [42.0, 43.0])
        b2 = _tray_billets("B2", "T02-S01", [41.5, 42.5, 43.5])
        al1 = self.aligner.align_raw_readings(b1, "RUN-CF-01", rule)
        al2 = self.aligner.align_raw_readings(b2, "RUN-CF-01", rule)
        agg1 = self.agg.reduce_microbatch(al1)
        agg2 = self.agg.reduce_microbatch(al2)
        est1 = self.agg.estimate(agg1)
        est2 = self.agg.estimate(agg2)

        self.flt.commit_audited_batch("b-keep", self.loader.payload_digest(b1), len(b1), agg1, est1)
        self.flt.commit_audited_batch("b-late", self.loader.payload_digest(b2), len(b2), agg2, est2)

        receipt = self.flt.retract_late_batch("b-late")
        self.assertEqual(receipt.remaining_batch_count, 1)
        self.assertEqual(receipt.remaining_valid_count, 2)
        self.assertEqual(receipt.recomputed_mean_exact, est1.mean_iacs_exact)
        self.assertAlmostEqual(receipt.recomputed_mean_iacs_pct, est1.mean_iacs_pct, places=12)
        self.assertAlmostEqual(receipt.recomputed_var_iacs_pct, est1.var_iacs_pct, places=12)

    def test_rollback_and_isolate_purges_inflight_accumulators_and_blocks_dirty_batches(self) -> None:
        v1 = self.state.get_active_version()
        v2 = self.state.register_version(
            FurnaceRuleVersion(version_id="v2.0-candidate", target_iacs_pct=43.5),
            activate=True,
        )
        billets = _tray_billets("V2", "T01-S01", [43.4, 43.6])
        al_v2 = self.aligner.align_raw_readings(billets, "RUN-CF-01", v2)
        agg_v2 = self.agg.reduce_microbatch(al_v2)
        est_v2 = self.agg.estimate(agg_v2)
        self.stepper.accumulate_microbatch(agg_v2)

        rb = self.flt.rollback_and_isolate(v1.version_id, reason="post_soak_drift")
        self.assertEqual(rb.previous_version_id, v2.version_id)
        self.assertEqual(rb.active_version_id, v1.version_id)
        self.assertEqual(rb.purged_accumulator_runs, ("RUN-CF-01",))

        with self.assertRaises(VersionMismatchError):
            self.flt.commit_audited_batch("dirty-v2", self.loader.payload_digest(billets), len(billets), agg_v2, est_v2)

    def test_retract_unknown_batch_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            self.flt.retract_late_batch("nonexistent-batch-id")


if __name__ == "__main__":
    unittest.main()
