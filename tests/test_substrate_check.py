"""Unit tests for substrate_check reconciliation, five-mode replay, and O(N) benchmark."""

from __future__ import annotations

import unittest

from mocu_infiltrate.billet_loader import FurnaceWindow
from mocu_infiltrate.substrate_check import SubstrateCheckService


class TestSubstrateCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.checker = SubstrateCheckService()

    def tearDown(self) -> None:
        self.checker.state.close()

    def test_reconcile_batch_matches_pre_and_post_counts_and_mean(self) -> None:
        billets = self.checker.build_sample_billets("RUN-SUB-01", count=24, include_faults=True)
        rep = self.checker.reconcile_batch(
            readings=billets,
            furnace_run="RUN-SUB-01",
            batch_id="batch-sub-001",
            batch_size=6,
        )
        self.assertEqual(rep.input_total, 26)
        self.assertEqual(rep.valid_count, 24)
        self.assertEqual(rep.sentinel_fault_count, 2)
        self.assertTrue(rep.pre_post_count_match)
        self.assertLess(rep.pre_post_mean_diff, 1e-8)
        self.assertEqual(rep.checkpoint_revision, 1)
        self.assertFalse(rep.replayed)

    def test_reconcile_batch_idempotent_replay_does_not_advance_checkpoint(self) -> None:
        billets = self.checker.build_sample_billets("RUN-SUB-02", count=16, include_faults=False)
        first = self.checker.reconcile_batch(billets, "RUN-SUB-02", "batch-dup-01", batch_size=4)
        second = self.checker.reconcile_batch(billets, "RUN-SUB-02", "batch-dup-01", batch_size=4)
        self.assertFalse(first.replayed)
        self.assertTrue(second.replayed)
        self.assertEqual(first.reconcile_digest, second.reconcile_digest)
        self.assertEqual(first.checkpoint_revision, second.checkpoint_revision)

    def test_reconcile_batch_flags_under_infiltrated_tray_quarantine(self) -> None:
        billets = self.checker.build_sample_billets(
            "RUN-SUB-03",
            count=24,
            include_faults=False,
            include_under_infiltrated_tray=True,
        )
        rep = self.checker.reconcile_batch(billets, "RUN-SUB-03", "batch-quar-01", batch_size=6)
        self.assertTrue(any(slot.startswith("T04-") for slot in rep.quarantined_trays))

    def test_reconcile_batch_respects_half_open_furnace_window(self) -> None:
        base_ts = 1_765_400_000_000
        billets = self.checker.build_sample_billets(
            "RUN-SUB-WIN",
            count=10,
            base_ts=base_ts,
            include_faults=False,
        )
        win = FurnaceWindow("RUN-SUB-WIN", start_ts=base_ts, end_ts=base_ts + 5000)
        rep = self.checker.reconcile_batch(billets, "RUN-SUB-WIN", "batch-win-01", window=win)
        self.assertEqual(rep.valid_count, 5)
        self.assertEqual(rep.input_total, 5)

    def test_five_mode_replay_has_zero_drift_and_rejects_stale_version(self) -> None:
        replay = self.checker.run_five_mode_replay(furnace_run="RUN-SUB-REPLAY")
        self.assertEqual(len(replay.snapshots), 5)
        self.assertTrue(replay.all_digests_match)
        self.assertEqual(replay.max_mean_diff, 0.0)
        self.assertEqual(replay.max_var_diff, 0.0)
        self.assertEqual(replay.max_param_diff, 0.0)
        self.assertTrue(replay.stale_version_rejected)
        self.assertIn("RUN-SUB-REPLAY", replay.rollback_purged_runs)

    def test_scaling_benchmark_reports_positive_throughput_and_memory(self) -> None:
        bench = self.checker.run_scaling_benchmark(items=200, batch_size=25)
        self.assertEqual(bench.items, 200)
        self.assertGreater(bench.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(bench.p95_batch_latency_ms, 0.0)
        self.assertGreater(bench.peak_memory_kb, 0.0)
        self.assertEqual(len(bench.digest_hex), 64)


if __name__ == "__main__":
    unittest.main()
