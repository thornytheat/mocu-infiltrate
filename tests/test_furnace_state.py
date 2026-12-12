"""Unit tests for furnace_state SQLite WAL persistence, idempotency, optimistic locks, and versions."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from mocu_infiltrate.furnace_state import (
    FurnaceRuleVersion,
    FurnaceStateService,
    IdempotencyConflictError,
    OptimisticLockError,
    UnknownVersionError,
    VersionMismatchError,
)


class TestFurnaceState(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = FurnaceStateService(":memory:", bootstrap_default=True)

    def tearDown(self) -> None:
        self.svc.close()

    def test_disk_database_enables_wal_journal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "furnace.sqlite3"
            disk_svc = FurnaceStateService(db_file, bootstrap_default=True)
            try:
                self.assertEqual(disk_svc.journal_mode(), "wal")
                self.assertEqual(disk_svc.get_active_version().version_id, "v1.0-mocu85")
            finally:
                disk_svc.close()

    def test_idempotent_batch_commit_replays_same_digest_and_rejects_conflict(self) -> None:
        v1 = self.svc.get_active_version().version_id
        first = self.svc.commit_batch(
            batch_id="batch-idem-1",
            furnace_run="RUN-FS-01",
            version_id=v1,
            payload_digest="aaa111",
            item_count=10,
            valid_count=10,
            summary={"mean": 42.5},
        )
        self.assertFalse(first.replayed)

        replay = self.svc.commit_batch(
            batch_id="batch-idem-1",
            furnace_run="RUN-FS-01",
            version_id=v1,
            payload_digest="aaa111",
            item_count=10,
            valid_count=10,
            summary={"mean": 42.5},
        )
        self.assertTrue(replay.replayed)
        self.assertEqual(replay.payload_digest, "aaa111")

        with self.assertRaises(IdempotencyConflictError):
            self.svc.commit_batch(
                batch_id="batch-idem-1",
                furnace_run="RUN-FS-01",
                version_id=v1,
                payload_digest="bbb222",
                item_count=10,
                valid_count=9,
                summary={"mean": 41.9},
            )

    def test_checkpoint_optimistic_lock_prevents_stale_overwrite(self) -> None:
        v1 = self.svc.get_active_version().version_id
        c1 = self.svc.save_checkpoint(
            checkpoint_key="ckpt:RUN-FS-01:v1",
            furnace_run="RUN-FS-01",
            version_id=v1,
            expected_revision=0,
            step_index=1,
            param_vector=(0.1, 0.2, 0.3, 0.4),
            mean_iacs_str="85/2",
            var_iacs_str="1/10",
            digest_hex="deadbeef",
        )
        self.assertEqual(c1.revision, 1)

        with self.assertRaises(OptimisticLockError):
            self.svc.save_checkpoint(
                checkpoint_key="ckpt:RUN-FS-01:v1",
                furnace_run="RUN-FS-01",
                version_id=v1,
                expected_revision=0,
                step_index=2,
                param_vector=(9.0, 9.0, 9.0, 9.0),
                mean_iacs_str="85/2",
                var_iacs_str="1/10",
                digest_hex="stale",
            )

        c2 = self.svc.save_checkpoint(
            checkpoint_key="ckpt:RUN-FS-01:v1",
            furnace_run="RUN-FS-01",
            version_id=v1,
            expected_revision=1,
            step_index=2,
            param_vector=(0.2, 0.3, 0.4, 0.5),
            mean_iacs_str="86/2",
            var_iacs_str="1/20",
            digest_hex="cafebabe",
        )
        self.assertEqual(c2.revision, 2)

    def test_version_activation_and_rollback_marks_previous_rolled_back(self) -> None:
        v1 = self.svc.get_active_version()
        epoch_before = self.svc.version_epoch
        v2 = self.svc.register_version(
            FurnaceRuleVersion(version_id="v2.0-mocu85", target_iacs_pct=43.0),
            activate=True,
        )
        self.assertEqual(self.svc.get_active_version().version_id, v2.version_id)
        self.assertGreater(self.svc.version_epoch, epoch_before)

        prev_id, restored = self.svc.rollback_version(v1.version_id, reason="eddy_alert")
        self.assertEqual(prev_id, v2.version_id)
        self.assertEqual(restored.version_id, v1.version_id)
        self.assertTrue(self.svc.get_version(v2.version_id).rolled_back)

    def test_stale_version_commit_is_rejected(self) -> None:
        v1 = self.svc.get_active_version().version_id
        self.svc.register_version(FurnaceRuleVersion(version_id="v2.0-live"), activate=True)
        with self.assertRaises(VersionMismatchError):
            self.svc.commit_batch(
                batch_id="stale-b1",
                furnace_run="RUN-FS-02",
                version_id=v1,
                payload_digest="xyz",
                item_count=4,
                valid_count=4,
                summary={},
            )

    def test_unknown_version_rollback_raises(self) -> None:
        with self.assertRaises(UnknownVersionError):
            self.svc.rollback_version("v9.9-missing")

    def test_quarantine_records_persist_and_filter_by_run(self) -> None:
        v1 = self.svc.get_active_version().version_id
        self.svc.record_quarantine("RUN-A", "T04-S01", "b1", v1, "UNDER_INFILTRATED", 0.0)
        self.svc.record_quarantine("RUN-B", "T02-S03", "b2", v1, "HIGH_SPREAD", 0.25)
        self.assertEqual(len(self.svc.list_quarantines("RUN-A")), 1)
        self.assertEqual(len(self.svc.list_quarantines()), 2)


if __name__ == "__main__":
    unittest.main()
