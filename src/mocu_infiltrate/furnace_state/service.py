"""High-level service facade for furnace rule versioning, batch ledger, and checkpoints."""

from __future__ import annotations

import hashlib
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from .contracts import (
    BatchLedgerEntry,
    CheckpointRecord,
    FurnaceRuleVersion,
    QuarantineRecord,
    VersionMismatchError,
)
from .wal_repo import FurnaceWalRepository


class FurnaceStateService:
    """Manages active furnace infiltration versions, idempotent commits, and checkpoints."""

    def __init__(self, db_path: str | Path = ":memory:", bootstrap_default: bool = True) -> None:
        self._repo = FurnaceWalRepository(db_path=db_path)
        self._version_epoch = 1
        if bootstrap_default and self._repo.fetch_active_version() is None:
            self.register_version(
                FurnaceRuleVersion(
                    version_id="v1.0-mocu85",
                    created_ts=int(time.time() * 1000),
                    note="baseline Mo85Cu15 vacuum infiltration profile",
                ),
                activate=True,
            )

    @property
    def version_epoch(self) -> int:
        return self._version_epoch

    def journal_mode(self) -> str:
        return self._repo.journal_mode()

    def close(self) -> None:
        self._repo.close()

    def register_version(self, rule: FurnaceRuleVersion, activate: bool = False) -> FurnaceRuleVersion:
        created_ts = rule.created_ts if rule.created_ts > 0 else int(time.time() * 1000)
        stamped = replace(rule, active_flag=activate, rolled_back=False, created_ts=created_ts)
        saved = self._repo.upsert_version(stamped, activate=activate)
        if activate:
            self._version_epoch += 1
        return saved

    def get_active_version(self) -> FurnaceRuleVersion:
        active = self._repo.fetch_active_version()
        if active is None:
            raise VersionMismatchError("No active furnace rule version configured")
        return active

    def get_version(self, version_id: str) -> FurnaceRuleVersion:
        return self._repo.fetch_version(version_id)

    def list_versions(self) -> list[FurnaceRuleVersion]:
        return self._repo.list_versions()

    def assert_active_version(self, version_id: str) -> FurnaceRuleVersion:
        active = self.get_active_version()
        if active.version_id != version_id:
            raise VersionMismatchError(f"Stale rule version '{version_id}' rejected; active is '{active.version_id}'")
        return active

    def rollback_version(self, target_version_id: str, reason: str = "operator_rollback") -> tuple[str | None, FurnaceRuleVersion]:
        prev_id, restored = self._repo.rollback_to_version(target_version_id, reason)
        self._version_epoch += 1
        return prev_id, restored

    def commit_batch(
        self, batch_id: str, furnace_run: str, version_id: str, payload_digest: str,
        item_count: int, valid_count: int, summary: dict[str, Any],
        status: str = "COMMITTED", created_ts: int | None = None,
    ) -> BatchLedgerEntry:
        self.assert_active_version(version_id)
        ts = created_ts if created_ts is not None else int(time.time() * 1000)
        return self._repo.record_batch_idempotent(batch_id, furnace_run, version_id, payload_digest, item_count, valid_count, status, summary, ts)

    def mark_batch_retracted(self, batch_id: str) -> BatchLedgerEntry | None:
        return self._repo.update_batch_status(batch_id, "RETRACTED")

    def get_batch(self, batch_id: str) -> BatchLedgerEntry | None:
        return self._repo.fetch_batch(batch_id)

    def list_batches(self, furnace_run: str | None = None, status: str | None = None) -> list[BatchLedgerEntry]:
        return self._repo.list_batches(furnace_run=furnace_run, status=status)

    def save_checkpoint(
        self, checkpoint_key: str, furnace_run: str, version_id: str, expected_revision: int, step_index: int,
        param_vector: tuple[float, float, float, float], mean_iacs_str: str, var_iacs_str: str,
        digest_hex: str, updated_ts: int | None = None,
    ) -> CheckpointRecord:
        self.assert_active_version(version_id)
        ts = updated_ts if updated_ts is not None else int(time.time() * 1000)
        return self._repo.save_checkpoint_cas(
            checkpoint_key, furnace_run, version_id, expected_revision, step_index,
            param_vector, mean_iacs_str, var_iacs_str, digest_hex, ts,
        )

    def get_checkpoint(self, checkpoint_key: str) -> CheckpointRecord | None:
        return self._repo.fetch_checkpoint(checkpoint_key)

    def list_checkpoints(self, furnace_run: str | None = None) -> list[CheckpointRecord]:
        return self._repo.list_checkpoints(furnace_run=furnace_run)

    def record_quarantine(
        self, furnace_run: str, tray_slot: str, batch_id: str, version_id: str,
        reason: str, penalty_weight: float = 0.0, created_ts: int | None = None,
    ) -> QuarantineRecord:
        ts = created_ts if created_ts is not None else int(time.time() * 1000)
        qid = hashlib.sha256(f"{furnace_run}|{tray_slot}|{batch_id}|{version_id}|{reason}".encode("utf-8")).hexdigest()[:16]
        return self._repo.insert_quarantine(
            QuarantineRecord(qid, furnace_run, tray_slot, batch_id, version_id, reason, penalty_weight, ts)
        )

    def list_quarantines(self, furnace_run: str | None = None) -> list[QuarantineRecord]:
        return self._repo.list_quarantines(furnace_run=furnace_run)
