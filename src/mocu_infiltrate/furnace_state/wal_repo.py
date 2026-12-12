"""SQLite WAL repository kernel for furnace versions, batch ledger, and checkpoints."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from .contracts import (
    BatchLedgerEntry,
    CheckpointRecord,
    FurnaceRuleVersion,
    IdempotencyConflictError,
    OptimisticLockError,
    QuarantineRecord,
    UnknownVersionError,
)

SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS furnace_rule_versions ("
    "version_id TEXT PRIMARY KEY, config_json TEXT NOT NULL, active_flag INTEGER NOT NULL DEFAULT 0, "
    "rolled_back INTEGER NOT NULL DEFAULT 0, created_ts INTEGER NOT NULL, note TEXT NOT NULL DEFAULT '');"
    "CREATE TABLE IF NOT EXISTS billet_batch_ledger ("
    "batch_id TEXT PRIMARY KEY, furnace_run TEXT NOT NULL, version_id TEXT NOT NULL, payload_digest TEXT NOT NULL, "
    "item_count INTEGER NOT NULL, valid_count INTEGER NOT NULL, status TEXT NOT NULL, summary_json TEXT NOT NULL, created_ts INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS furnace_checkpoints ("
    "checkpoint_key TEXT PRIMARY KEY, furnace_run TEXT NOT NULL, version_id TEXT NOT NULL, revision INTEGER NOT NULL, "
    "step_index INTEGER NOT NULL, param_vector_json TEXT NOT NULL, mean_iacs_str TEXT NOT NULL, var_iacs_str TEXT NOT NULL, "
    "digest_hex TEXT NOT NULL, updated_ts INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS tray_quarantine_log ("
    "quarantine_id TEXT PRIMARY KEY, furnace_run TEXT NOT NULL, tray_slot TEXT NOT NULL, batch_id TEXT NOT NULL, "
    "version_id TEXT NOT NULL, reason TEXT NOT NULL, penalty_weight REAL NOT NULL, created_ts INTEGER NOT NULL);"
)


class FurnaceWalRepository:
    """Low-level SQLite WAL store supporting both disk paths and :memory:."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._conn.execute("PRAGMA synchronous = NORMAL;")
        if self.db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL;")
        self._conn.executescript(SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def journal_mode(self) -> str:
        row = self._conn.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]).lower() if row else "unknown"

    def _to_ver(self, r: sqlite3.Row) -> FurnaceRuleVersion:
        cfg = json.loads(r["config_json"])
        cfg.update(version_id=str(r["version_id"]), active_flag=bool(r["active_flag"]), rolled_back=bool(r["rolled_back"]), created_ts=int(r["created_ts"]), note=str(r["note"]))
        return FurnaceRuleVersion(**cfg)

    def _to_batch(self, r: sqlite3.Row, replayed: bool = False) -> BatchLedgerEntry:
        return BatchLedgerEntry(r["batch_id"], r["furnace_run"], r["version_id"], r["payload_digest"], int(r["item_count"]), int(r["valid_count"]), str(r["status"]), json.loads(r["summary_json"]), int(r["created_ts"]), replayed)

    def _to_ckpt(self, r: sqlite3.Row) -> CheckpointRecord:
        v = json.loads(r["param_vector_json"])
        return CheckpointRecord(r["checkpoint_key"], r["furnace_run"], r["version_id"], int(r["revision"]), int(r["step_index"]), (float(v[0]), float(v[1]), float(v[2]), float(v[3])), str(r["mean_iacs_str"]), str(r["var_iacs_str"]), str(r["digest_hex"]), int(r["updated_ts"]))

    def upsert_version(self, rule: FurnaceRuleVersion, activate: bool) -> FurnaceRuleVersion:
        cfg = json.dumps(rule.to_dict(), sort_keys=True)
        with self._conn:
            if activate:
                self._conn.execute("UPDATE furnace_rule_versions SET active_flag = 0")
            self._conn.execute(
                "INSERT INTO furnace_rule_versions VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(version_id) DO UPDATE SET config_json=excluded.config_json, "
                "active_flag=CASE WHEN ? THEN 1 ELSE furnace_rule_versions.active_flag END, rolled_back=0, note=excluded.note",
                (rule.version_id, cfg, int(activate), int(rule.rolled_back), rule.created_ts, rule.note, int(activate)),
            )
        return self.fetch_version(rule.version_id)

    def fetch_version(self, version_id: str) -> FurnaceRuleVersion:
        row = self._conn.execute("SELECT * FROM furnace_rule_versions WHERE version_id = ?", (version_id,)).fetchone()
        if row is None:
            raise UnknownVersionError(f"Unknown furnace rule version: {version_id}")
        return self._to_ver(row)

    def fetch_active_version(self) -> FurnaceRuleVersion | None:
        row = self._conn.execute("SELECT * FROM furnace_rule_versions WHERE active_flag = 1 LIMIT 1").fetchone()
        return self._to_ver(row) if row is not None else None

    def list_versions(self) -> list[FurnaceRuleVersion]:
        return [self._to_ver(r) for r in self._conn.execute("SELECT * FROM furnace_rule_versions ORDER BY created_ts ASC, version_id ASC").fetchall()]

    def rollback_to_version(self, target_version_id: str, reason: str) -> tuple[str | None, FurnaceRuleVersion]:
        with self._conn:
            if self._conn.execute("SELECT 1 FROM furnace_rule_versions WHERE version_id = ?", (target_version_id,)).fetchone() is None:
                raise UnknownVersionError(f"Cannot rollback to unknown version: {target_version_id}")
            cur = self._conn.execute("SELECT version_id FROM furnace_rule_versions WHERE active_flag = 1 LIMIT 1").fetchone()
            prev_id = str(cur["version_id"]) if cur is not None else None
            if prev_id is not None and prev_id != target_version_id:
                self._conn.execute("UPDATE furnace_rule_versions SET active_flag = 0, rolled_back = 1, note = ? WHERE version_id = ?", (f"rolled_back: {reason}", prev_id))
            else:
                self._conn.execute("UPDATE furnace_rule_versions SET active_flag = 0")
            self._conn.execute("UPDATE furnace_rule_versions SET active_flag = 1, rolled_back = 0 WHERE version_id = ?", (target_version_id,))
        return prev_id, self.fetch_version(target_version_id)

    def record_batch_idempotent(
        self, batch_id: str, furnace_run: str, version_id: str, payload_digest: str,
        item_count: int, valid_count: int, status: str, summary: dict[str, Any], created_ts: int,
    ) -> BatchLedgerEntry:
        with self._conn:
            existing = self._conn.execute("SELECT * FROM billet_batch_ledger WHERE batch_id = ?", (batch_id,)).fetchone()
            if existing is not None:
                if existing["payload_digest"] != payload_digest:
                    raise IdempotencyConflictError(f"Batch {batch_id} digest mismatch: {existing['payload_digest']} vs {payload_digest}")
                return self._to_batch(existing, replayed=True)
            self._conn.execute(
                "INSERT INTO billet_batch_ledger VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (batch_id, furnace_run, version_id, payload_digest, item_count, valid_count, status, json.dumps(summary, sort_keys=True), created_ts),
            )
        return BatchLedgerEntry(batch_id, furnace_run, version_id, payload_digest, item_count, valid_count, status, dict(summary), created_ts, False)

    def update_batch_status(self, batch_id: str, status: str) -> BatchLedgerEntry | None:
        with self._conn:
            if self._conn.execute("UPDATE billet_batch_ledger SET status = ? WHERE batch_id = ?", (status, batch_id)).rowcount == 0:
                return None
        return self.fetch_batch(batch_id)

    def fetch_batch(self, batch_id: str) -> BatchLedgerEntry | None:
        row = self._conn.execute("SELECT * FROM billet_batch_ledger WHERE batch_id = ?", (batch_id,)).fetchone()
        return self._to_batch(row) if row is not None else None

    def list_batches(self, furnace_run: str | None = None, status: str | None = None) -> list[BatchLedgerEntry]:
        clauses = ([f"furnace_run = ?"] if furnace_run is not None else []) + ([f"status = ?"] if status is not None else [])
        params = tuple(x for x in (furnace_run, status) if x is not None)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return [self._to_batch(r) for r in self._conn.execute(f"SELECT * FROM billet_batch_ledger {where} ORDER BY created_ts ASC, batch_id ASC", params).fetchall()]

    def save_checkpoint_cas(
        self, checkpoint_key: str, furnace_run: str, version_id: str, expected_revision: int, step_index: int,
        param_vector: tuple[float, float, float, float], mean_iacs_str: str, var_iacs_str: str, digest_hex: str, updated_ts: int,
    ) -> CheckpointRecord:
        vec_json = json.dumps(list(param_vector))
        with self._conn:
            existing = self._conn.execute("SELECT revision FROM furnace_checkpoints WHERE checkpoint_key = ?", (checkpoint_key,)).fetchone()
            if existing is None:
                if expected_revision != 0:
                    raise OptimisticLockError(f"Checkpoint {checkpoint_key} missing; expected rev {expected_revision}")
                new_rev = 1
                self._conn.execute(
                    "INSERT INTO furnace_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (checkpoint_key, furnace_run, version_id, new_rev, step_index, vec_json, mean_iacs_str, var_iacs_str, digest_hex, updated_ts),
                )
            else:
                new_rev = expected_revision + 1
                cur = self._conn.execute(
                    "UPDATE furnace_checkpoints SET furnace_run=?, version_id=?, revision=?, step_index=?, "
                    "param_vector_json=?, mean_iacs_str=?, var_iacs_str=?, digest_hex=?, updated_ts=? "
                    "WHERE checkpoint_key=? AND revision=?",
                    (furnace_run, version_id, new_rev, step_index, vec_json, mean_iacs_str, var_iacs_str, digest_hex, updated_ts, checkpoint_key, expected_revision),
                )
                if cur.rowcount == 0:
                    raise OptimisticLockError(f"Checkpoint {checkpoint_key} rev conflict: expected {expected_revision}, actual {int(existing['revision'])}")
        return CheckpointRecord(checkpoint_key, furnace_run, version_id, new_rev, step_index, param_vector, mean_iacs_str, var_iacs_str, digest_hex, updated_ts)

    def fetch_checkpoint(self, checkpoint_key: str) -> CheckpointRecord | None:
        row = self._conn.execute("SELECT * FROM furnace_checkpoints WHERE checkpoint_key = ?", (checkpoint_key,)).fetchone()
        return self._to_ckpt(row) if row is not None else None

    def list_checkpoints(self, furnace_run: str | None = None) -> list[CheckpointRecord]:
        sql = "SELECT * FROM furnace_checkpoints WHERE furnace_run = ? ORDER BY updated_ts DESC" if furnace_run else "SELECT * FROM furnace_checkpoints ORDER BY updated_ts DESC"
        return [self._to_ckpt(r) for r in self._conn.execute(sql, (furnace_run,) if furnace_run else ()).fetchall()]

    def insert_quarantine(self, rec: QuarantineRecord) -> QuarantineRecord:
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO tray_quarantine_log VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (rec.quarantine_id, rec.furnace_run, rec.tray_slot, rec.batch_id, rec.version_id, rec.reason, rec.penalty_weight, rec.created_ts),
            )
        return rec

    def list_quarantines(self, furnace_run: str | None = None) -> list[QuarantineRecord]:
        sql = "SELECT * FROM tray_quarantine_log WHERE furnace_run = ? ORDER BY created_ts ASC, quarantine_id ASC" if furnace_run else "SELECT * FROM tray_quarantine_log ORDER BY created_ts ASC, quarantine_id ASC"
        return [QuarantineRecord(r["quarantine_id"], r["furnace_run"], r["tray_slot"], r["batch_id"], r["version_id"], r["reason"], float(r["penalty_weight"]), int(r["created_ts"])) for r in self._conn.execute(sql, (furnace_run,) if furnace_run else ()).fetchall()]
