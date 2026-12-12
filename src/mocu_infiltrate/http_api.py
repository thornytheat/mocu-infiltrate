"""Pure-stdlib ThreadingHTTPServer and JSON router for Mo-Cu infiltration services."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .billet_loader import BilletReading
from .furnace_state import (
    FurnaceRuleVersion,
    FurnaceStateError,
    FurnaceStateService,
    IdempotencyConflictError,
    OptimisticLockError,
    UnknownVersionError,
    VersionMismatchError,
)
from .substrate_check import SubstrateCheckService

PUBLIC_ROUTES = (
    {"method": "GET", "path": "/healthz", "summary": "Service liveness and active rule version"},
    {"method": "GET", "path": "/routes", "summary": "List available HTTP JSON routes"},
    {"method": "POST", "path": "/api/billets/batches", "summary": "Ingest and aggregate a Mo-Cu billet batch"},
    {"method": "GET", "path": "/api/billets/checkpoints", "summary": "Query furnace parameter checkpoints"},
    {"method": "POST", "path": "/api/billets/versions/rollback", "summary": "Roll back active furnace rule version"},
    {"method": "POST", "path": "/api/billets/reconcile", "summary": "Run batch reconciliation or five-mode replay"},
)


class MocuApiApp:
    """Testable HTTP JSON dispatcher backed by SubstrateCheckService."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.state = FurnaceStateService(db_path=db_path, bootstrap_default=True)
        self.checker = SubstrateCheckService(state_service=self.state)

    def close(self) -> None:
        self.state.close()

    def dispatch(
        self,
        method: str,
        raw_path: str,
        payload: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        parsed = urlparse(raw_path)
        path = parsed.path
        query = parse_qs(parsed.query)
        body = payload if payload is not None else {}

        try:
            if method == "GET" and path == "/healthz":
                active = self.state.get_active_version()
                return int(HTTPStatus.OK), {
                    "status": "ok",
                    "service": "mocu_infiltrate",
                    "active_version": active.version_id,
                    "version_epoch": self.state.version_epoch,
                    "journal_mode": self.state.journal_mode(),
                }

            if method == "GET" and path == "/routes":
                return int(HTTPStatus.OK), {"routes": list(PUBLIC_ROUTES)}

            if method == "POST" and path == "/api/billets/batches":
                return self._handle_post_batch(body)

            if method == "GET" and path == "/api/billets/checkpoints":
                run_filter = query.get("furnace_run", [None])[0]
                ckpts = self.state.list_checkpoints(furnace_run=run_filter)
                return int(HTTPStatus.OK), {
                    "active_version": self.state.get_active_version().version_id,
                    "count": len(ckpts),
                    "checkpoints": [c.to_dict() for c in ckpts],
                }

            if method == "POST" and path == "/api/billets/versions/rollback":
                return self._handle_rollback(body)

            if method == "POST" and path == "/api/billets/reconcile":
                return self._handle_reconcile(body)

            return int(HTTPStatus.NOT_FOUND), {"error": f"Route not found: {method} {path}"}
        except (IdempotencyConflictError, OptimisticLockError, VersionMismatchError) as exc:
            return int(HTTPStatus.CONFLICT), {"error": str(exc), "code": type(exc).__name__}
        except UnknownVersionError as exc:
            return int(HTTPStatus.NOT_FOUND), {"error": str(exc), "code": type(exc).__name__}
        except (FurnaceStateError, KeyError, ValueError, TypeError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": str(exc), "code": type(exc).__name__}

    def _handle_post_batch(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        furnace_run = str(body.get("furnace_run", "RUN-API-01"))
        batch_id = str(body.get("batch_id", f"batch-{furnace_run}-001"))
        batch_size = int(body.get("batch_size", 8))
        furnace_cycle = int(body.get("furnace_cycle", 0))
        raw_items = body.get("billets")
        if not isinstance(raw_items, list) or not raw_items:
            raise ValueError("Request body must include non-empty 'billets' list")
        readings = [BilletReading.from_dict(item) for item in raw_items]
        report = self.checker.reconcile_batch(
            readings=readings,
            furnace_run=furnace_run,
            batch_id=batch_id,
            batch_size=batch_size,
            furnace_cycle=furnace_cycle,
        )
        return int(HTTPStatus.OK), {"result": report.to_dict()}

    def _handle_rollback(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if "register_version" in body and isinstance(body["register_version"], dict):
            rv = body["register_version"]
            rule = FurnaceRuleVersion(
                version_id=str(rv["version_id"]),
                target_iacs_pct=float(rv.get("target_iacs_pct", 42.5)),
                lr_base=float(rv.get("lr_base", 0.08)),
                clip_norm=float(rv.get("clip_norm", 1.5)),
                drift_tol_iacs=float(rv.get("drift_tol_iacs", 1.2)),
                note=str(rv.get("note", "registered via api")),
            )
            self.state.register_version(rule, activate=bool(rv.get("activate", False)))
        target = str(body.get("target_version_id", "")).strip()
        if not target:
            raise ValueError("Missing required field 'target_version_id'")
        reason = str(body.get("reason", "api_rollback"))
        rb = self.checker.filter.rollback_and_isolate(target_version_id=target, reason=reason)
        return int(HTTPStatus.OK), {"rollback": rb.to_dict()}

    def _handle_reconcile(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        mode = str(body.get("mode", "five_mode_replay"))
        furnace_run = str(body.get("furnace_run", "RUN-RECON-01"))
        if mode == "retract":
            batch_id = str(body.get("batch_id", "")).strip()
            if not batch_id:
                raise ValueError("Missing required field 'batch_id' for mode='retract'")
            receipt = self.checker.filter.retract_late_batch(batch_id)
            return int(HTTPStatus.OK), {"retraction": receipt.to_dict()}

        raw_items = body.get("billets")
        readings = (
            [BilletReading.from_dict(item) for item in raw_items]
            if isinstance(raw_items, list) and raw_items
            else None
        )
        replay = self.checker.run_five_mode_replay(readings=readings, furnace_run=furnace_run)
        return int(HTTPStatus.OK), {"replay": replay.to_dict()}


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    db_path: str = ":memory:",
) -> tuple[ThreadingHTTPServer, MocuApiApp]:
    """Instantiate a ThreadingHTTPServer bound to the given host and port (supports port=0)."""
    app = MocuApiApp(db_path=db_path)

    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            status_code, data = app.dispatch("GET", self.path)
            self._send_json(status_code, data)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
            except json.JSONDecodeError:
                self._send_json(int(HTTPStatus.BAD_REQUEST), {"error": "Invalid JSON body"})
                return
            status_code, data = app.dispatch("POST", self.path, body)
            self._send_json(status_code, data)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, port), _Handler)
    return server, app
