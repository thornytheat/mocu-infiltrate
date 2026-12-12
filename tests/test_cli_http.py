"""End-to-end tests for CLI commands and pure-stdlib HTTP JSON endpoints."""

from __future__ import annotations

import io
import json
import threading
import unittest
import urllib.request
from contextlib import redirect_stdout

from mocu_infiltrate.cli import main as cli_main
from mocu_infiltrate.http_api import MocuApiApp, create_http_server


class TestCliAndHttpApi(unittest.TestCase):
    def test_cli_demo_outputs_structured_diagnostics(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["demo"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["command"], "demo")
        self.assertTrue(data["pre_post_count_match"])
        self.assertGreater(data["quarantine_count"], 0)
        self.assertEqual(len(data["reconcile_digest"]), 64)

    def test_cli_bench_outputs_throughput_and_peak_memory(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["bench", "--items", "200", "--batch-size", "25"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["command"], "bench")
        self.assertEqual(data["items"], 200)
        self.assertGreater(data["throughput_items_per_sec"], 0.0)
        self.assertGreater(data["peak_memory_kb"], 0.0)

    def test_cli_fault_replay_verifies_five_modes_and_isolation(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["fault-replay"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["command"], "fault-replay")
        self.assertTrue(data["all_digests_match"])
        self.assertEqual(data["max_mean_diff"], 0.0)
        self.assertEqual(data["max_param_diff"], 0.0)
        self.assertTrue(data["stale_version_rejected"])

    def test_http_dispatch_batch_checkpoint_reconcile_and_rollback(self) -> None:
        app = MocuApiApp(":memory:")
        try:
            code, health = app.dispatch("GET", "/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")

            code, routes = app.dispatch("GET", "/routes")
            self.assertEqual(code, 200)
            paths = {r["path"] for r in routes["routes"]}
            self.assertIn("/api/billets/batches", paths)
            self.assertIn("/api/billets/checkpoints", paths)
            self.assertIn("/api/billets/versions/rollback", paths)
            self.assertIn("/api/billets/reconcile", paths)

            sample = [
                b.to_dict()
                for b in app.checker.build_sample_billets("RUN-HTTP-01", count=12, include_faults=False)
            ]
            code, batch_resp = app.dispatch(
                "POST",
                "/api/billets/batches",
                {"furnace_run": "RUN-HTTP-01", "batch_id": "http-b1", "billets": sample},
            )
            self.assertEqual(code, 200)
            self.assertEqual(batch_resp["result"]["valid_count"], 12)

            code, ckpt_resp = app.dispatch("GET", "/api/billets/checkpoints?furnace_run=RUN-HTTP-01")
            self.assertEqual(code, 200)
            self.assertEqual(ckpt_resp["count"], 1)

            code, recon_resp = app.dispatch(
                "POST",
                "/api/billets/reconcile",
                {"furnace_run": "RUN-HTTP-01", "billets": sample},
            )
            self.assertEqual(code, 200)
            self.assertTrue(recon_resp["replay"]["all_digests_match"])

            code, rb_resp = app.dispatch(
                "POST",
                "/api/billets/versions/rollback",
                {
                    "register_version": {"version_id": "v2.0-api", "activate": True},
                    "target_version_id": "v1.0-mocu85",
                    "reason": "test_api_rollback",
                },
            )
            self.assertEqual(code, 200)
            self.assertEqual(rb_resp["rollback"]["active_version_id"], "v1.0-mocu85")
        finally:
            app.close()

    def test_http_dispatch_returns_conflict_on_idempotency_mismatch(self) -> None:
        app = MocuApiApp(":memory:")
        try:
            s1 = [b.to_dict() for b in app.checker.build_sample_billets("RUN-C", count=4, include_faults=False)]
            s2 = [b.to_dict() for b in app.checker.build_sample_billets("RUN-C", count=5, include_faults=False)]
            c1, _ = app.dispatch("POST", "/api/billets/batches", {"furnace_run": "RUN-C", "batch_id": "dup", "billets": s1})
            c2, err = app.dispatch("POST", "/api/billets/batches", {"furnace_run": "RUN-C", "batch_id": "dup", "billets": s2})
            self.assertEqual(c1, 200)
            self.assertEqual(c2, 409)
            self.assertEqual(err["code"], "IdempotencyConflictError")
        finally:
            app.close()

    def test_real_port_threading_http_server_smoke(self) -> None:
        server, app = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["status"], "ok")

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/billets/reconcile",
                data=json.dumps({"furnace_run": "RUN-SMOKE"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(body["replay"]["all_digests_match"])
        finally:
            server.shutdown()
            server.server_close()
            app.close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
