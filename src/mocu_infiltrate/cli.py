"""Command-line entrypoint for Mo-Cu infiltration demo, bench, fault-replay, and HTTP server."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Sequence

from .furnace_state import FurnaceStateService
from .http_api import create_http_server
from .substrate_check import SubstrateCheckService


def run_demo(db_path: str = ":memory:") -> dict[str, Any]:
    """Run an end-to-end Mo-Cu vacuum infiltration furnace run with outlier tray audit."""
    state = FurnaceStateService(db_path=db_path, bootstrap_default=True)
    checker = SubstrateCheckService(state_service=state)
    try:
        run_id = "RUN-MOCU-2612-DEMO"
        billets = checker.build_sample_billets(
            furnace_run=run_id,
            count=48,
            include_faults=True,
            include_under_infiltrated_tray=True,
        )
        report = checker.reconcile_batch(
            readings=billets,
            furnace_run=run_id,
            batch_id="batch-demo-001",
            batch_size=8,
            furnace_cycle=2,
        )
        quarantines = state.list_quarantines(furnace_run=run_id)
        return {
            "command": "demo",
            "active_version": state.get_active_version().version_id,
            "furnace_run": run_id,
            "drift_status": report.drift_status,
            "mean_iacs_pct": round(report.mean_iacs_pct, 6),
            "std_iacs_pct": round(report.std_iacs_pct, 6),
            "valid_count": report.valid_count,
            "sentinel_fault_count": report.sentinel_fault_count,
            "quarantine_count": len(quarantines),
            "quarantined_trays": list(report.quarantined_trays),
            "checkpoint_revision": report.checkpoint_revision,
            "reconcile_digest": report.reconcile_digest,
            "pre_post_count_match": report.pre_post_count_match,
        }
    finally:
        state.close()


def run_bench(items: int = 1000, batch_size: int = 32) -> dict[str, Any]:
    """Run throughput, P95 latency, and tracemalloc peak KB scaling benchmark."""
    checker = SubstrateCheckService()
    try:
        rep = checker.run_scaling_benchmark(items=items, batch_size=batch_size)
        return {"command": "bench", **rep.to_dict()}
    finally:
        checker.state.close()


def run_fault_replay() -> dict[str, Any]:
    """Replay five partitioning modes plus version-rollback dirty-batch isolation drill."""
    checker = SubstrateCheckService()
    try:
        rep = checker.run_five_mode_replay(furnace_run="RUN-MOCU-FAULT-REPLAY")
        return {"command": "fault-replay", **rep.to_dict()}
    finally:
        checker.state.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mocu-infiltrate",
        description="Mo-Cu vacuum infiltration conductivity uniformity batch-invariant CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run realistic Mo-Cu furnace batch diagnostics")
    p_demo.add_argument("--db-path", default=":memory:", help="SQLite database path or :memory:")

    p_bench = sub.add_parser("bench", help="Run O(N) throughput, P95 latency, and memory benchmark")
    p_bench.add_argument("--items", type=int, default=1000, help="Number of Mo-Cu billets")
    p_bench.add_argument("--batch-size", type=int, default=32, help="Microbatch slot width")

    sub.add_parser("fault-replay", help="Replay five-mode equivalence and version-rollback isolation")

    p_serve = sub.add_parser("serve", help="Start pure-stdlib ThreadingHTTPServer JSON API")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host address")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind TCP port")
    p_serve.add_argument(
        "--db-path",
        default=os.environ.get("MOCU_DB_PATH", ":memory:"),
        help="SQLite WAL path or :memory:",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        print(json.dumps(run_demo(db_path=args.db_path), ensure_ascii=False, indent=2))
        return 0

    if args.command == "bench":
        print(json.dumps(run_bench(items=args.items, batch_size=args.batch_size), ensure_ascii=False, indent=2))
        return 0

    if args.command == "fault-replay":
        print(json.dumps(run_fault_replay(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "serve":
        server, app = create_http_server(host=args.host, port=args.port, db_path=args.db_path)
        actual_host, actual_port = server.server_address[:2]
        print(
            json.dumps(
                {
                    "status": "listening",
                    "host": actual_host,
                    "port": actual_port,
                    "db_path": args.db_path,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            app.close()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
