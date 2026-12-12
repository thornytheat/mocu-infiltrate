"""Service facade for drift gating, tray quarantine logging, late retraction, and rollback isolation."""

from __future__ import annotations

from typing import Mapping

from ..furnace_state.contracts import BatchLedgerEntry, QuarantineRecord
from ..furnace_state.service import FurnaceStateService
from ..melt_aggregator.contracts import ShardAggregate, UniformityEstimate
from ..sinter_stepper.service import SinterStepperService
from .contracts import DriftDecision, RetractionReceipt, RollbackReport, TrayAuditResult
from .eddy_arbiter import arbitrate_batch_drift, evaluate_trays, recompute_exact_from_ledger


class ConductFilterService:
    """Enforces conductivity tolerances, tray isolation, batch retractions, and rollback safety."""

    def __init__(self, state_service: FurnaceStateService, stepper_service: SinterStepperService) -> None:
        self._state = state_service
        self._stepper = stepper_service

    def evaluate_drift(self, estimate: UniformityEstimate) -> DriftDecision:
        rule = self._state.assert_active_version(estimate.version_id)
        return arbitrate_batch_drift(estimate, rule)

    def audit_and_quarantine_trays(
        self, batch_id: str, furnace_run: str, version_id: str,
        tray_map: Mapping[str, tuple[ShardAggregate, UniformityEstimate]],
    ) -> tuple[list[TrayAuditResult], list[QuarantineRecord]]:
        rule = self._state.assert_active_version(version_id)
        audits = evaluate_trays(tray_map, rule)
        logged = [
            self._state.record_quarantine(furnace_run, item.tray_slot, batch_id, version_id, item.reason, item.penalty_weight)
            for item in audits if item.quarantined
        ]
        return audits, logged

    def commit_audited_batch(
        self, batch_id: str, payload_digest: str, item_count: int,
        aggregate: ShardAggregate, estimate: UniformityEstimate, quarantined_trays: list[str] | None = None,
    ) -> tuple[BatchLedgerEntry, DriftDecision]:
        rule = self._state.assert_active_version(aggregate.version_id)
        decision = arbitrate_batch_drift(estimate, rule)
        status = "QUARANTINED" if decision.status == "QUARANTINE_DRIFT" else "COMMITTED"
        summary = {
            "stats": aggregate.stats.to_dict(),
            "mean_iacs_pct": estimate.mean_iacs_pct,
            "var_iacs_pct": estimate.var_iacs_pct,
            "mean_iacs_exact": estimate.mean_iacs_exact,
            "digest_hex": aggregate.digest_hex,
            "drift_status": decision.status,
            "quarantined_trays": list(quarantined_trays or []),
        }
        entry = self._state.commit_batch(
            batch_id, aggregate.furnace_run, aggregate.version_id, payload_digest,
            item_count, aggregate.stats.valid_count, summary, status=status,
        )
        return entry, decision

    def retract_late_batch(self, batch_id: str) -> RetractionReceipt:
        """Retract a previously committed batch and recompute exact remaining run totals."""
        existing = self._state.get_batch(batch_id)
        if existing is None:
            raise KeyError(f"Unknown batch_id for retraction: {batch_id}")
        self._state.mark_batch_retracted(batch_id)
        remaining = [
            e for e in self._state.list_batches(furnace_run=existing.furnace_run, status="COMMITTED")
            if e.version_id == existing.version_id
        ]
        valid_cnt, mean_f, var_f, mean_exact, digest_hex = recompute_exact_from_ledger(
            remaining, existing.furnace_run, existing.version_id
        )
        return RetractionReceipt(
            batch_id, existing.furnace_run, existing.version_id,
            len(remaining), valid_cnt, mean_f, var_f, mean_exact, digest_hex,
        )

    def rollback_and_isolate(self, target_version_id: str, reason: str = "conductivity_drift_rollback") -> RollbackReport:
        """Roll back rule version and purge any in-flight accumulators from the replaced version."""
        prev_id, active_rule = self._state.rollback_version(target_version_id, reason=reason)
        purged = self._stepper.clear_stale_accumulators()
        return RollbackReport(prev_id, active_rule.version_id, self._state.version_epoch, tuple(sorted(purged)), reason)
