"""Arbitration kernel for cross-batch conductivity drift, tray quarantine, and exact retraction."""

from __future__ import annotations

import hashlib
from fractions import Fraction
from typing import Mapping, Sequence

from ..furnace_state.contracts import BatchLedgerEntry, FurnaceRuleVersion
from ..melt_aggregator.contracts import ExactStatsAccumulator, ShardAggregate, UniformityEstimate
from .contracts import DriftDecision, TrayAuditResult

Q_SCALE = 10**9
Q_SCALE2 = Q_SCALE * Q_SCALE
IACS_ANCHOR_PCT = 40


def arbitrate_batch_drift(estimate: UniformityEstimate, rule: FurnaceRuleVersion) -> DriftDecision:
    """Evaluate batch mean conductivity deviation and dispersion against rule tolerances."""
    if estimate.valid_count == 0:
        return DriftDecision(estimate.furnace_run, estimate.version_id, "EMPTY_BATCH", 0.0, rule.target_iacs_pct, 0.0, 0.0, ("NO_VALID_BILLETS",))

    delta = estimate.mean_iacs_pct - rule.target_iacs_pct
    reasons: list[str] = []
    severe = False
    if abs(delta) > rule.drift_tol_iacs * 2.0:
        reasons.append("SEVERE_MEAN_DRIFT")
        severe = True
    elif abs(delta) > rule.drift_tol_iacs:
        reasons.append("MEAN_DRIFT_WARN")

    if estimate.std_iacs_pct > rule.drift_tol_iacs * 1.25:
        reasons.append("EXCESSIVE_CONDUCTIVITY_SPREAD")
        severe = True
    elif estimate.std_iacs_pct > rule.drift_tol_iacs * 0.85:
        reasons.append("ELEVATED_SPREAD_WARN")

    status = "QUARANTINE_DRIFT" if severe else ("WARN_DRIFT" if reasons else "ACCEPT")
    return DriftDecision(
        estimate.furnace_run, estimate.version_id, status, estimate.mean_iacs_pct,
        rule.target_iacs_pct, delta, estimate.std_iacs_pct, tuple(reasons),
    )


def evaluate_trays(
    tray_map: Mapping[str, tuple[ShardAggregate, UniformityEstimate]],
    rule: FurnaceRuleVersion,
) -> list[TrayAuditResult]:
    """Identify under-infiltrated or high-dispersion trays and assign isolation penalty weights."""
    results: list[TrayAuditResult] = []
    low_cut = rule.target_iacs_pct - 1.5 * rule.drift_tol_iacs
    spread_cut = rule.drift_tol_iacs * 1.4
    for tray_slot in sorted(tray_map):
        _, est = tray_map[tray_slot]
        if est.valid_count == 0:
            results.append(TrayAuditResult(tray_slot, 0, 0.0, 0.0, True, 0.0, "EMPTY_TRAY"))
        elif est.mean_iacs_pct < low_cut:
            results.append(TrayAuditResult(tray_slot, est.valid_count, est.mean_iacs_pct, est.std_iacs_pct, True, 0.0, "UNDER_INFILTRATED_LOW_IACS"))
        elif est.std_iacs_pct > spread_cut:
            results.append(TrayAuditResult(tray_slot, est.valid_count, est.mean_iacs_pct, est.std_iacs_pct, True, 0.25, "HIGH_TRAY_DISPERSION"))
        else:
            results.append(TrayAuditResult(tray_slot, est.valid_count, est.mean_iacs_pct, est.std_iacs_pct, False, 1.0, "OK"))
    return results


def recompute_exact_from_ledger(
    entries: Sequence[BatchLedgerEntry],
    furnace_run: str,
    version_id: str,
) -> tuple[int, float, float, str, str]:
    """Re-sum exact integer sufficient stats across active COMMITTED batches after retraction."""
    valid_count = weight_q = w_shift_q2 = w_shift_sq_q3 = 0
    batch_ids: list[str] = []
    for entry in entries:
        if entry.status != "COMMITTED" or entry.furnace_run != furnace_run or entry.version_id != version_id:
            continue
        stats_raw = entry.summary.get("stats")
        if not isinstance(stats_raw, dict):
            continue
        st = ExactStatsAccumulator.from_dict(stats_raw)
        valid_count += st.valid_count
        weight_q += st.weight_q
        w_shift_q2 += st.weighted_iacs_shift_q2
        w_shift_sq_q3 += st.weighted_iacs_shift_sq_q3
        batch_ids.append(entry.batch_id)

    batch_ids.sort()
    h = hashlib.sha256()
    h.update(f"{furnace_run}|{version_id}|{valid_count}|{weight_q}|{w_shift_q2}|{w_shift_sq_q3}\n".encode("utf-8"))
    for bid in batch_ids:
        h.update(f"{bid}\n".encode("utf-8"))
    digest_hex = h.hexdigest()

    if valid_count == 0 or weight_q <= 0:
        return 0, 0.0, 0.0, "0", digest_hex
    shift_mean = Fraction(w_shift_q2, weight_q * Q_SCALE)
    mean_exact = Fraction(IACS_ANCHOR_PCT, 1) + shift_mean
    var_exact = max(Fraction(w_shift_sq_q3, weight_q * Q_SCALE2) - shift_mean * shift_mean, Fraction(0, 1))
    return valid_count, float(mean_exact), float(var_exact), f"{mean_exact.numerator}/{mean_exact.denominator}", digest_hex
