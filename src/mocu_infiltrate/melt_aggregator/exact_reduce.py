"""Exact fixed-scale rational reduction kernel ensuring five-mode batch invariance."""

from __future__ import annotations

import hashlib
import math
from decimal import Decimal, ROUND_HALF_EVEN
from fractions import Fraction
from typing import Sequence

from ..porosity_align.contracts import AlignedBillet
from .contracts import ExactStatsAccumulator, ShardAggregate, UniformityEstimate

Q_SCALE = 10**9
Q_SCALE2 = Q_SCALE * Q_SCALE
IACS_ANCHOR_PCT = 40
IACS_ANCHOR_Q = IACS_ANCHOR_PCT * Q_SCALE
ZERO_MEAN_GUARD = 1e-12


def quantize_int(value: float) -> int:
    """Convert a finite float into an exact fixed-scale integer using round-half-even."""
    return int((Decimal(f"{value:.12f}") * Decimal(Q_SCALE)).to_integral_value(rounding=ROUND_HALF_EVEN))


def empty_stats() -> ExactStatsAccumulator:
    return ExactStatsAccumulator(0, 0, 0, 0, (0, 0, 0, 0), None, None)


def compute_aggregate_digest(
    furnace_run: str,
    version_id: str,
    stats: ExactStatsAccumulator,
    canonical_keys: tuple[tuple[str, str, int], ...],
) -> str:
    """Build a deterministic SHA-256 digest over canonical keys and exact integer statistics."""
    h = hashlib.sha256()
    wf = stats.weighted_feat_q2
    header = (
        f"{furnace_run}|{version_id}|{stats.valid_count}|{stats.weight_q}|"
        f"{stats.weighted_iacs_shift_q2}|{stats.weighted_iacs_shift_sq_q3}|"
        f"{wf[0]}|{wf[1]}|{wf[2]}|{wf[3]}|{stats.min_iacs_q}|{stats.max_iacs_q}\n"
    )
    h.update(header.encode("utf-8"))
    for sn, slot, ts in canonical_keys:
        h.update(f"{sn}|{slot}|{ts}\n".encode("utf-8"))
    return h.hexdigest()


def reduce_aligned_billets(
    billets: Sequence[AlignedBillet],
    furnace_run: str,
    version_id: str,
) -> ShardAggregate:
    """Reduce valid aligned billets in canonical key order using exact scaled integers."""
    valid_sorted = sorted((b for b in billets if b.valid and b.effective_weight > 0.0), key=lambda b: b.canonical_key())
    weight_q = w_shift_q2 = w_shift_sq_q3 = wf0 = wf1 = wf2 = wf3 = 0
    min_q: int | None = None
    max_q: int | None = None
    keys: list[tuple[str, str, int]] = []

    for b in valid_sorted:
        if b.version_id != version_id:
            raise ValueError(f"Mixed rule versions inside reduction: expected {version_id}, got {b.version_id}")
        wq = quantize_int(b.effective_weight)
        if wq <= 0:
            continue
        yq = quantize_int(b.iacs_pct)
        dq = yq - IACS_ANCHOR_Q
        weight_q += wq
        w_shift_q2 += wq * dq
        w_shift_sq_q3 += wq * dq * dq
        wf0 += wq * quantize_int(b.norm_porosity)
        wf1 += wq * quantize_int(b.norm_temp)
        wf2 += wq * quantize_int(b.norm_vacuum)
        wf3 += wq * quantize_int(b.norm_cu_mass)
        min_q = yq if min_q is None else min(min_q, yq)
        max_q = yq if max_q is None else max(max_q, yq)
        keys.append(b.canonical_key())

    stats = ExactStatsAccumulator(len(keys), weight_q, w_shift_q2, w_shift_sq_q3, (wf0, wf1, wf2, wf3), min_q, max_q)
    key_tuple = tuple(keys)
    return ShardAggregate(furnace_run, version_id, stats, key_tuple, compute_aggregate_digest(furnace_run, version_id, stats, key_tuple))


def merge_many_aggregates(aggregates: Sequence[ShardAggregate]) -> ShardAggregate:
    """Single-pass associative, commutative merge of N shard aggregates in O(N log N)."""
    head = aggregates[0]
    furnace_run, version_id = head.furnace_run, head.version_id
    valid_count = weight_q = w_shift_q2 = w_shift_sq_q3 = wf0 = wf1 = wf2 = wf3 = 0
    min_q: int | None = None
    max_q: int | None = None
    all_keys: list[tuple[str, str, int]] = []

    for agg in aggregates:
        if agg.furnace_run != furnace_run:
            raise ValueError(f"Cannot merge different furnace runs: {furnace_run} vs {agg.furnace_run}")
        if agg.version_id != version_id:
            raise ValueError(f"Cannot merge different rule versions: {version_id} vs {agg.version_id}")
        st = agg.stats
        valid_count += st.valid_count
        weight_q += st.weight_q
        w_shift_q2 += st.weighted_iacs_shift_q2
        w_shift_sq_q3 += st.weighted_iacs_shift_sq_q3
        wf0 += st.weighted_feat_q2[0]
        wf1 += st.weighted_feat_q2[1]
        wf2 += st.weighted_feat_q2[2]
        wf3 += st.weighted_feat_q2[3]
        if st.min_iacs_q is not None:
            min_q = st.min_iacs_q if min_q is None else min(min_q, st.min_iacs_q)
        if st.max_iacs_q is not None:
            max_q = st.max_iacs_q if max_q is None else max(max_q, st.max_iacs_q)
        all_keys.extend(agg.canonical_keys)

    merged_stats = ExactStatsAccumulator(valid_count, weight_q, w_shift_q2, w_shift_sq_q3, (wf0, wf1, wf2, wf3), min_q, max_q)
    merged_keys = tuple(sorted(all_keys))
    digest = compute_aggregate_digest(furnace_run, version_id, merged_stats, merged_keys)
    return ShardAggregate(furnace_run, version_id, merged_stats, merged_keys, digest)


def finalize_uniformity(aggregate: ShardAggregate) -> UniformityEstimate:
    """Derive exact rational mean/variance and float uniformity metrics from a ShardAggregate."""
    st = aggregate.stats
    if st.valid_count == 0 or st.weight_q <= 0:
        return UniformityEstimate(
            aggregate.furnace_run, aggregate.version_id, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            "0", "0", (0.0, 0.0, 0.0, 0.0), aggregate.digest_hex,
        )

    shift_mean = Fraction(st.weighted_iacs_shift_q2, st.weight_q * Q_SCALE)
    mean_exact = Fraction(IACS_ANCHOR_PCT, 1) + shift_mean
    var_exact = max(Fraction(st.weighted_iacs_shift_sq_q3, st.weight_q * Q_SCALE2) - shift_mean * shift_mean, Fraction(0, 1))
    mean_f, var_f = float(mean_exact), float(var_exact)
    std_f = math.sqrt(var_f)
    cv = std_f / mean_f if abs(mean_f) > ZERO_MEAN_GUARD else 0.0
    span = float(Fraction(st.max_iacs_q - st.min_iacs_q, Q_SCALE)) if st.min_iacs_q is not None and st.max_iacs_q is not None else 0.0
    fm = tuple(float(Fraction(wf, st.weight_q * Q_SCALE)) for wf in st.weighted_feat_q2)
    return UniformityEstimate(
        aggregate.furnace_run, aggregate.version_id, st.valid_count, float(Fraction(st.weight_q, Q_SCALE)),
        mean_f, var_f, std_f, cv, span,
        f"{mean_exact.numerator}/{mean_exact.denominator}", f"{var_exact.numerator}/{var_exact.denominator}",
        (fm[0], fm[1], fm[2], fm[3]), aggregate.digest_hex,
    )
