"""Exact microbatch gradient computation, unified L2 clipping, and furnace-age LR schedule."""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_EVEN
from fractions import Fraction

from ..furnace_state.contracts import FurnaceRuleVersion
from ..melt_aggregator.contracts import ShardAggregate
from .contracts import ControlParams

SCALE_Q = 10**9
IACS_ANCHOR = 40
NORM_EPS_FLOOR = 1e-12
FURNACE_AGE_DECAY = 0.04
REG_WEIGHT = Fraction(1, 20)
FEAT_COUPLING = Fraction(1, 4)


def quantize_target_shift(target_iacs_pct: float) -> int:
    """Convert (target_iacs_pct - 40) to the same 1e9 fixed-scale integer domain."""
    dec = Decimal(f"{target_iacs_pct - IACS_ANCHOR:.12f}") * Decimal(SCALE_Q)
    return int(dec.to_integral_value(rounding=ROUND_HALF_EVEN))


def microbatch_weighted_error_q2(aggregate: ShardAggregate, target_iacs_pct: float) -> int:
    """Compute exact weighted sum w_i * (y_i - target) in 1e18 fixed-scale integer units."""
    target_shift_q = quantize_target_shift(target_iacs_pct)
    return aggregate.stats.weighted_iacs_shift_q2 - aggregate.stats.weight_q * target_shift_q


def compute_exact_gradient(
    aggregate: ShardAggregate,
    weighted_err_q2: int,
    params: ControlParams,
) -> tuple[float, float, float, float]:
    """Compute deterministic full-batch gradient vector from accumulated sufficient statistics."""
    st = aggregate.stats
    if st.valid_count == 0 or st.weight_q <= 0:
        return (0.0, 0.0, 0.0, 0.0)

    denom = st.weight_q * SCALE_Q
    mean_err = Fraction(weighted_err_q2, denom)
    p_tuple = params.as_tuple()
    grads: list[float] = []
    for axis in range(4):
        mean_feat = Fraction(st.weighted_feat_q2[axis], denom)
        p_frac = Fraction(Decimal(f"{p_tuple[axis]:.12f}"))
        axis_grad = mean_err * (Fraction(1, 1) + FEAT_COUPLING * mean_feat) + REG_WEIGHT * (
            p_frac + mean_feat
        )
        grads.append(float(axis_grad))
    return (grads[0], grads[1], grads[2], grads[3])


def clip_gradient_l2(
    grad: tuple[float, float, float, float],
    clip_norm: float,
) -> tuple[tuple[float, float, float, float], float, float, float]:
    """Apply unified L2 norm clipping with zero-norm and invalid-threshold protection."""
    safe_clip = max(abs(clip_norm), NORM_EPS_FLOOR)
    raw_norm = math.sqrt(sum(g * g for g in grad))
    if raw_norm <= NORM_EPS_FLOOR:
        return (0.0, 0.0, 0.0, 0.0), 0.0, 0.0, 1.0
    if raw_norm <= safe_clip:
        return grad, raw_norm, raw_norm, 1.0
    factor = safe_clip / raw_norm
    clipped = (grad[0] * factor, grad[1] * factor, grad[2] * factor, grad[3] * factor)
    clipped_norm = math.sqrt(sum(g * g for g in clipped))
    return clipped, raw_norm, clipped_norm, factor


def furnace_age_lr(rule: FurnaceRuleVersion, furnace_cycle: int) -> float:
    """Compute monotonic furnace-age decayed learning rate with floor safety."""
    cycle = max(int(furnace_cycle), 0)
    lr_base = max(float(rule.lr_base), 0.0)
    return lr_base / (1.0 + FURNACE_AGE_DECAY * cycle)


def apply_parameter_step(
    params: ControlParams,
    clipped_grad: tuple[float, float, float, float],
    effective_lr: float,
) -> ControlParams:
    """Apply one deterministic gradient descent step on four infiltration control axes."""
    old = params.as_tuple()
    updated = (
        old[0] - effective_lr * clipped_grad[0],
        old[1] - effective_lr * clipped_grad[1],
        old[2] - effective_lr * clipped_grad[2],
        old[3] - effective_lr * clipped_grad[3],
    )
    return ControlParams.from_tuple(updated)
