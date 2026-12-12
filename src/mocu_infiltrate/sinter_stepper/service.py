"""Service facade for version-guarded microbatch accumulation and checkpointed stepping."""

from __future__ import annotations

from ..furnace_state.contracts import VersionMismatchError
from ..furnace_state.service import FurnaceStateService
from ..melt_aggregator.contracts import ShardAggregate
from ..melt_aggregator.service import MeltAggregatorService
from .contracts import ControlParams, MicrobatchGradAccum, StepUpdateReport
from .curve_stepper import (
    apply_parameter_step,
    clip_gradient_l2,
    compute_exact_gradient,
    furnace_age_lr,
    microbatch_weighted_error_q2,
)


class SinterStepperService:
    """Accumulates microbatch statistics and commits clipped parameter updates with CAS locks."""

    def __init__(
        self,
        state_service: FurnaceStateService,
        aggregator_service: MeltAggregatorService,
    ) -> None:
        self._state = state_service
        self._agg = aggregator_service
        self._accumulators: dict[str, MicrobatchGradAccum] = {}

    def checkpoint_key(self, furnace_run: str, version_id: str) -> str:
        return f"ckpt:{furnace_run}:{version_id}"

    def start_accumulator(self, furnace_run: str) -> MicrobatchGradAccum:
        active = self._state.get_active_version()
        empty = self._agg.empty_aggregate(furnace_run=furnace_run, version_id=active.version_id)
        acc = MicrobatchGradAccum(
            furnace_run=furnace_run,
            version_id=active.version_id,
            version_epoch=self._state.version_epoch,
            microbatch_count=0,
            aggregate=empty,
            weighted_err_q2=0,
        )
        self._accumulators[furnace_run] = acc
        return acc

    def get_accumulator(self, furnace_run: str) -> MicrobatchGradAccum | None:
        return self._accumulators.get(furnace_run)

    def clear_stale_accumulators(self) -> list[str]:
        """Drop any in-flight microbatch accumulators bound to inactive versions or epochs."""
        active = self._state.get_active_version()
        current_epoch = self._state.version_epoch
        removed: list[str] = []
        for run_id in list(self._accumulators):
            acc = self._accumulators[run_id]
            if acc.version_id != active.version_id or acc.version_epoch != current_epoch:
                del self._accumulators[run_id]
                removed.append(run_id)
        return removed

    def accumulate_microbatch(self, aggregate: ShardAggregate) -> MicrobatchGradAccum:
        """Fold one microbatch ShardAggregate into the run's lossless accumulator without clipping."""
        active = self._state.assert_active_version(aggregate.version_id)
        current = self._accumulators.get(aggregate.furnace_run)
        if current is None:
            current = self.start_accumulator(aggregate.furnace_run)
        elif current.version_id != active.version_id or current.version_epoch != self._state.version_epoch:
            raise VersionMismatchError(
                f"In-flight accumulator for {aggregate.furnace_run} belongs to stale version "
                f"'{current.version_id}' (epoch {current.version_epoch}), active is '{active.version_id}'"
            )

        merged_agg = self._agg.merge_aggregates([current.aggregate, aggregate])
        delta_err = microbatch_weighted_error_q2(aggregate, active.target_iacs_pct)
        updated = MicrobatchGradAccum(
            furnace_run=aggregate.furnace_run,
            version_id=active.version_id,
            version_epoch=self._state.version_epoch,
            microbatch_count=current.microbatch_count + 1,
            aggregate=merged_agg,
            weighted_err_q2=current.weighted_err_q2 + delta_err,
        )
        self._accumulators[aggregate.furnace_run] = updated
        return updated

    def finalize_step(
        self,
        furnace_run: str,
        furnace_cycle: int = 0,
        expected_revision: int | None = None,
        initial_params: ControlParams | None = None,
        persist: bool = True,
    ) -> StepUpdateReport:
        """Finalize accumulated microbatches with a single unified L2 clip and CAS checkpoint."""
        acc = self._accumulators.get(furnace_run)
        if acc is None:
            raise ValueError(f"No active accumulator found for furnace_run '{furnace_run}'")
        active = self._state.assert_active_version(acc.version_id)
        if acc.version_epoch != self._state.version_epoch:
            raise VersionMismatchError(
                f"Accumulator epoch {acc.version_epoch} is stale; current epoch is {self._state.version_epoch}"
            )

        ckpt_key = self.checkpoint_key(furnace_run, active.version_id)
        existing = self._state.get_checkpoint(ckpt_key)
        if existing is not None:
            params_before = ControlParams.from_tuple(existing.param_vector)
            next_step = existing.step_index + 1
            exp_rev = existing.revision if expected_revision is None else expected_revision
        else:
            params_before = initial_params if initial_params is not None else ControlParams()
            next_step = 1
            exp_rev = 0 if expected_revision is None else expected_revision

        raw_grad = compute_exact_gradient(acc.aggregate, acc.weighted_err_q2, params_before)
        clipped_grad, raw_norm, clipped_norm, clip_factor = clip_gradient_l2(raw_grad, active.clip_norm)
        eff_lr = furnace_age_lr(active, furnace_cycle)
        params_after = apply_parameter_step(params_before, clipped_grad, eff_lr)
        estimate = self._agg.estimate(acc.aggregate)

        saved_rev = exp_rev + 1
        if persist:
            saved = self._state.save_checkpoint(
                checkpoint_key=ckpt_key,
                furnace_run=furnace_run,
                version_id=active.version_id,
                expected_revision=exp_rev,
                step_index=next_step,
                param_vector=params_after.as_tuple(),
                mean_iacs_str=estimate.mean_iacs_exact,
                var_iacs_str=estimate.var_iacs_exact,
                digest_hex=estimate.digest_hex,
            )
            saved_rev = saved.revision

        del self._accumulators[furnace_run]
        return StepUpdateReport(
            checkpoint_key=ckpt_key,
            furnace_run=furnace_run,
            version_id=active.version_id,
            step_index=next_step,
            revision=saved_rev,
            furnace_cycle=furnace_cycle,
            effective_lr=eff_lr,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            clip_factor=clip_factor,
            raw_grad=raw_grad,
            clipped_grad=clipped_grad,
            params_before=params_before,
            params_after=params_after,
            mean_iacs_pct=estimate.mean_iacs_pct,
            var_iacs_pct=estimate.var_iacs_pct,
            digest_hex=estimate.digest_hex,
        )
