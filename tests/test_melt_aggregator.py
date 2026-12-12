"""Unit tests for melt_aggregator exact rational reduction and five-mode invariance."""

from __future__ import annotations

import math
import unittest

from mocu_infiltrate.billet_loader import BilletLoaderService, BilletReading
from mocu_infiltrate.furnace_state import FurnaceRuleVersion
from mocu_infiltrate.melt_aggregator import MeltAggregatorService
from mocu_infiltrate.porosity_align import PorosityAlignService


def _build_billets(count: int, base_iacs: float = 42.5, spread: float = 0.6) -> list[BilletReading]:
    items: list[BilletReading] = []
    for i in range(count):
        items.append(
            BilletReading(
                billet_sn=f"MCB-AGG-{i:04d}",
                furnace_run="RUN-AGG-01",
                tray_slot=f"T{(i % 4) + 1:02d}-S{(i // 4) + 1:02d}",
                sample_ts=10_000 + i * 50,
                skeleton_porosity=0.27 + 0.01 * math.sin(i),
                vacuum_pa=2.3 + 0.2 * math.cos(i),
                soak_temp_c=1280.0 + 3.0 * math.sin(i * 0.5),
                cu_mass_pct=25.0 + 0.7 * math.cos(i * 0.3),
                iacs_pct=base_iacs + spread * math.sin(i * 0.37) + 0.000123 * (i % 7),
                sample_weight=1.0 + 0.15 * (i % 4),
            )
        )
    return items


class TestMeltAggregator(unittest.TestCase):
    def setUp(self) -> None:
        self.loader = BilletLoaderService()
        self.aligner = PorosityAlignService()
        self.agg = MeltAggregatorService()
        self.rule = FurnaceRuleVersion(version_id="v1.0-agg")

    def test_five_partition_modes_yield_identical_exact_estimates_and_digests(self) -> None:
        billets = _build_billets(37)
        shuffled = self.loader.deterministic_shuffle(billets, seed=1705)

        m_single = self.aligner.align_sequence(
            self.loader.make_microbatches(billets, "RUN-AGG-01", batch_size=1, pad_to_full=False),
            self.rule,
        )
        m_micro = self.aligner.align_sequence(
            self.loader.make_microbatches(billets, "RUN-AGG-01", batch_size=6, pad_to_full=True),
            self.rule,
        )
        m_full = self.aligner.align_sequence(
            self.loader.make_microbatches(billets, "RUN-AGG-01", batch_size=37, pad_to_full=False),
            self.rule,
        )
        m_shuf = self.aligner.align_sequence(
            self.loader.make_microbatches(shuffled, "RUN-AGG-01", batch_size=5, pad_to_full=True),
            self.rule,
        )
        shards = self.loader.shard_billets(shuffled, "RUN-AGG-01", num_shards=4, batch_size=4, pad_to_full=True)
        m_shard_pad = self.aligner.align_sequence(
            [self.loader.inject_extra_padding(mb, 3) for s in shards for mb in s.microbatches],
            self.rule,
        )

        ests = [
            self.agg.reduce_microbatches(seq, "RUN-AGG-01", self.rule.version_id)[1]
            for seq in (m_single, m_micro, m_full, m_shuf, m_shard_pad)
        ]
        ref = ests[0]
        for est in ests[1:]:
            self.assertEqual(est.digest_hex, ref.digest_hex)
            self.assertEqual(est.mean_iacs_exact, ref.mean_iacs_exact)
            self.assertEqual(est.var_iacs_exact, ref.var_iacs_exact)
            self.assertEqual(est.mean_iacs_pct, ref.mean_iacs_pct)
            self.assertEqual(est.var_iacs_pct, ref.var_iacs_pct)
            self.assertEqual(est.feature_means, ref.feature_means)

    def test_high_offset_tiny_variance_has_no_catastrophic_cancellation(self) -> None:
        tiny = [
            BilletReading("B1", "RUN-TINY", "T01-S01", 1, 0.28, 2.5, 1280.0, 25.0, 100.000001),
            BilletReading("B2", "RUN-TINY", "T01-S02", 2, 0.28, 2.5, 1280.0, 25.0, 100.000002),
            BilletReading("B3", "RUN-TINY", "T01-S03", 3, 0.28, 2.5, 1280.0, 25.0, 100.000003),
        ]
        aligned = self.aligner.align_raw_readings(tiny, "RUN-TINY", self.rule)
        agg = self.agg.reduce_microbatch(aligned)
        est = self.agg.estimate(agg)
        self.assertAlmostEqual(est.mean_iacs_pct, 100.000002, places=9)
        self.assertAlmostEqual(est.var_iacs_pct, 2.0 / 3.0 * 1e-12, places=18)
        self.assertGreater(est.var_iacs_pct, 0.0)

    def test_padded_and_faulted_slots_have_zero_effect_on_reduction(self) -> None:
        clean = _build_billets(12)
        dirty = list(clean) + [
            BilletReading("F1", "RUN-AGG-01", "T01-S99", 99999, 0.28, -9.0, 1280.0, 25.0, 99.0),
            BilletReading("F2", "RUN-AGG-01", "T02-S99", 99998, 0.28, 2.5, -500.0, 25.0, 1.0),
        ]
        clean_mbs = self.aligner.align_sequence(
            self.loader.make_microbatches(clean, "RUN-AGG-01", batch_size=4, pad_to_full=False),
            self.rule,
        )
        dirty_mbs = self.aligner.align_sequence(
            self.loader.make_microbatches(dirty, "RUN-AGG-01", batch_size=9, pad_to_full=True),
            self.rule,
        )
        _, est_clean = self.agg.reduce_microbatches(clean_mbs, "RUN-AGG-01", self.rule.version_id)
        _, est_dirty = self.agg.reduce_microbatches(dirty_mbs, "RUN-AGG-01", self.rule.version_id)
        self.assertEqual(est_clean.digest_hex, est_dirty.digest_hex)
        self.assertEqual(est_clean.valid_count, 12)
        self.assertEqual(est_dirty.valid_count, 12)

    def test_empty_batch_produces_safe_zero_uniformity(self) -> None:
        empty = self.agg.empty_aggregate("RUN-EMPTY", self.rule.version_id)
        est = self.agg.estimate(empty)
        self.assertEqual(est.valid_count, 0)
        self.assertEqual(est.mean_iacs_pct, 0.0)
        self.assertEqual(est.var_iacs_pct, 0.0)
        self.assertEqual(est.uniformity_cv, 0.0)

    def test_cross_version_aggregate_merge_is_rejected(self) -> None:
        billets = _build_billets(4)
        a1 = self.agg.reduce_microbatch(self.aligner.align_raw_readings(billets[:2], "RUN-AGG-01", self.rule))
        v2 = FurnaceRuleVersion(version_id="v2.0-other")
        a2 = self.agg.reduce_microbatch(self.aligner.align_raw_readings(billets[2:], "RUN-AGG-01", v2))
        with self.assertRaises(ValueError):
            self.agg.merge_aggregates([a1, a2])

    def test_group_by_tray_partitions_exact_counts(self) -> None:
        billets = _build_billets(16)
        mbs = self.aligner.align_sequence(
            self.loader.make_microbatches(billets, "RUN-AGG-01", batch_size=5, pad_to_full=True),
            self.rule,
        )
        by_tray = self.agg.group_by_tray(mbs, "RUN-AGG-01", self.rule.version_id)
        self.assertEqual(sum(est.valid_count for _, est in by_tray.values()), 16)


if __name__ == "__main__":
    unittest.main()
