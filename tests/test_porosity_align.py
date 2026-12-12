"""Unit tests for porosity_align normalization, zero-scale clamping, and sentinel isolation."""

from __future__ import annotations

import math
import unittest

from mocu_infiltrate.billet_loader import BilletLoaderService, BilletReading
from mocu_infiltrate.furnace_state import FurnaceRuleVersion
from mocu_infiltrate.porosity_align import PorosityAlignService


def _mk_reading(**overrides: object) -> BilletReading:
    base = {
        "billet_sn": "MCB-ALIGN-01",
        "furnace_run": "RUN-AL-01",
        "tray_slot": "T01-S01",
        "sample_ts": 5000,
        "skeleton_porosity": 0.28,
        "vacuum_pa": 2.5,
        "soak_temp_c": 1280.0,
        "cu_mass_pct": 25.0,
        "iacs_pct": 42.5,
        "is_pad": False,
        "sample_weight": 1.0,
    }
    base.update(overrides)
    return BilletReading(**base)  # type: ignore[arg-type]


class TestPorosityAlign(unittest.TestCase):
    def setUp(self) -> None:
        self.loader = BilletLoaderService()
        self.aligner = PorosityAlignService()
        self.rule = FurnaceRuleVersion(version_id="v1.0-test")

    def test_center_reading_normalizes_to_zero_features(self) -> None:
        mb = self.loader.make_microbatches([_mk_reading()], "RUN-AL-01", batch_size=1)[0]
        aligned = self.aligner.align_microbatch(mb, self.rule)
        self.assertEqual(aligned.sentinel_report.valid_slots, 1)
        b = aligned.billets[0]
        self.assertTrue(b.valid)
        self.assertAlmostEqual(b.norm_porosity, 0.0, places=9)
        self.assertAlmostEqual(b.norm_temp, 0.0, places=9)
        self.assertAlmostEqual(b.norm_vacuum, 0.0, places=9)
        self.assertAlmostEqual(b.norm_cu_mass, 0.0, places=9)

    def test_thermocouple_and_nan_sentinels_are_isolated_with_zero_contribution(self) -> None:
        readings = [
            _mk_reading(billet_sn="OK-1"),
            _mk_reading(billet_sn="TC-OPEN", soak_temp_c=-999.0),
            _mk_reading(billet_sn="VAC-NEG", vacuum_pa=-1.0),
            _mk_reading(billet_sn="NAN-IACS", iacs_pct=float("nan")),
            _mk_reading(billet_sn="INF-CU", cu_mass_pct=float("inf")),
            _mk_reading(billet_sn="POR-ZERO", skeleton_porosity=0.0),
        ]
        aligned = self.aligner.align_raw_readings(readings, "RUN-AL-01", self.rule)
        self.assertEqual(aligned.sentinel_report.valid_slots, 1)
        self.assertEqual(aligned.sentinel_report.sentinel_fault_slots, 5)
        for b in aligned.billets[1:]:
            self.assertFalse(b.valid)
            self.assertEqual(b.effective_weight, 0.0)
            self.assertEqual(b.iacs_pct, 0.0)
            self.assertEqual(b.feature_vector(), (0.0, 0.0, 0.0, 0.0))

    def test_padding_slots_force_strict_zero_features_and_weight(self) -> None:
        readings = [_mk_reading(billet_sn="OK-1"), _mk_reading(billet_sn="OK-2")]
        mb = self.loader.make_microbatches(readings, "RUN-AL-01", batch_size=5, pad_to_full=True)[0]
        aligned = self.aligner.align_microbatch(mb, self.rule)
        self.assertEqual(aligned.sentinel_report.valid_slots, 2)
        self.assertEqual(aligned.sentinel_report.padded_slots, 3)
        self.assertEqual(aligned.sentinel_report.sentinel_fault_slots, 0)
        for b in aligned.billets[2:]:
            self.assertFalse(b.valid)
            self.assertEqual(b.fault_code, "PAD_SLOT")
            self.assertEqual(b.effective_weight, 0.0)
            self.assertEqual(b.feature_vector(), (0.0, 0.0, 0.0, 0.0))

    def test_zero_scale_rule_guards_against_division_by_zero_and_clamps(self) -> None:
        degenerate_rule = FurnaceRuleVersion(
            version_id="v1.0-zero-scale",
            porosity_scale=0.0,
            temp_scale_c=0.0,
            vacuum_scale_pa=0.0,
            cu_scale_pct=0.0,
        )
        reading = _mk_reading(skeleton_porosity=0.35, soak_temp_c=1320.0, vacuum_pa=5000.0, cu_mass_pct=30.0)
        aligned = self.aligner.align_raw_readings([reading], "RUN-AL-01", degenerate_rule)
        b = aligned.billets[0]
        self.assertTrue(b.valid)
        for coord in b.feature_vector():
            self.assertTrue(math.isfinite(coord))
            self.assertLessEqual(abs(coord), 12.0)

    def test_high_vacuum_log_scaling_remains_finite_and_bounded(self) -> None:
        reading = _mk_reading(vacuum_pa=5.0e7)
        aligned = self.aligner.align_raw_readings([reading], "RUN-AL-01", self.rule)
        b = aligned.billets[0]
        self.assertTrue(b.valid)
        self.assertTrue(math.isfinite(b.norm_vacuum))
        self.assertGreater(b.norm_vacuum, 0.0)
        self.assertLessEqual(b.norm_vacuum, 12.0)

    def test_version_id_propagates_to_aligned_microbatch_and_billets(self) -> None:
        custom = FurnaceRuleVersion(version_id="v2.4-custom")
        aligned = self.aligner.align_raw_readings([_mk_reading()], "RUN-AL-01", custom)
        self.assertEqual(aligned.version_id, "v2.4-custom")
        self.assertEqual(aligned.billets[0].version_id, "v2.4-custom")


if __name__ == "__main__":
    unittest.main()
