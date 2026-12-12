"""Unit tests for billet_loader window boundaries, padding masks, and deterministic sharding."""

from __future__ import annotations

import unittest

from mocu_infiltrate.billet_loader import (
    BilletLoaderService,
    BilletReading,
    FurnaceWindow,
)


def _sample_reading(
    idx: int,
    run_id: str = "RUN-01",
    tray_slot: str | None = None,
    sample_ts: int | None = None,
    iacs: float = 42.5,
) -> BilletReading:
    return BilletReading(
        billet_sn=f"MCB-{idx:04d}",
        furnace_run=run_id,
        tray_slot=tray_slot or f"T{(idx % 4) + 1:02d}-S{(idx // 4) + 1:02d}",
        sample_ts=1_000 + idx * 10 if sample_ts is None else sample_ts,
        skeleton_porosity=0.28,
        vacuum_pa=2.4,
        soak_temp_c=1280.0,
        cu_mass_pct=25.0,
        iacs_pct=iacs,
    )


class TestBilletLoader(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = BilletLoaderService()

    def test_half_open_window_prevents_boundary_double_count(self) -> None:
        w1 = FurnaceWindow("RUN-01", start_ts=1000, end_ts=2000)
        w2 = FurnaceWindow("RUN-02", start_ts=2000, end_ts=3000)
        readings = [
            _sample_reading(1, "RUN-01", sample_ts=1000),
            _sample_reading(2, "RUN-01", sample_ts=1999),
            _sample_reading(3, "RUN-02", sample_ts=2000),
            _sample_reading(4, "RUN-02", sample_ts=2999),
            _sample_reading(5, "RUN-03", sample_ts=3000),
        ]
        buckets = self.svc.split_windows(readings, [w1, w2])
        self.assertEqual([r.billet_sn for r in buckets["RUN-01"]], ["MCB-0001", "MCB-0002"])
        self.assertEqual([r.billet_sn for r in buckets["RUN-02"]], ["MCB-0003", "MCB-0004"])
        in_w1, out_w1 = self.svc.filter_window(readings, w1)
        self.assertEqual(len(in_w1), 2)
        self.assertEqual(len(out_w1), 3)

    def test_padded_microbatches_set_zero_weight_and_false_mask(self) -> None:
        readings = [_sample_reading(i) for i in range(10)]
        batches = self.svc.make_microbatches(readings, "RUN-01", batch_size=4, pad_to_full=True)
        self.assertEqual(len(batches), 3)
        self.assertEqual(batches[0].pad_count, 0)
        self.assertEqual(batches[2].pad_count, 2)
        self.assertEqual(batches[2].valid_mask, (True, True, False, False))
        for item, flag in zip(batches[2].items, batches[2].valid_mask):
            if not flag:
                self.assertTrue(item.is_pad)
                self.assertEqual(item.sample_weight, 0.0)

    def test_extra_padding_injection_preserves_active_count(self) -> None:
        readings = [_sample_reading(i) for i in range(3)]
        batch = self.svc.make_microbatches(readings, "RUN-01", batch_size=3, pad_to_full=False)[0]
        extended = self.svc.inject_extra_padding(batch, extra_pads=5)
        self.assertEqual(extended.active_count, 3)
        self.assertEqual(extended.pad_count, 5)
        self.assertEqual(len(extended.items), 8)
        self.assertEqual(extended.valid_mask.count(False), 5)

    def test_deterministic_sharding_preserves_exact_multiset_under_shuffle(self) -> None:
        readings = [_sample_reading(i) for i in range(29)]
        shuffled = self.svc.deterministic_shuffle(readings, seed=42)
        parts_a = self.svc.shard_billets(readings, "RUN-01", num_shards=4, batch_size=5)
        parts_b = self.svc.shard_billets(shuffled, "RUN-01", num_shards=4, batch_size=5)
        keys_a = sorted(
            item.canonical_key()
            for p in parts_a
            for mb in p.microbatches
            for item, ok in zip(mb.items, mb.valid_mask)
            if ok
        )
        keys_b = sorted(
            item.canonical_key()
            for p in parts_b
            for mb in p.microbatches
            for item, ok in zip(mb.items, mb.valid_mask)
            if ok
        )
        self.assertEqual(keys_a, keys_b)
        self.assertEqual(len(keys_a), 29)

    def test_payload_digest_is_order_invariant(self) -> None:
        readings = [_sample_reading(i, iacs=42.0 + i * 0.05) for i in range(15)]
        shuffled = self.svc.deterministic_shuffle(readings, seed=77)
        self.assertEqual(self.svc.payload_digest(readings), self.svc.payload_digest(shuffled))

    def test_invalid_batch_or_shard_sizes_raise(self) -> None:
        readings = [_sample_reading(1)]
        with self.assertRaises(ValueError):
            self.svc.make_microbatches(readings, "RUN-01", batch_size=0)
        with self.assertRaises(ValueError):
            self.svc.shard_billets(readings, "RUN-01", num_shards=0, batch_size=4)


if __name__ == "__main__":
    unittest.main()
