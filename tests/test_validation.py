import csv
import json
import math
from pathlib import Path
import tempfile
import unittest
import numpy as np
from adaptive_3dgs.validation import (SCENARIOS, SyntheticBandwidthTrace,
    generate_bandwidth_trace, generate_bandwidth_dataset)
from adaptive_3dgs.catalog import prepare_trace
from adaptive_3dgs.streaming import BandwidthTrace
from types import SimpleNamespace


class SyntheticTraceTests(unittest.TestCase):
    def test_short_sequence_trace_is_readable_for_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            info = prepare_trace(path, [SimpleNamespace(duration=4/30)], seed=7)
            trace = BandwidthTrace.from_csv(info["trace"])
            metadata = json.loads((path/"bandwidth.csv.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["split"], "test")
            self.assertEqual(metadata["scenario"], "Std4G")
            self.assertEqual(len(trace.mbps), 2)
            self.assertTrue(np.all(trace.mbps > 0))

    def test_training_profiles_keep_support_and_query_traces_separate(self):
        for profile in ("Std4G", "Ext4G", "Std5G", "Ext5G"):
            support, query = [generate_bandwidth_trace(profile, 40, split="train", trace_index=i)
                              for i in (0, 1)]
            self.assertFalse(np.array_equal(support.mbps, query.mbps))
            self.assertTrue(np.isfinite(BandwidthTrace(query.mbps).download(1_000_000, 0)))

    def test_seed_split_and_index_are_independent_and_reproducible(self):
        a = generate_bandwidth_trace("Std4G", seed=42, split="train", trace_index=0)
        b = generate_bandwidth_trace("Std4G", seed=42, split="train", trace_index=0)
        c = generate_bandwidth_trace("Std4G", seed=42, split="test", trace_index=0)
        d = generate_bandwidth_trace("Std4G", seed=42, split="train", trace_index=1)
        np.testing.assert_array_equal(a.mbps, b.mbps)
        self.assertFalse(np.array_equal(a.mbps, c.mbps))
        self.assertFalse(np.array_equal(a.mbps, d.mbps))
        self.assertNotEqual(a.metadata["seed_namespace"], c.metadata["seed_namespace"])
        self.assertTrue(a.metadata["synthetic"])

    def test_scenarios_have_stated_ranges_and_extreme_real_outages(self):
        for scenario in SCENARIOS:
            trace = generate_bandwidth_trace(scenario, duration_seconds=60, seed=12)
            lower, upper = trace.metadata["range_mbps"]
            self.assertTrue(np.all(trace.mbps >= lower))
            self.assertTrue(np.all(trace.mbps <= upper))
            if scenario.startswith("Ext"):
                self.assertTrue(np.any(trace.mbps == 0))
                self.assertGreater(trace.mbps[-1], 0)
            else:
                self.assertTrue(np.all(trace.mbps > 0))
            if scenario == "WiFi":
                self.assertEqual(trace.metadata["range_mbps"], [2000.0, 4000.0])

    def test_fractional_interval_and_exact_duration(self):
        trace = generate_bandwidth_trace("Std4G", duration_seconds=2.25, interval_seconds=0.5)
        np.testing.assert_allclose(trace.time_s, [0, 0.5, 1, 1.5, 2, 2.25])
        self.assertEqual(trace.duration_seconds, 2.25)
        self.assertEqual(trace.bandwidth_at(0.5), trace.mbps[1])
        self.assertEqual(trace.bandwidth_at(100), trace.mbps[-1])

    def test_transfer_integrates_zero_bandwidth_in_seconds(self):
        trace = SyntheticBandwidthTrace(np.array([0, 0.5, 1, 1.5]), np.array([8., 0, 8]), 0.5, {"synthetic": True})
        self.assertAlmostEqual(trace.transfer_seconds(750_000), 1.25)
        self.assertAlmostEqual(trace.transfer_seconds(250_000, 0.5), 0.75)
        self.assertAlmostEqual(trace.transfer_seconds(500_000, 1.5), 0.5)
        self.assertEqual(trace.transfer_seconds(0, 0.5), 0)
        outage = SyntheticBandwidthTrace(np.array([0, 1, 2]), np.array([8., 0]), 1, {"synthetic": True})
        self.assertTrue(math.isinf(outage.transfer_seconds(2_000_000)))

    def test_dataset_csv_metadata_and_no_split_collision(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = generate_bandwidth_dataset(directory, seeds=(3, 7), duration_seconds=3,
                                               scenarios=("Std4G",), traces_per_seed=2)
            self.assertEqual(len(paths), 8)
            self.assertEqual(len(set(paths)), 8)
            with paths[0].open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 3)
            self.assertEqual(float(rows[0]["time_s"]), 0)
            metadata = json.loads(paths[0].with_suffix(".csv.json").read_text(encoding="utf-8"))
            self.assertTrue(metadata["synthetic"])
            self.assertEqual(metadata["units"]["time"], "seconds")
            with self.assertRaises(ValueError):
                generate_bandwidth_dataset(directory, seeds=(1, 1))

    def test_invalid_trace_parameters(self):
        for kwargs in ({"scenario": "measured"}, {"scenario": "Std4G", "split": "same"},
                       {"scenario": "Std4G", "duration_seconds": 0},
                       {"scenario": "Std4G", "interval_seconds": -1}):
            with self.assertRaises(ValueError):
                generate_bandwidth_trace(**kwargs)


if __name__ == "__main__":
    unittest.main()
