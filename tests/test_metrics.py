"""Check the benchmark definitions independently of a particular ML model."""

import unittest

from inferencebench.benchmark import stats
from inferencebench.experiment import aggregate


class MetricDefinitionsTest(unittest.TestCase):
    def test_batch_throughput_uses_wall_time(self) -> None:
        result = {
            "schema_version": 2,
            "runner": "python",
            "batch_size": 2,
            "concurrency": 1,
            "intra_threads": 1,
            "warmup_runs": 3,
            "iterations": 4,
            "latencies_ns": [1_000_000, 2_000_000, 3_000_000, 4_000_000],
            "measured_wall_ns": 20_000_000,
        }
        memory = {"baseline_bytes": 100, "peak_observed_bytes": 120, "delta_observed_bytes": 20,
                  "sample_count": 2, "sample_interval_ms": 5, "scope": "test"}
        measured = stats(result, memory, {"warmup_runs": 3, "iterations": 4})
        self.assertEqual(measured["p50_ms"], 2.5)
        self.assertAlmostEqual(measured["p95_ms"], 3.85)
        self.assertEqual(measured["requests_per_second"], 200)
        self.assertEqual(measured["images_per_second"], 400)

    def test_repetition_summary_keeps_variation(self) -> None:
        rows = [
            {"batch_size": 1, "intra_threads": 2, "concurrency": 1, "runner": "cpp",
             "p50_ms": 2.0, "p95_ms": 3.0, "p99_ms": 4.0, "images_per_second": 90.0,
             "peak_observed_bytes": 1048576, "failed_requests": 0},
            {"batch_size": 1, "intra_threads": 2, "concurrency": 1, "runner": "cpp",
             "p50_ms": 4.0, "p95_ms": 5.0, "p99_ms": 6.0, "images_per_second": 110.0,
             "peak_observed_bytes": 2097152, "failed_requests": 0},
        ]
        row = aggregate(rows)[0]
        self.assertEqual(row["repetitions"], 2)
        self.assertEqual(row["median_p50_ms"], 3.0)
        self.assertEqual(row["median_images_per_second"], 100.0)
        self.assertEqual((row["min_images_per_second"], row["max_images_per_second"]), (90.0, 110.0))


if __name__ == "__main__":
    unittest.main()
