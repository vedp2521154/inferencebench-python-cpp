"""Check that published CSV snapshots can regenerate readable charts."""

from __future__ import annotations

import tempfile
import unittest
import csv
from pathlib import Path

from inferencebench.charts import render

ROOT = Path(__file__).resolve().parents[1]


class ChartTests(unittest.TestCase):
    def test_example_summaries_render(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            first, second = render(ROOT / "docs/data/milestone3-summary.csv",
                                   ROOT / "docs/data/milestone4-summary.csv", Path(directory))
            self.assertIn("Images per second", first.read_text(encoding="utf-8"))
            optimized_chart = second.read_text(encoding="utf-8")
            self.assertIn("FP32 versus INT8 latency", optimized_chart)
            self.assertIn("2.10", optimized_chart)
            self.assertIn("2.86", optimized_chart)

    def test_smoke_grid_with_fewer_settings_renders(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            sources = (ROOT / "docs/data/milestone3-summary.csv", ROOT / "docs/data/milestone4-summary.csv")
            targets = (directory / "m3.csv", directory / "m4.csv")
            for source, target in zip(sources, targets):
                with source.open(encoding="utf-8", newline="") as stream:
                    reader = csv.DictReader(stream)
                    fields = reader.fieldnames
                    rows = [row for row in reader if (int(row["batch_size"]) <= 2 if "batch_size" in row
                                                       else int(row["intra_threads"]) == 1)]
                with target.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)
            first, second = render(*targets, directory / "charts")
            self.assertIn("Batch 2", first.read_text(encoding="utf-8"))
            self.assertNotIn("2 thread", second.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
