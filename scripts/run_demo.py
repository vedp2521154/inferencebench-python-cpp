"""Run the four milestone smoke checks and generate charts in one command."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from inferencebench.charts import render

ROOT = Path(__file__).resolve().parents[1]


def latest_summary(prefix: str) -> Path:
    candidates = sorted((ROOT / "results").glob(f"{prefix}-*/summary.csv"), key=lambda path: path.stat().st_mtime_ns)
    if not candidates:
        raise FileNotFoundError(f"No {prefix} summary.csv")
    return candidates[-1]


def main() -> None:
    for script, extra in (("run_milestone1.py", []),
                          ("run_milestone2.py", ["--config", "configs/smoke.json"]),
                          ("run_milestone3.py", ["--config", "configs/milestone3-smoke.json"]),
                          ("run_milestone4.py", ["--config", "configs/milestone4-smoke.json"])):
        print(f"\nRunning {script}...", flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / script), *extra], cwd=ROOT, check=True)
    charts = render(latest_summary("experiment"), latest_summary("optimization"), ROOT / "results" / "demo-charts")
    print("\nPASS: all four milestone checks completed.")
    print("Charts: " + ", ".join(str(path) for path in charts))


if __name__ == "__main__":
    main()
