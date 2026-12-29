"""Run all smoke checks, or use --python-only where C++ execution is blocked."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from inferencebench.charts import render
from inferencebench.benchmark import file_hash
from inferencebench.python_runner import run as run_python

ROOT = Path(__file__).resolve().parents[1]


def latest_summary(prefix: str) -> Path:
    candidates = sorted((ROOT / "results").glob(f"{prefix}-*/summary.csv"), key=lambda path: path.stat().st_mtime_ns)
    if not candidates:
        raise FileNotFoundError(f"No {prefix} summary.csv")
    return candidates[-1]


def python_only_demo() -> None:
    subprocess.run([sys.executable, str(ROOT / "scripts/fetch_assets.py")], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "-m", "inferencebench.prepare", "--demo"], cwd=ROOT, check=True)
    model = ROOT / "models/squeezenet1.0-12.onnx"
    tensor = ROOT / "data/generated/input.bin"
    result_dir = ROOT / "results/local-python-demo"
    result_dir.mkdir(parents=True, exist_ok=True)
    result = run_python(model, tensor, warmup=2, iterations=20)
    timings_ms = np.asarray(result["latencies_ns"], dtype=np.float64) / 1_000_000
    summary = {
        "scope": "Python runner only; same pinned FP32 model and prepared tensor; no C++ or INT8 comparison",
        "model_sha256": file_hash(model), "tensor_sha256": file_hash(tensor),
        "top1_index": result["top1_index"], "warmup_runs": 2, "iterations": 20,
        "p50_ms": float(np.percentile(timings_ms, 50)),
        "p95_ms": float(np.percentile(timings_ms, 95)),
        "images_per_second": 20 * 1_000_000_000 / result["measured_wall_ns"],
    }
    (result_dir / "python.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (result_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    charts = render(ROOT / "docs/data/milestone3-summary.csv", ROOT / "docs/data/milestone4-summary.csv", result_dir / "example-charts")
    print(f"Python-only PASS: top-1={summary['top1_index']}, p50={summary['p50_ms']:.3f} ms, "
          f"p95={summary['p95_ms']:.3f} ms, throughput={summary['images_per_second']:.1f} images/s")
    print(f"Your Python measurements: {result_dir / 'summary.json'}")
    print("Example charts from published CI CSV snapshots: " + ", ".join(str(path) for path in charts))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python-only", action="store_true", help="run local FP32 Python inference without C++ or ONNX quantization")
    args = parser.parse_args()
    if args.python_only:
        python_only_demo()
        return
    for script, extra in (("run_milestone1.py", []),
                          ("run_milestone2.py", ["--config", "configs/smoke.json"]),
                          ("run_milestone3.py", ["--config", "configs/milestone3-smoke.json"]),
                          ("run_milestone4.py", ["--config", "configs/milestone4-smoke.json"])):
        print(f"\nRunning {script}...", flush=True)
        try:
            subprocess.run([sys.executable, str(ROOT / "scripts" / script), *extra], cwd=ROOT, check=True)
        except subprocess.CalledProcessError:
            if sys.platform == "win32":
                print("If Windows Application Control blocked a native .exe/.pyd, use "
                      "'python scripts/run_demo.py --python-only' for local inspection. "
                      "The full Python/C++ demo runs in GitHub Actions.", file=sys.stderr)
            raise
    charts = render(latest_summary("experiment"), latest_summary("optimization"), ROOT / "results" / "demo-charts")
    print("\nPASS: all four milestone checks completed.")
    print("Charts: " + ", ".join(str(path) for path in charts))


if __name__ == "__main__":
    main()
