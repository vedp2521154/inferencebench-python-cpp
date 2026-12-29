"""Prepare the dynamic model and run the repeated comparison experiment."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="optional image; default is the generated smoke-test image")
    parser.add_argument("--config", type=Path, default=Path("configs/milestone3.json"))
    parser.add_argument("--ort-lib", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    subprocess.run([sys.executable, "scripts/fetch_assets.py"], cwd=ROOT, check=True)
    prepare = [sys.executable, "-m", "inferencebench.prepare"]
    prepare += ["--image", str(args.image.resolve())] if args.image else ["--demo"]
    subprocess.run(prepare, cwd=ROOT, check=True)
    subprocess.run([sys.executable, "scripts/build_dynamic_model.py"], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "scripts/build_cpp.py"], cwd=ROOT, check=True)
    experiment = [sys.executable, "-m", "inferencebench.experiment", "--config", str(args.config.resolve())]
    if args.ort_lib:
        experiment += ["--ort-lib", str(args.ort_lib.resolve())]
    if args.output_dir:
        experiment += ["--output-dir", str(args.output_dir.resolve())]
    subprocess.run(experiment, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
