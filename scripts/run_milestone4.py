"""Fetch the pinned model, build C++, and run the FP32/INT8 experiment."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/milestone4.json"))
    parser.add_argument("--ort-lib", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    subprocess.run([sys.executable, "scripts/fetch_assets.py"], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "-m", "inferencebench.prepare", "--demo"], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "scripts/build_cpp.py"], cwd=ROOT, check=True)
    command = [sys.executable, "-m", "inferencebench.optimization", "--config", str(args.config.resolve())]
    if args.ort_lib:
        command += ["--ort-lib", str(args.ort_lib.resolve())]
    if args.output_dir:
        command += ["--output-dir", str(args.output_dir.resolve())]
    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
