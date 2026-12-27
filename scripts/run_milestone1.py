"""Fetch, prepare, build, run both languages, and verify their outputs."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]


def invoke(*args: str) -> None:
    subprocess.run(args, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="optional real image; default is a generated smoke-test image")
    parser.add_argument("--ort-lib", type=Path, help="ONNX Runtime shared library path (needed when the wheel does not include a separate library)")
    args = parser.parse_args()
    invoke(sys.executable, "scripts/fetch_assets.py")
    prepare = [sys.executable, "-m", "inferencebench.prepare"]
    prepare += ["--image", str(args.image.resolve())] if args.image else ["--demo"]
    invoke(*prepare)
    invoke(sys.executable, "scripts/build_cpp.py")
    invoke(sys.executable, "-m", "inferencebench.python_runner")
    capi = Path(ort.__file__).parent / "capi"
    library = args.ort_lib.resolve() if args.ort_lib else capi / ("onnxruntime.dll" if sys.platform == "win32" else "libonnxruntime.so")
    if not library.exists():
        raise RuntimeError(f"ONNX Runtime shared library not found: {library}; pass --ort-lib PATH")
    executable = ROOT / "build" / ("inferencebench_cpp.exe" if sys.platform == "win32" else "inferencebench_cpp")
    invoke(str(executable), "--ort-lib", str(library))
    invoke(sys.executable, "-m", "inferencebench.compare")


if __name__ == "__main__":
    main()
