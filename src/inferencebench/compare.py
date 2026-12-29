"""Verify the Python and C++ inference output contracts and values."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def compare(python_path: Path, cpp_path: Path, atol: float = 1e-4, rtol: float = 1e-4) -> dict:
    py = json.loads(python_path.read_text(encoding="utf-8"))
    cpp = json.loads(cpp_path.read_text(encoding="utf-8"))
    for key in ("schema_version", "ort_version", "input_name", "output_name", "output_shape",
                "batch_size", "concurrency", "intra_threads", "inter_threads"):
        if py[key] != cpp[key]:
            raise ValueError(f"{key} mismatch: {py[key]!r} != {cpp[key]!r}")
    a = np.asarray(py["scores"], dtype=np.float64)
    b = np.asarray(cpp["scores"], dtype=np.float64)
    batch_size = py["batch_size"]
    if a.shape != b.shape or a.size != batch_size * 1000 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Output size or finiteness mismatch")
    if not np.allclose(a, b, atol=atol, rtol=rtol):
        raise ValueError(f"Scores differ: max absolute error {np.max(np.abs(a - b))}")
    expected_top1 = np.argmax(a.reshape(batch_size, 1000), axis=1).tolist()
    if (py["top1_indices"] != cpp["top1_indices"] or py["top1_indices"] != expected_top1
            or py["top1_index"] != cpp["top1_index"] or py["top1_index"] != expected_top1[0]):
        raise ValueError("Top-1 predictions differ")
    return {"top1_index": py["top1_index"], "max_abs_error": float(np.max(np.abs(a - b))), "atol": atol, "rtol": rtol}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, default=Path("results/python.json"))
    parser.add_argument("--cpp", type=Path, default=Path("results/cpp.json"))
    args = parser.parse_args()
    result = compare(args.python, args.cpp)
    print(f"PASS: top-1 class {result['top1_index']}; max absolute error {result['max_abs_error']:.8g}")


if __name__ == "__main__":
    main()
