"""Run both inference processes and produce reproducible benchmark artifacts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil

from inferencebench.compare import compare

ROOT = Path(__file__).resolve().parents[2]


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    if set(config) != {"schema_version", "warmup_runs", "iterations", "sample_interval_ms"}:
        raise ValueError("Config must contain schema_version, warmup_runs, iterations, sample_interval_ms")
    if config["schema_version"] != 1:
        raise ValueError("Unsupported benchmark config schema")
    for key, minimum, maximum in (("warmup_runs", 0, 1000000), ("iterations", 1, 1000000), ("sample_interval_ms", 1, 1000)):
        value = config[key]
        if type(value) is not int or not minimum <= value <= maximum:
            raise ValueError(f"{key} must be an integer from {minimum} to {maximum}")
    return config


def sample_memory(process: psutil.Process, interval_s: float, stop: threading.Event, samples: list[int]) -> None:
    while not stop.is_set():
        try:
            samples.append(process.memory_info().rss)
        except psutil.Error:
            break
        stop.wait(interval_s)


def run_child(name: str, command: list[str], run_dir: Path, config: dict) -> tuple[dict, dict]:
    ready = run_dir / f"{name}.ready"
    start = run_dir / f"{name}.start"
    done = run_dir / f"{name}.done"
    for marker in (ready, start, done):
        marker.unlink(missing_ok=True)
    command += [
        "--warmup", str(config["warmup_runs"]),
        "--iterations", str(config["iterations"]),
        "--ready-file", str(ready),
        "--start-file", str(start),
        "--done-file", str(done),
        "--output", str(run_dir / f"{name}.json"),
    ]
    child = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    stop = threading.Event()
    sampler: threading.Thread | None = None
    samples: list[int] = []
    try:
        deadline = time.monotonic() + 120
        while not ready.exists():
            if child.poll() is not None:
                output, _ = child.communicate()
                raise RuntimeError(f"{name} exited before loading:\n{output}")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"{name} did not signal ready")
            time.sleep(0.01)
        process = psutil.Process(child.pid)
        baseline = process.memory_info().rss
        samples.append(baseline)
        sampler = threading.Thread(
            target=sample_memory,
            args=(process, config["sample_interval_ms"] / 1000, stop, samples),
            daemon=True,
        )
        sampler.start()
        start.touch()
        deadline = time.monotonic() + 120
        while not done.exists():
            if child.poll() is not None:
                output, _ = child.communicate()
                raise RuntimeError(f"{name} exited during benchmark:\n{output}")
            if time.monotonic() >= deadline:
                child.kill()
                output, _ = child.communicate()
                (run_dir / f"{name}.log").write_text(output, encoding="utf-8")
                raise TimeoutError(f"{name} benchmark timed out; runner output:\n{output}")
            time.sleep(0.005)
        stop.set()
        sampler.join(timeout=2)
        output, _ = child.communicate(timeout=30)
        (run_dir / f"{name}.log").write_text(output, encoding="utf-8")
        if child.returncode:
            raise RuntimeError(f"{name} failed with exit code {child.returncode}:\n{output}")
        result = json.loads((run_dir / f"{name}.json").read_text(encoding="utf-8"))
        memory = {
            "baseline_bytes": baseline,
            "peak_observed_bytes": max(samples),
            "delta_observed_bytes": max(samples) - baseline,
            "sample_count": len(samples),
            "sample_interval_ms": config["sample_interval_ms"],
            "scope": "process RSS/working set sampled after model load, through warm-up and measurement",
        }
        print(output.strip())
        return result, memory
    finally:
        stop.set()
        if sampler is not None and sampler.is_alive():
            sampler.join(timeout=2)
        if child.poll() is None:
            child.kill()
            child.communicate()
        for marker in (ready, start, done):
            marker.unlink(missing_ok=True)


def stats(result: dict, memory: dict, config: dict) -> dict:
    timings = np.asarray(result["latencies_ns"], dtype=np.int64)
    if result["schema_version"] != 2 or result["warmup_runs"] != config["warmup_runs"]:
        raise ValueError("Runner configuration does not match requested run")
    if result["iterations"] != config["iterations"] or timings.size != config["iterations"]:
        raise ValueError("Runner did not return the requested number of timings")
    if np.any(timings <= 0) or result["measured_wall_ns"] <= 0:
        raise ValueError("Runner returned invalid timing values")
    ms = timings / 1_000_000
    batch_size = result["batch_size"]
    requests_per_second = result["iterations"] * 1_000_000_000 / result["measured_wall_ns"]
    return {
        "runner": result["runner"],
        "batch_size": batch_size,
        "concurrency": result["concurrency"],
        "intra_threads": result["intra_threads"],
        "sample_count": int(timings.size),
        "mean_ms": float(np.mean(ms)),
        "p50_ms": float(np.percentile(ms, 50, method="linear")),
        "p95_ms": float(np.percentile(ms, 95, method="linear")),
        "p99_ms": float(np.percentile(ms, 99, method="linear")),
        "measured_wall_s": result["measured_wall_ns"] / 1_000_000_000,
        "requests_per_second": requests_per_second,
        "images_per_second": requests_per_second * batch_size,
        **memory,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.json"))
    parser.add_argument("--model", type=Path, default=Path("models/squeezenet1.0-12.onnx"))
    parser.add_argument("--tensor", type=Path, default=Path("data/generated/input.bin"))
    parser.add_argument("--cpp", type=Path, default=Path("build/inferencebench_cpp.exe" if sys.platform == "win32" else "build/inferencebench_cpp"))
    parser.add_argument("--ort-lib", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    model, tensor, cpp = (path.resolve() for path in (args.model, args.tensor, args.cpp))
    library = args.ort_lib.resolve() if args.ort_lib else Path(ort.__file__).parent / "capi" / ("onnxruntime.dll" if sys.platform == "win32" else "libonnxruntime.so")
    for path in (model, tensor, cpp, library):
        if not path.is_file():
            raise FileNotFoundError(path)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = args.output_dir.resolve() if args.output_dir else ROOT / "results" / f"benchmark-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)
    saved_tensor = run_dir / "input.bin"
    shutil.copyfile(tensor, saved_tensor)
    manifest = tensor.with_suffix(".json")
    if manifest.exists():
        shutil.copyfile(manifest, run_dir / "input_manifest.json")
    metadata = {
        "schema_version": 1,
        "run_id": run_id,
        "config": config,
        "model": {"path": str(model), "sha256": file_hash(model)},
        "tensor": {"path": str(saved_tensor), "source_path": str(tensor), "sha256": file_hash(saved_tensor)},
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
            "ram_bytes": psutil.virtual_memory().total,
            "python_version": platform.python_version(),
            "onnxruntime_version": ort.__version__,
            "ort_intra_op_threads": 1,
            "ort_inter_op_threads": 1,
        },
        "timing_boundary": "already-prepared tensor passed to one blocking ONNX Runtime Run call; model load, preprocessing, warm-up and output serialization excluded",
        "percentile_method": "NumPy linear interpolation",
    }
    (run_dir / "run_config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    common = ["--model", str(model), "--tensor", str(saved_tensor)]
    python_result, python_memory = run_child("python", [sys.executable, "-m", "inferencebench.python_runner", *common], run_dir, config)
    cpp_result, cpp_memory = run_child("cpp", [str(cpp), "--ort-lib", str(library), *common], run_dir, config)
    comparison = compare(run_dir / "python.json", run_dir / "cpp.json")
    rows = [stats(python_result, python_memory, config), stats(cpp_result, cpp_memory, config)]
    summary = {"run_id": run_id, "comparison": comparison, "runners": rows}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (run_dir / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['runner']}: p50={row['p50_ms']:.3f} ms, p95={row['p95_ms']:.3f} ms, p99={row['p99_ms']:.3f} ms, throughput={row['images_per_second']:.1f} images/s")
    print(f"Comparison PASS; results: {run_dir}")


if __name__ == "__main__":
    main()
