"""Repeat controlled Python/C++ batch, thread, and concurrency experiments."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import shutil
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil

from inferencebench.benchmark import ROOT, file_hash, run_child, stats
from inferencebench.compare import compare


def read_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {"schema_version", "batch_sizes", "intra_threads", "concurrency_levels", "repetitions",
                "warmup_runs", "iterations", "sample_interval_ms"}
    if set(config) != required or config["schema_version"] != 1:
        raise ValueError("Invalid experiment config schema")
    for key, allowed in (("batch_sizes", {1, 2, 4}), ("intra_threads", set(range(1, 65))),
                         ("concurrency_levels", set(range(1, 65)))):
        values = config[key]
        if not isinstance(values, list) or not values or any(type(v) is not int or v not in allowed for v in values) or len(values) != len(set(values)):
            raise ValueError(f"Invalid {key}")
    for key, low, high in (("repetitions", 2, 100), ("warmup_runs", 0, 100000),
                           ("iterations", 1, 100000), ("sample_interval_ms", 1, 1000)):
        value = config[key]
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"Invalid {key}")
    if max(config["concurrency_levels"]) > config["iterations"]:
        raise ValueError("Concurrency cannot exceed measured request count")
    return config


def aggregate(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[int, int, int, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["batch_size"], row["intra_threads"], row["concurrency"], row["runner"])].append(row)
    summary = []
    for (batch, threads, concurrency, runner), group in sorted(grouped.items()):
        throughput = [row["images_per_second"] for row in group]
        summary.append({
            "batch_size": batch,
            "intra_threads": threads,
            "concurrency": concurrency,
            "runner": runner,
            "repetitions": len(group),
            "median_p50_ms": float(np.median([row["p50_ms"] for row in group])),
            "median_p95_ms": float(np.median([row["p95_ms"] for row in group])),
            "median_p99_ms": float(np.median([row["p99_ms"] for row in group])),
            "median_images_per_second": float(np.median(throughput)),
            "min_images_per_second": float(min(throughput)),
            "max_images_per_second": float(max(throughput)),
            "median_peak_process_mib": float(np.median([row["peak_observed_bytes"] for row in group]) / 1048576),
            "failed_requests": int(sum(row["failed_requests"] for row in group)),
        })
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, summary: list[dict], metadata: dict) -> None:
    lines = [
        "# InferenceBench: repeated CPU comparison", "",
        f"Run ID: `{metadata['run_id']}`", "",
        f"Platform: `{metadata['environment']['platform']}`; CPU: `{metadata['environment']['processor']}`; "
        f"logical cores: {metadata['environment']['logical_cpu_count']}; RAM: {metadata['environment']['ram_bytes'] / 1073741824:.1f} GiB; "
        f"ONNX Runtime: {metadata['environment']['onnxruntime_version']}.", "",
        f"Model SHA-256: `{metadata['model_sha256']}`; base tensor SHA-256: `{metadata['base_tensor_sha256']}`.", "",
        "Both language runners use the same ONNX Runtime CPU provider, dynamic model, prepared inputs, settings, and machine. "
        "Each condition runs at least twice; runner order alternates by repetition. A concurrency level uses that many "
        "worker threads sharing one inference session per process. Each request contains the listed batch size.", "",
        "| Batch | ORT intra threads | Concurrent requests | Runner | Median p50 ms | Median p95 ms | Median p99 ms | Median images/s | Images/s range | Median peak process MiB |",
        "| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary:
        lines.append(f"| {row['batch_size']} | {row['intra_threads']} | {row['concurrency']} | {row['runner']} | "
                     f"{row['median_p50_ms']:.3f} | {row['median_p95_ms']:.3f} | {row['median_p99_ms']:.3f} | "
                     f"{row['median_images_per_second']:.1f} | {row['min_images_per_second']:.1f}–{row['max_images_per_second']:.1f} | "
                     f"{row['median_peak_process_mib']:.1f} |")
    lines += [
        "", "## Interpretation and limits", "",
        "- Latency is one blocking inference call on an already prepared tensor. Model load, image preprocessing, warm-up, and JSON writing are excluded. Concurrent-request wall time includes worker release/join overhead.",
        "- Throughput uses total completed images divided by the measured wall interval; it is not inferred from a percentile. p50/p95/p99 use linear interpolation. Raw per-request latencies are in each case's runner JSON.",
        "- Memory is sampled process RSS/working set after model load through warm-up and measurement. It includes runtime and language memory, may miss brief peaks, and is not model-only memory.",
        "- The input is one generated image repeated within batches. This is a reproducible performance workload, not an accuracy benchmark or a representative production traffic mix.",
        "- These measurements come from this machine and these short runs. CPU contention, frequency changes, cache state, and CI host noise can change results. Do not generalize a language winner from this report.",
        "- Each case compares all output scores and per-image top-1 predictions before inclusion in the summary. Failed runs stop the experiment; successful rows have zero failed requests.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/milestone3.json"))
    parser.add_argument("--model", type=Path, default=Path("models/squeezenet1.0-12-dynamic.onnx"))
    parser.add_argument("--tensor", type=Path, default=Path("data/generated/input.bin"))
    parser.add_argument("--cpp", type=Path, default=Path("build/inferencebench_cpp.exe" if sys.platform == "win32" else "build/inferencebench_cpp"))
    parser.add_argument("--ort-lib", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    config = read_config(args.config)
    model, tensor, cpp = (path.resolve() for path in (args.model, args.tensor, args.cpp))
    library = args.ort_lib.resolve() if args.ort_lib else Path(ort.__file__).parent / "capi" / ("onnxruntime.dll" if sys.platform == "win32" else "libonnxruntime.so")
    for path in (model, tensor, cpp, library):
        if not path.is_file():
            raise FileNotFoundError(path)
    source_image = np.fromfile(tensor, dtype="<f4")
    if source_image.size != 3 * 224 * 224:
        raise ValueError("Expected one prepared 3x224x224 image tensor")
    source_image = source_image.reshape(1, 3, 224, 224)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = args.output_dir.resolve() if args.output_dir else ROOT / "results" / f"experiment-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)
    input_dir = run_dir / "inputs"
    input_dir.mkdir()
    shutil.copyfile(tensor, input_dir / "batch1.bin")
    manifest = tensor.with_suffix(".json")
    if manifest.exists():
        shutil.copyfile(manifest, input_dir / "input_manifest.json")
    for batch in config["batch_sizes"]:
        if batch != 1:
            np.repeat(source_image, batch, axis=0).astype("<f4", copy=False).tofile(input_dir / f"batch{batch}.bin")
    model_metadata = model.with_suffix(".json")
    if model_metadata.exists():
        shutil.copyfile(model_metadata, run_dir / "model_metadata.json")
    metadata = {
        "schema_version": 1,
        "run_id": run_id,
        "config": config,
        "model_path": str(model),
        "model_sha256": file_hash(model),
        "base_tensor_sha256": file_hash(tensor),
        "input_sha256": {str(batch): file_hash(input_dir / f"batch{batch}.bin") for batch in config["batch_sizes"]},
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
            "ram_bytes": psutil.virtual_memory().total,
            "python_version": platform.python_version(),
            "onnxruntime_version": ort.__version__,
            "provider": "CPUExecutionProvider",
            "inter_op_threads": 1,
            "ort_log_severity": "error",
        },
    }
    (run_dir / "run_config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    rows = []
    case_count = 0
    for batch in config["batch_sizes"]:
        for threads in config["intra_threads"]:
            for concurrency in config["concurrency_levels"]:
                for repetition in range(config["repetitions"]):
                    case_count += 1
                    case = run_dir / "cases" / f"b{batch}-t{threads}-c{concurrency}-r{repetition + 1}"
                    case.mkdir(parents=True)
                    common = ["--model", str(model), "--tensor", str(input_dir / f"batch{batch}.bin"),
                              "--batch-size", str(batch), "--intra-threads", str(threads), "--concurrency", str(concurrency)]
                    order = ("python", "cpp") if repetition % 2 == 0 else ("cpp", "python")
                    for runner in order:
                        command = ([sys.executable, "-m", "inferencebench.python_runner", *common]
                                   if runner == "python" else [str(cpp), "--ort-lib", str(library), *common])
                        result, memory = run_child(runner, command, case, config)
                        if result["batch_size"] != batch or result["intra_threads"] != threads or result["concurrency"] != concurrency:
                            raise ValueError("Runner settings differ from experiment condition")
                        row = {"case": case.name, "repetition": repetition + 1, "runner_order": ">".join(order),
                               **stats(result, memory, config), "failed_requests": 0}
                        rows.append(row)
                    compare(case / "python.json", case / "cpp.json")
                    print(f"Validated {case.name} ({case_count})")
    summary = aggregate(rows)
    write_csv(run_dir / "measurements.csv", rows)
    write_csv(run_dir / "summary.csv", summary)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_report(run_dir / "report.md", summary, metadata)
    print(f"Experiment complete: {case_count} paired conditions, {len(rows)} runner runs; report: {run_dir / 'report.md'}")


if __name__ == "__main__":
    main()
