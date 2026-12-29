"""Calibrate an INT8 model and compare it with FP32 on the same CPU workload."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil
from PIL import Image, ImageDraw

from inferencebench.benchmark import ROOT, file_hash, run_child, stats
from inferencebench.compare import compare
from inferencebench.experiment import write_csv
from inferencebench.prepare import prepare


def read_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {"schema_version", "calibration_samples", "evaluation_samples", "intra_threads",
                "repetitions", "warmup_runs", "iterations", "sample_interval_ms"}
    if set(config) != required or config["schema_version"] != 1:
        raise ValueError("Invalid optimization config schema")
    for key, low, high in (("calibration_samples", 2, 10000), ("evaluation_samples", 2, 10000),
                           ("repetitions", 2, 100), ("warmup_runs", 0, 100000),
                           ("iterations", 1, 100000), ("sample_interval_ms", 1, 1000)):
        value = config[key]
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"Invalid {key}")
    threads = config["intra_threads"]
    if (not isinstance(threads, list) or not threads or len(threads) != len(set(threads))
            or any(type(value) is not int or not 1 <= value <= 64 for value in threads)):
        raise ValueError("Invalid intra_threads")
    return config


def sample_tensor(index: int, split: str) -> np.ndarray:
    """Create distinct, reproducible synthetic images for calibration/evaluation."""
    if split not in ("calibration", "evaluation") or index < 0:
        raise ValueError("Invalid sample ID")
    seed = 10000 + index if split == "calibration" else 20000 + index
    rng = np.random.default_rng(seed)
    background = tuple(int(x) for x in rng.integers(20, 235, size=3))
    image = Image.new("RGB", (256, 256), background)
    draw = ImageDraw.Draw(image)
    for _ in range(7):
        x, y = (int(v) for v in rng.integers(0, 192, size=2))
        w, h = (int(v) for v in rng.integers(20, 85, size=2))
        color = tuple(int(v) for v in rng.integers(0, 256, size=3))
        box = (x, y, min(255, x + w), min(255, y + h))
        if int(rng.integers(0, 2)):
            draw.ellipse(box, fill=color)
        else:
            draw.rectangle(box, fill=color)
    return prepare(image)


class TensorReader:
    def __init__(self, input_name: str, tensors: list[np.ndarray]) -> None:
        self.input_name = input_name
        self.tensors = tensors
        self.position = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self.position == len(self.tensors):
            return None
        tensor = self.tensors[self.position]
        self.position += 1
        return {self.input_name: tensor}

    def rewind(self) -> None:
        self.position = 0


def session(model: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    return ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])


def evaluate(fp32: Path, int8: Path, tensors: list[np.ndarray]) -> tuple[dict, list[dict]]:
    baseline, optimized = session(fp32), session(int8)
    if len(baseline.get_inputs()) != 1 or len(optimized.get_inputs()) != 1:
        raise ValueError("Expected one input per model")
    if len(baseline.get_outputs()) != 1 or len(optimized.get_outputs()) != 1:
        raise ValueError("Expected one output per model")
    rows = []
    for index, tensor in enumerate(tensors):
        a = baseline.run(None, {baseline.get_inputs()[0].name: tensor})[0]
        b = optimized.run(None, {optimized.get_inputs()[0].name: tensor})[0]
        if a.shape != b.shape or a.size != 1000 or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Unexpected or non-finite evaluation output")
        difference = np.abs(a.astype(np.float64) - b.astype(np.float64))
        rows.append({"sample_id": f"evaluation-{index:03d}", "tensor_sha256": hashlib.sha256(tensor.tobytes()).hexdigest(),
                     "fp32_top1": int(np.argmax(a)), "int8_top1": int(np.argmax(b)),
                     "top1_agrees": int(np.argmax(a) == np.argmax(b)),
                     "mean_absolute_score_error": float(np.mean(difference)),
                     "max_absolute_score_error": float(np.max(difference))})
    return {
        "sample_count": len(rows),
        "top1_agreement_count": sum(row["top1_agrees"] for row in rows),
        "top1_agreement_rate": float(np.mean([row["top1_agrees"] for row in rows])),
        "mean_absolute_score_error": float(np.mean([row["mean_absolute_score_error"] for row in rows])),
        "max_absolute_score_error": max(row["max_absolute_score_error"] for row in rows),
        "meaning": "agreement with FP32 on distinct synthetic inputs; no ground-truth labels or accuracy estimate",
    }, rows


def aggregate(rows: list[dict]) -> list[dict]:
    result = []
    for threads in sorted({row["intra_threads"] for row in rows}):
        for runner in ("python", "cpp"):
            for variant in ("fp32", "int8"):
                group = [row for row in rows if row["intra_threads"] == threads and row["runner"] == runner and row["variant"] == variant]
                result.append({
                    "intra_threads": threads, "runner": runner, "variant": variant, "repetitions": len(group),
                    "median_p50_ms": float(np.median([row["p50_ms"] for row in group])),
                    "median_p95_ms": float(np.median([row["p95_ms"] for row in group])),
                    "median_p99_ms": float(np.median([row["p99_ms"] for row in group])),
                    "median_images_per_second": float(np.median([row["images_per_second"] for row in group])),
                    "min_images_per_second": float(min(row["images_per_second"] for row in group)),
                    "max_images_per_second": float(max(row["images_per_second"] for row in group)),
                    "median_peak_process_mib": float(np.median([row["peak_observed_bytes"] for row in group]) / 1048576),
                })
    return result


def write_report(path: Path, summary: list[dict], quality: dict, metadata: dict) -> None:
    lines = ["# InferenceBench: FP32 versus calibrated INT8", "",
             f"Run ID: `{metadata['run_id']}`. ONNX Runtime {metadata['environment']['onnxruntime_version']} on "
             f"{metadata['environment']['platform']}; {metadata['environment']['logical_cpu_count']} logical CPUs; "
             f"{metadata['environment']['ram_bytes'] / 1073741824:.1f} GiB RAM.", "",
             f"FP32 SHA-256: `{metadata['models']['fp32']['sha256']}`; "
             f"INT8 SHA-256: `{metadata['models']['int8']['sha256']}`.", "",
             f"Model file size: FP32 {metadata['models']['fp32']['size_bytes'] / 1048576:.2f} MiB; "
             f"INT8 {metadata['models']['int8']['size_bytes'] / 1048576:.2f} MiB.", "",
             f"INT8 uses static QDQ quantization of Conv operators, MinMax calibration on "
             f"{metadata['config']['calibration_samples']} synthetic images, unsigned 8-bit activations, "
             f"signed 8-bit per-tensor weights. Calibration and evaluation seeds are disjoint.", "",
             f"Evaluation top-1 agreement with FP32: {quality['top1_agreement_count']}/{quality['sample_count']} "
             f"({quality['top1_agreement_rate']:.1%}); mean absolute score difference "
             f"{quality['mean_absolute_score_error']:.6g}; largest absolute score difference "
             f"{quality['max_absolute_score_error']:.6g}.", "",
             "| ORT intra threads | Runner | Model | Median p50 ms | Median p95 ms | Median p99 ms | Median images/s | Images/s range | Median peak process MiB |",
             "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in summary:
        lines.append(f"| {row['intra_threads']} | {row['runner']} | {row['variant']} | "
                     f"{row['median_p50_ms']:.3f} | {row['median_p95_ms']:.3f} | {row['median_p99_ms']:.3f} | "
                     f"{row['median_images_per_second']:.1f} | {row['min_images_per_second']:.1f}–{row['max_images_per_second']:.1f} | "
                     f"{row['median_peak_process_mib']:.1f} |")
    lines += ["", "## Interpretation and limits", "",
              "- Every benchmark request is the same prepared synthetic tensor, batch size 1, concurrency 1. Each condition is repeated; model order alternates. Both runners use the same CPU execution provider and ONNX Runtime version. Python/C++ scores are checked for each model and repetition.",
              "- Each latency measures one blocking inference call after model load and warm-up. Throughput is measured calls divided by measured wall time. Percentiles use linear interpolation; raw latencies are in case JSON files.",
              "- Peak process memory is sampled after model load through warm-up and measurement. It is not model-only memory, can miss brief peaks, and does not measure model-loading peak.",
              "- Synthetic evaluation images have no labels and may not resemble real photos. Top-1 agreement and score drift measure changes from FP32, not classification accuracy. A labeled real-image dataset is needed for an accuracy claim.",
              "- Speed and memory results depend on CPU, ONNX Runtime kernels, thread count, cache state, and CI noise. INT8 is an experiment, not a guaranteed speedup.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/milestone4.json"))
    parser.add_argument("--model", type=Path, default=Path("models/squeezenet1.0-12.onnx"))
    parser.add_argument("--tensor", type=Path, default=Path("data/generated/input.bin"))
    parser.add_argument("--cpp", type=Path, default=Path("build/inferencebench_cpp.exe" if sys.platform == "win32" else "build/inferencebench_cpp"))
    parser.add_argument("--ort-lib", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    config = read_config(args.config)
    fp32, tensor, cpp = (p.resolve() for p in (args.model, args.tensor, args.cpp))
    library = args.ort_lib.resolve() if args.ort_lib else Path(ort.__file__).parent / "capi" / ("onnxruntime.dll" if sys.platform == "win32" else "libonnxruntime.so")
    for path in (fp32, tensor, cpp, library):
        if not path.is_file():
            raise FileNotFoundError(path)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = args.output_dir.resolve() if args.output_dir else ROOT / "results" / f"optimization-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)
    int8 = run_dir / "squeezenet1.0-12-int8.onnx"
    input_name = session(fp32).get_inputs()[0].name
    calibration = [sample_tensor(i, "calibration") for i in range(config["calibration_samples"])]
    quantize_static(fp32, int8, TensorReader(input_name, calibration), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax, per_channel=False,
                    op_types_to_quantize=["Conv"])
    evaluation = [sample_tensor(i, "evaluation") for i in range(config["evaluation_samples"])]
    quality, quality_rows = evaluate(fp32, int8, evaluation)
    write_csv(run_dir / "evaluation.csv", quality_rows)
    (run_dir / "evaluation.json").write_text(json.dumps(quality, indent=2) + "\n", encoding="utf-8")
    copied_tensor = run_dir / "benchmark_input.bin"
    shutil.copyfile(tensor, copied_tensor)
    manifest = tensor.with_suffix(".json")
    if manifest.exists():
        shutil.copyfile(manifest, run_dir / "benchmark_input_manifest.json")
    metadata = {
        "schema_version": 1, "run_id": run_id, "config": config,
        "models": {variant: {"path": str(model), "sha256": file_hash(model), "size_bytes": model.stat().st_size}
                   for variant, model in (("fp32", fp32), ("int8", int8))},
        "benchmark_tensor_sha256": file_hash(copied_tensor),
        "data": {"source": "deterministic generated 256x256 RGB shapes; same preprocessing as Milestone 1",
                 "calibration_seeds": [10000, 10000 + len(calibration) - 1],
                 "evaluation_seeds": [20000, 20000 + len(evaluation) - 1],
                 "calibration_tensor_sha256": [hashlib.sha256(t.tobytes()).hexdigest() for t in calibration]},
        "quantization": {"format": "QDQ", "operators": ["Conv"], "calibration": "MinMax",
                         "activations": "QUInt8", "weights": "QInt8", "per_channel": False},
        "environment": {"platform": platform.platform(), "processor": platform.processor(),
                        "logical_cpu_count": os.cpu_count(), "ram_bytes": psutil.virtual_memory().total,
                        "python_version": platform.python_version(), "onnxruntime_version": ort.__version__,
                        "provider": "CPUExecutionProvider"},
    }
    (run_dir / "run_config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    bench_config = {"warmup_runs": config["warmup_runs"], "iterations": config["iterations"],
                    "sample_interval_ms": config["sample_interval_ms"]}
    rows = []
    for threads in config["intra_threads"]:
        for repetition in range(config["repetitions"]):
            variants = ("fp32", "int8") if repetition % 2 == 0 else ("int8", "fp32")
            for variant in variants:
                model = fp32 if variant == "fp32" else int8
                case = run_dir / "cases" / f"t{threads}-r{repetition + 1}-{variant}"
                case.mkdir(parents=True)
                common = ["--model", str(model), "--tensor", str(copied_tensor),
                          "--batch-size", "1", "--intra-threads", str(threads), "--concurrency", "1"]
                runners = ("python", "cpp") if repetition % 2 == 0 else ("cpp", "python")
                for runner in runners:
                    command = ([sys.executable, "-m", "inferencebench.python_runner", *common] if runner == "python"
                               else [str(cpp), "--ort-lib", str(library), *common])
                    output, memory = run_child(runner, command, case, bench_config)
                    if output["batch_size"] != 1 or output["concurrency"] != 1 or output["intra_threads"] != threads:
                        raise ValueError("Runner settings differ from experiment condition")
                    rows.append({"case": case.name, "variant": variant, "repetition": repetition + 1,
                                 "model_order": ">".join(variants), "runner_order": ">".join(runners),
                                 **stats(output, memory, bench_config)})
                compare(case / "python.json", case / "cpp.json")
                print(f"Validated {case.name}")
    summary = aggregate(rows)
    write_csv(run_dir / "measurements.csv", rows)
    write_csv(run_dir / "summary.csv", summary)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_report(run_dir / "report.md", summary, quality, metadata)
    print(f"Optimization experiment complete: {len(rows)} runner runs; report: {run_dir / 'report.md'}")


if __name__ == "__main__":
    main()
