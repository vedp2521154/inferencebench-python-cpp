"""Run one prepared float32 tensor through ONNX Runtime CPU."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

EXPECTED_SHAPE = (1, 3, 224, 224)


def wait_for_start(ready_file: Path | None, start_file: Path | None) -> None:
    if ready_file is None and start_file is None:
        return
    if ready_file is None or start_file is None:
        raise ValueError("--ready-file and --start-file must be provided together")
    ready_file.touch()
    deadline = time.monotonic() + 60
    while not start_file.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out waiting for benchmark start signal")
        time.sleep(0.01)


def run(
    model: Path,
    tensor_path: Path,
    warmup: int = 0,
    iterations: int = 1,
    ready_file: Path | None = None,
    start_file: Path | None = None,
    done_file: Path | None = None,
) -> dict:
    if warmup < 0 or iterations < 1:
        raise ValueError("warmup must be >= 0 and iterations must be >= 1")
    data = np.fromfile(tensor_path, dtype="<f4")
    if data.size != np.prod(EXPECTED_SHAPE):
        raise ValueError(f"Expected {np.prod(EXPECTED_SHAPE)} floats, found {data.size}")
    tensor = data.reshape(EXPECTED_SHAPE)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("This milestone expects one model input and one output")
    if inputs[0].shape != list(EXPECTED_SHAPE) or inputs[0].type != "tensor(float)":
        raise ValueError(f"Unexpected model input: {inputs[0].shape}, {inputs[0].type}")
    feed = {inputs[0].name: tensor}
    wait_for_start(ready_file, start_file)
    for _ in range(warmup):
        session.run([outputs[0].name], feed)
    latencies_ns: list[int] = []
    measured_start = time.perf_counter_ns()
    for _ in range(iterations):
        start = time.perf_counter_ns()
        scores = session.run([outputs[0].name], feed)[0]
        latencies_ns.append(time.perf_counter_ns() - start)
    measured_wall_ns = time.perf_counter_ns() - measured_start
    if done_file is not None:
        done_file.touch()
    if scores.size != 1000 or not np.isfinite(scores).all():
        raise ValueError(f"Unexpected or non-finite model output: {scores.shape}")
    return {
        "schema_version": 2,
        "runner": "python",
        "ort_version": ort.__version__,
        "input_name": inputs[0].name,
        "output_name": outputs[0].name,
        "output_shape": list(scores.shape),
        "top1_index": int(np.argmax(scores)),
        "scores": scores.reshape(-1).astype(float).tolist(),
        "warmup_runs": warmup,
        "iterations": iterations,
        "latencies_ns": latencies_ns,
        "measured_wall_ns": measured_wall_ns,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/squeezenet1.0-12.onnx"))
    parser.add_argument("--tensor", type=Path, default=Path("data/generated/input.bin"))
    parser.add_argument("--output", type=Path, default=Path("results/python.json"))
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--ready-file", type=Path)
    parser.add_argument("--start-file", type=Path)
    parser.add_argument("--done-file", type=Path)
    args = parser.parse_args()
    result = run(args.model, args.tensor, args.warmup, args.iterations, args.ready_file, args.start_file, args.done_file)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Python top-1 class index: {result['top1_index']} -> {args.output}")


if __name__ == "__main__":
    main()
