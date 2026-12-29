"""Run one prepared float32 tensor through ONNX Runtime CPU."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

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
    batch_size: int = 1,
    intra_threads: int = 1,
    concurrency: int = 1,
) -> dict:
    if warmup < 0 or iterations < 1 or batch_size < 1 or intra_threads < 1 or not 1 <= concurrency <= iterations:
        raise ValueError("Invalid warm-up, iteration, batch, thread, or concurrency setting")
    shape = (batch_size, 3, 224, 224)
    data = np.fromfile(tensor_path, dtype="<f4")
    if data.size != np.prod(shape):
        raise ValueError(f"Expected {np.prod(shape)} floats, found {data.size}")
    tensor = data.reshape(shape)
    options = ort.SessionOptions()
    options.intra_op_num_threads = intra_threads
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("This milestone expects one model input and one output")
    model_shape = inputs[0].shape
    if model_shape[1:] != list(EXPECTED_SHAPE[1:]) or model_shape[0] not in (batch_size, "batch") or inputs[0].type != "tensor(float)":
        raise ValueError(f"Unexpected model input: {inputs[0].shape}, {inputs[0].type}")
    feed = {inputs[0].name: tensor}
    wait_for_start(ready_file, start_file)
    for _ in range(warmup):
        session.run([outputs[0].name], feed)
    if warmup:
        print(f"Python warm-up complete: batch={batch_size}, threads={intra_threads}, concurrency={concurrency}", flush=True)
    latencies_ns = [0] * iterations
    if concurrency == 1:
        measured_start = time.perf_counter_ns()
        for index in range(iterations):
            start = time.perf_counter_ns()
            scores = session.run([outputs[0].name], feed)[0]
            latencies_ns[index] = time.perf_counter_ns() - start
        measured_wall_ns = time.perf_counter_ns() - measured_start
    else:
        barrier = Barrier(concurrency + 1, timeout=60)

        def worker(worker_index: int) -> np.ndarray:
            barrier.wait()
            final_scores = None
            for index in range(worker_index, iterations, concurrency):
                start = time.perf_counter_ns()
                final_scores = session.run([outputs[0].name], feed)[0]
                latencies_ns[index] = time.perf_counter_ns() - start
            assert final_scores is not None
            return final_scores

        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [executor.submit(worker, index) for index in range(concurrency)]
            measured_start = time.perf_counter_ns()
            barrier.wait()
            scores = futures[0].result()
            for future in futures[1:]:
                future.result()
            measured_wall_ns = time.perf_counter_ns() - measured_start
    if done_file is not None:
        done_file.touch()
    if scores.size != batch_size * 1000 or not np.isfinite(scores).all():
        raise ValueError(f"Unexpected or non-finite model output: {scores.shape}")
    top1_indices = np.argmax(scores.reshape(batch_size, 1000), axis=1).astype(int).tolist()
    return {
        "schema_version": 2,
        "runner": "python",
        "ort_version": ort.__version__,
        "input_name": inputs[0].name,
        "output_name": outputs[0].name,
        "output_shape": list(scores.shape),
        "top1_index": top1_indices[0],
        "top1_indices": top1_indices,
        "scores": scores.reshape(-1).astype(float).tolist(),
        "batch_size": batch_size,
        "concurrency": concurrency,
        "intra_threads": intra_threads,
        "inter_threads": 1,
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
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--intra-threads", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=1)
    args = parser.parse_args()
    result = run(args.model, args.tensor, args.warmup, args.iterations, args.ready_file, args.start_file, args.done_file,
                 args.batch_size, args.intra_threads, args.concurrency)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Python top-1 class index: {result['top1_index']} -> {args.output}")


if __name__ == "__main__":
    main()
