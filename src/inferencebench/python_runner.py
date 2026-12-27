"""Run one prepared float32 tensor through ONNX Runtime CPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

EXPECTED_SHAPE = (1, 3, 224, 224)


def run(model: Path, tensor_path: Path) -> dict:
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
    scores = session.run([outputs[0].name], {inputs[0].name: tensor})[0]
    if scores.size != 1000 or not np.isfinite(scores).all():
        raise ValueError(f"Unexpected or non-finite model output: {scores.shape}")
    return {
        "schema_version": 1,
        "runner": "python",
        "ort_version": ort.__version__,
        "input_name": inputs[0].name,
        "output_name": outputs[0].name,
        "output_shape": list(scores.shape),
        "top1_index": int(np.argmax(scores)),
        "scores": scores.reshape(-1).astype(float).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/squeezenet1.0-12.onnx"))
    parser.add_argument("--tensor", type=Path, default=Path("data/generated/input.bin"))
    parser.add_argument("--output", type=Path, default=Path("results/python.json"))
    args = parser.parse_args()
    result = run(args.model, args.tensor)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Python top-1 class index: {result['top1_index']} -> {args.output}")


if __name__ == "__main__":
    main()
