"""Make a validated dynamic-batch variant of the pinned SqueezeNet model."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "models/squeezenet1.0-12.onnx"
OUTPUT = ROOT / "models/squeezenet1.0-12-dynamic.onnx"
TENSOR = ROOT / "data/generated/input.bin"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    model = onnx.load(SOURCE)
    for tensor_info in (model.graph.input[0], model.graph.output[0]):
        dimension = tensor_info.type.tensor_type.shape.dim[0]
        if dimension.dim_value != 1:
            raise ValueError("Expected the source model to have a fixed batch of 1")
        dimension.ClearField("dim_value")
        dimension.dim_param = "batch"
    # The source export also carries fixed-batch intermediate shape hints.
    # ORT can infer these again from the symbolic input at load time.
    model.graph.ClearField("value_info")
    onnx.checker.check_model(model)
    onnx.save(model, OUTPUT)

    source_session = ort.InferenceSession(str(SOURCE), providers=["CPUExecutionProvider"])
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    dynamic_session = ort.InferenceSession(str(OUTPUT), sess_options=options, providers=["CPUExecutionProvider"])
    image = np.fromfile(TENSOR, dtype="<f4").reshape(1, 3, 224, 224)
    reference = source_session.run(None, {source_session.get_inputs()[0].name: image})[0]
    errors = {}
    for batch in (1, 2, 4):
        images = np.repeat(image, batch, axis=0)
        result = dynamic_session.run(None, {dynamic_session.get_inputs()[0].name: images})[0]
        expected = np.repeat(reference, batch, axis=0)
        if result.shape != (batch, 1000, 1, 1) or not np.allclose(result, expected, atol=1e-4, rtol=1e-4):
            raise ValueError(f"Dynamic batch {batch} failed output validation: {result.shape}")
        for _ in range(8):
            dynamic_session.run(None, {dynamic_session.get_inputs()[0].name: images})
        errors[str(batch)] = float(np.max(np.abs(result - expected)))
    metadata = {
        "source_sha256": sha256(SOURCE),
        "dynamic_sha256": sha256(OUTPUT),
        "transformation": "replace first input and output dimension 1 with symbolic batch and remove stale intermediate shape hints; weights and operators unchanged",
        "validated_batch_sizes": [1, 2, 4],
        "max_abs_errors": errors,
        "onnx_version": onnx.__version__,
        "onnxruntime_version": ort.__version__,
    }
    OUTPUT.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Validated dynamic batches 1, 2, 4: {OUTPUT}; max errors {errors}")


if __name__ == "__main__":
    main()
