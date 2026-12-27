# InferenceBench

InferenceBench is a Python and C++ ONNX inference benchmarking project. **Milestone 1 is verified:** both language runners run the same pretrained SqueezeNet model and prepared input tensor, then compare all 1,000 output scores and the top-1 prediction.

## Milestone 1 quick start

Requirements: Python 3.11+ (64-bit), a C++17 compiler (Visual Studio Build Tools with the C++ workload on Windows), and internet access for the pinned model and C API header. On Linux, `g++` or another C++17 compiler is sufficient.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe scripts\run_milestone1.py
```

The C++ runner dynamically loads ONNX Runtime's DLL from the Python package on Windows, so a separate C++ runtime installation is unnecessary. Linux builds are supported with a C++17 compiler and a matching ONNX Runtime shared library; pass its path with `--ort-lib`. macOS setup is not implemented yet.

For your own image, use `python scripts/run_milestone1.py --image path/to/image.jpg`. With no image, the command creates a deterministic colored-shape smoke-test image. Its predicted class is **not** an accuracy claim. The shared tensor and preprocessing manifest go to `data/generated/`; raw outputs go to `results/`. Both are ignored by Git.

The command succeeds only if the model and header hashes match, both runners complete, output names and shapes match, all scores are finite and close within `atol=rtol=1e-4`, and the top-1 indices match. If any check fails, it exits nonzero.

**Verification:** the [Windows CI run](https://github.com/vedp2521154/inferencebench-python-cpp/actions/runs/52141106508) built and ran both implementations successfully. Both returned top-1 index `111` for the generated smoke-test input; the maximum absolute difference across 1,000 scores was `2.7671052e-10`. On this development machine Windows Application Control blocks the freshly built `.exe` (`WinError 4551`), so local end-to-end execution remains unavailable here.

## Model and input

- Pretrained [ONNX Model Zoo SqueezeNet 1.0, opset 12](https://huggingface.co/onnxmodelzoo/squeezenet1.0-12), listed with an Apache-2.0 license. The downloader verifies SHA-256 `dec81a8684617770b3cf13fadc1d92565d1d453d23935fc6388b792d99c992bd`.
- Input: one RGB image, resized so the shorter edge is 256 pixels, center cropped to 224 × 224, scaled to `[0,1]`, normalized with the model card's ImageNet mean and standard deviation, and serialized as little-endian NCHW float32. Python and C++ consume **the same tensor bytes**.
- Runtime: ONNX Runtime `1.31.0` CPU execution in both processes. The C++ runner uses its C ABI from C++ to load the same runtime library that the Python wheel provides.
- This ONNX model has a fixed batch dimension of 1. Milestone 3 will need a separately validated dynamic-batch model or an explicit fixed-batch experiment design before batch-size sweeps can be claimed.

## Project plan

See [ARCHITECTURE.md](ARCHITECTURE.md) for the target design and all five milestones. Performance numbers are deliberately absent from Milestone 1; fair timing, memory measurement, and repeatable reports belong to later milestones.

