# InferenceBench

InferenceBench is a reproducible CPU inference benchmark using **Python and C++ with the same ONNX Runtime engine**. It checks output agreement, measures latency, throughput and process memory, sweeps batch/thread/concurrency settings, and compares FP32 with a calibrated INT8 model. All five milestones are implemented.

## Run the complete demo

Requirements: 64-bit Python 3.11+, a C++17 compiler (Visual Studio Build Tools C++ workload on Windows), and internet access for the hash-pinned model and C API headers.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[model]"
.\.venv\Scripts\python.exe scripts\run_demo.py
```

The demo runs four smoke checks in order: Python/C++ output agreement, a short benchmark, a dynamic-batch/thread/concurrency experiment, and an FP32-versus-INT8 experiment. It stops on a failed check. Results go to timestamped directories under `results/`; SVG charts go to `results/demo-charts/`. Run the [full Milestone 3](#milestone-3-fair-comparison) and [full Milestone 4](#milestone-4-int8-optimization) commands for the reported repetitions and sample counts. The [Windows CI release-demo run](https://github.com/vedp2521154/inferencebench-python-cpp/actions/runs/52444128185) passed on a fresh checkout and saved its raw results and charts as an artifact.

If Windows Application Control blocks the C++ executable or ONNX native module, run `python scripts/run_demo.py --python-only`. This verifies the pinned model, preprocessing, Python FP32 inference, and 20 timed requests locally. It writes your measurements to `results/local-python-demo/summary.json` and renders **published CI example charts** separately under `results/local-python-demo/example-charts/`. It does not claim a local Python/C++ or INT8 comparison; use the linked CI run for those checks.

### Example findings

These charts come from the full Windows CI experiments, not the shorter demo. Regenerate them from the checked-in CSV snapshots with:

```powershell
.\.venv\Scripts\python.exe -m inferencebench.charts --milestone3-summary docs\data\milestone3-summary.csv --milestone4-summary docs\data\milestone4-summary.csv --output-dir docs\charts
```

![Milestone 3 throughput](docs/charts/milestone3-throughput.svg)

![Milestone 4 FP32 versus INT8 latency](docs/charts/milestone4-latency.svg)

The FP32 model was 4.72 MiB; calibrated INT8 was 1.23 MiB. On the recorded CI CPU, one-thread median p50 latency improved from 2.864 to 2.098 ms in Python and 2.780 to 2.176 ms in C++. Top-1 agreement was 13/16 **unlabeled synthetic** evaluation images. This is prediction agreement, not classification accuracy. See the [Milestone 3 report](docs/milestone3-example.md) and [Milestone 4 report](docs/milestone4-example.md) for the full settings, variation, and limits.

For a concise architecture explanation and evidence-based resume bullets, see the [interview guide](docs/INTERVIEW.md).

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
- The original ONNX model has a fixed batch dimension of 1. Milestone 3 generates and validates a separate dynamic-batch variant before sweeping batch sizes.

## Project plan

See [ARCHITECTURE.md](ARCHITECTURE.md) for the design and milestone boundaries. Milestone 1 verifies inference correctness; performance measurements and their limits appear in later reports.

## Milestone 2 benchmark

After installing the package as above, run a short check with:

```powershell
.\.venv\Scripts\python.exe scripts\run_milestone2.py --config configs\smoke.json
```

For a longer run, omit `--config` to use `configs/default.json` (10 warm-up calls and 100 measured calls per runner). Pass `--image path/to/image.jpg` for another input. The command downloads and verifies assets, prepares one shared tensor, builds the C++ runner, then benchmarks Python and C++ sequentially. On this development PC, Windows Application Control still blocks the locally built C++ executable; the GitHub Actions workflow runs the complete check on a Windows runner.

Each run creates a new `results/benchmark-<UTC timestamp>/` directory with:

| File | Meaning |
| --- | --- |
| `run_config.json` | Exact run settings, model/input hashes, machine details, and timing definition |
| `input.bin`, `input_manifest.json` | Exact prepared tensor used by both runners and its preprocessing record |
| `python.json`, `cpp.json` | Raw per-call nanosecond latencies and the final prediction scores |
| `summary.json`, `summary.csv` | p50/p95/p99, mean latency, throughput, and sampled memory for both runners |
| `python.log`, `cpp.log` | Runner console output |

**Measurement rules:** the model and tensor are loaded before timing. Warm-up calls are excluded. Each latency sample surrounds one blocking ONNX Runtime inference call on an already prepared tensor. Throughput is `measured requests / measured wall time`, with one image per request in this model. p50/p95/p99 use NumPy's linear percentile interpolation. The orchestrator samples each process's RSS/working set every 5 ms by default, from after model load through warm-up and measurement; this is an observed process-memory peak, not exact model memory or a guaranteed instantaneous peak.

The generated input is useful for reproducible smoke checks, not model accuracy measurement. The original model used here has fixed batch size 1. One benchmark run is not enough to claim a language is universally faster; Milestone 3 provides repeated experiments with a separately validated dynamic-batch model.

## Milestone 3 fair comparison

Install the model-export extra and run the experiment:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[model]"
.\.venv\Scripts\python.exe scripts\run_milestone3.py
```

This generates and validates a dynamic-batch variant of the pinned SqueezeNet model, then tests batch sizes 1/2/4, ONNX Runtime intra-op thread counts 1/2, and request concurrency 1/2, with three complete repetitions per condition. Use `--config configs/milestone3-smoke.json` for a shorter CI-style check. The generated model changes the symbolic input/output batch dimension and removes stale intermediate shape hints; its weights and operators are unchanged. The build script verifies that batches 1/2/4 match repeated original-model outputs within the stated numerical tolerance. The original model and Milestones 1–2 remain available.

Each run creates `results/experiment-<UTC timestamp>/` with the exact batch input tensors, model transformation metadata, `run_config.json`, raw per-request JSON files, `measurements.csv` for every repetition, `summary.csv`/`summary.json` with medians and throughput ranges, and a readable `report.md`. Python and C++ run on the same machine with the same model, tensors, settings, and ONNX Runtime CPU provider. Runner order alternates across repetitions. Concurrent requests use worker threads sharing one session per process. Throughput is computed from the complete measured interval; batch latency and images/second are reported separately.

The smoke experiment is a validation workload, not a published hardware ranking. CI machines vary; generated inputs repeat one image; process memory is sampled and can miss short peaks. The report lists these limits beside the measured values. This machine's Windows Application Control may block local C++ execution, so the GitHub Actions result is the end-to-end verification here.

**Milestone 3 verification:** the [full Windows CI matrix](https://github.com/vedp2521154/inferencebench-python-cpp/actions/runs/52435787782) passed 36 paired conditions (72 runner runs), including batch 4 and three repetitions per setting. See the checked-in [example report](docs/milestone3-example.md) for measured values, variation, and limitations. The CI run also provides all raw results as a downloadable artifact.

## Milestone 4 INT8 optimization

Install the model tools and run the FP32 versus INT8 experiment:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[model]"
.\.venv\Scripts\python.exe scripts\run_milestone4.py
```

For a shorter validation run, pass `--config configs/milestone4-smoke.json`. The command fetches the pinned original SqueezeNet model, prepares the shared benchmark tensor, builds the C++ runner, and produces a calibrated INT8 QDQ model. Calibration uses 16 deterministic generated images in the full experiment. The quantizer targets Conv operators with MinMax calibration, unsigned 8-bit activations, and signed 8-bit per-tensor weights. A separate set of 16 generated images is used for evaluation; calibration and evaluation seeds never overlap. Per-tensor weights preserve compatibility with this opset-12 model.

Each `results/optimization-<UTC timestamp>/` directory contains the generated INT8 model, `run_config.json` with model/input hashes and calibration settings, `evaluation.csv`/`evaluation.json` with per-image and overall FP32-to-INT8 top-1 agreement and score drift, all raw Python/C++ benchmark JSON files, `measurements.csv`, `summary.csv`/`summary.json`, and `report.md`. The full experiment compares both models on both runners with ORT intra-op threads 1 and 2, three repetitions, five warm-ups, and 100 measured inferences per run. Model order and language order alternate by repetition. Each model's Python/C++ outputs are checked before the benchmark row is accepted.

The report includes model file size, p50/p95/p99 inference latency, images/second, and sampled peak process memory. The evaluation images have **no labels**. Top-1 agreement with FP32 is a measure of prediction stability, **not classification accuracy**. Synthetic shapes also do not establish real-image quality; labeled real images would be required for that claim. As in earlier milestones, Windows Application Control may block local C++ execution on this machine; GitHub Actions runs the complete experiment.

**Milestone 4 verification:** the [full Windows CI experiment](https://github.com/vedp2521154/inferencebench-python-cpp/actions/runs/52439876116) passed all 24 runner runs and produced a downloadable raw-results artifact. The [checked-in example report](docs/milestone4-example.md) records the measured trade-off: model size fell from 4.72 MiB to 1.23 MiB; FP32-to-INT8 top-1 agreement was 13/16 synthetic evaluation images. On this CI machine, at one ORT thread, Python median p50 fell from 2.864 ms to 2.098 ms, and C++ from 2.780 ms to 2.176 ms. Two-thread gains were smaller and more variable. These are machine-specific measurements, not a general speed or accuracy claim.

