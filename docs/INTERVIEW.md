# InferenceBench: interview guide

## 60-second explanation

I built a reproducible CPU inference benchmark around a pinned SqueezeNet ONNX model. Python and C++ consume identical prepared tensor bytes and call the same ONNX Runtime version, so the comparison isolates runner and orchestration overhead rather than comparing different ML engines. The harness checks every output score and top-1 prediction before reporting latency percentiles, wall-time throughput, and sampled process memory. I added controlled batch, thread, and concurrency sweeps, then generated an INT8 model with a separate calibration set and measured its speed and prediction agreement against FP32. GitHub Actions builds and runs the complete demo on a clean Windows machine and saves raw artifacts.

## Architecture at a glance

`scripts/fetch_assets.py` verifies the source model and C API header hashes. `inferencebench.prepare` converts an image to one canonical NCHW float32 tensor. `python_runner.py` and `cpp/runner.cpp` run it through the same ONNX Runtime CPU provider. `benchmark.py` starts each process, coordinates warm-up and timing, and samples process memory. `experiment.py` runs the repeated batch/thread/concurrency grid; `optimization.py` calibrates INT8 and compares it with FP32. `charts.py` renders report summaries as SVG.

## Key design decisions

- **Same inference engine:** The project measures Python/C++ runner behavior with ONNX Runtime held constant. It does not compare independent inference engines.
- **Correctness before performance:** Each paired case checks output names, shapes, all scores within `atol=rtol=1e-4`, and top-1 agreement.
- **Timing boundary:** A latency sample surrounds one blocking inference call on an already prepared tensor. Model load, image processing, warm-up, and JSON output are excluded.
- **Throughput:** Total completed images divided by measured wall time. It is not computed from a latency percentile.
- **Memory:** Sampled process RSS/working set after model load. It includes runtime and language allocations and may miss brief peaks.
- **Dynamic batch:** The source model has fixed batch 1. A validated derivative exposes batches 1/2/4 for the Milestone 3 sweep without changing weights or operators.
- **Quantization:** Static QDQ quantization targets Conv operators. Calibration and evaluation images use disjoint deterministic seeds. The source model uses opset 12, so per-tensor weights avoid the incompatible per-channel QDQ `axis` attribute encountered in CI.

## Measured example and honest limits

On the recorded four-logical-core Windows CI host, INT8 reduced the model file from 4.72 to 1.23 MiB. With one ORT intra-op thread, Python median p50 fell from 2.864 to 2.098 ms and C++ from 2.780 to 2.176 ms. FP32/INT8 top-1 agreement was 13/16 distinct synthetic evaluation images. These images have no labels, so this is **not** an accuracy estimate. Two-thread gains were smaller and more variable. Use the checked-in [Milestone 3](milestone3-example.md) and [Milestone 4](milestone4-example.md) reports for complete tables and raw-artifact links.

## Resume bullet examples

- Built a reproducible Python/C++ ONNX Runtime benchmark with output validation, repeated latency/throughput measurements, process-memory sampling, and a Windows CI demo.
- Evaluated static INT8 quantization on a pinned SqueezeNet model; measured a 4.72-to-1.23 MiB file-size reduction and one-thread latency gains on CI, while reporting 13/16 FP32 prediction agreement on unlabeled synthetic inputs.

## Reproduce and inspect

Run `python scripts/run_demo.py` after the README setup. Open `results/experiment-*/report.md` and `results/optimization-*/report.md`; their adjacent JSON and CSV files hold configuration, hashes, raw timings, and per-image agreement. The one-command smoke demo is a functionality check. For the measured example's repetitions, run the full Milestone 3 and 4 commands in the README.
