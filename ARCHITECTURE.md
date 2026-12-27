# InferenceBench: target architecture

## Final goal

Build a reproducible, CPU-first benchmarking project that runs the **same image-classification ONNX model and input tensors** through Python and C++ using ONNX Runtime. It checks that outputs agree, measures inference performance under controlled settings, evaluates one optimization, and publishes evidence-backed results. The project must be runnable by someone who did not build it.

The benchmark compares two **language-level runners using the same inference engine**. It does not claim to compare two different ML engines or prove that one language is universally faster.

## System flow

```mermaid
flowchart LR
    A[Model acquisition and checksum] --> M[Versioned ONNX model]
    B[Images and optional labels] --> P[Python input preparation]
    P --> T[Canonical float32 tensors + manifest]
    M --> PY[Python ONNX Runtime runner]
    M --> CPP[C++ ONNX Runtime runner]
    T --> PY
    T --> CPP
    C[Experiment configuration] --> O[Python orchestrator]
    O --> PY
    O --> CPP
    PY --> R[Raw results and predictions]
    CPP --> R
    R --> V[Correctness and statistics]
    V --> D[CSV, JSON, charts, report]
    M --> Q[INT8 quantization experiment]
    Q --> PY
    Q --> CPP
```

## Components and responsibilities

| Component | Responsibility |
| --- | --- |
| Model setup | Record the model source, license, version, SHA-256, input/output names, tensor shapes, and preprocessing specification. Do not commit large model binaries unless the license and repository size make that reasonable. |
| Input preparation (Python) | Convert images to deterministic input tensors once. Save a manifest with sample IDs, shapes, dtype, labels when available, and file hashes. Both runners read identical tensor bytes. |
| Python runner | Load tensors and model, configure ONNX Runtime CPU execution, warm up, perform timed inference, and write raw timings and output summaries. |
| C++ runner | Implement the same runner contract in C++ through ONNX Runtime's C ABI. It loads the same runtime version as Python, reads the same tensors, and follows the same timing boundaries. |
| Orchestrator (Python) | Validate configuration, invoke each runner as a separate process, capture environment and process memory, and keep raw results. |
| Analysis (Python) | Check numerical output agreement, compute latency percentiles and throughput, compare experiments, and generate charts and a report. |
| Optimization experiment | Produce a pinned INT8 model, run the same workload on baseline and optimized models, and report performance plus output agreement or labeled-set accuracy. |

## Benchmark contract

1. **Shared workload:** model file, tensor files, sample order, batch size, thread settings, warm-up count, measured iterations, and concurrency are explicit in each run configuration. Fixed random seeds are used where applicable.
2. **Timing boundary:** load the model and input tensors before measurement. Warm up first. Each latency sample measures the call that submits an already prepared tensor to ONNX Runtime and waits for its output. Model loading, image decoding, tensor preparation, disk I/O, report writing, and process startup are outside that sample. Use a monotonic high-resolution clock in each runner.
3. **Workload modes:** start with single-request latency at batch size 1; add batch-size and CPU-thread sweeps; then add a fixed-concurrency throughput test. Report batch latency and per-image throughput separately. For concurrent tests, state the worker/session arrangement and measure the whole interval as well as individual request latency.
4. **Statistics:** retain all raw latency samples. Report p50, p95, p99, mean, sample count, total measured time, images per second, and failed request count. State the percentile calculation method. Never infer throughput from a latency percentile.
5. **Memory:** the orchestrator samples each runner process's resident memory (RSS or the documented Windows equivalent). Report baseline after loading and observed peak during the measured workload, with sampling interval and limitations. Label this as process memory, not model-only memory.
6. **Correctness:** compare output tensor names, shapes, and values using documented absolute/relative tolerances. Also report top-1 agreement. For INT8, report labeled-set accuracy only when labels exist; otherwise report agreement with the baseline and avoid calling it accuracy.
7. **Fair comparison:** use the same machine, CPU execution provider, ONNX Runtime version, model, tensors, batch settings, and run protocol. Record OS, CPU, RAM, runtime/build versions, and configuration. Repeat complete runs and show variation. Do not assume C++ will be faster.

## Files and interfaces

Proposed layout; create files as each milestone needs them:

```text
inferencebench-python-cpp/
├── README.md                    # setup, demo, findings, limitations
├── ARCHITECTURE.md              # this target design
├── pyproject.toml               # Python dependencies and commands
├── CMakeLists.txt               # C++ build and ONNX Runtime linkage
├── configs/                     # example experiment configurations
├── models/                      # model metadata; binaries ignored by default
├── data/                        # preparation instructions and small test fixtures
├── src/inferencebench/          # Python preparation, runner, orchestration, analysis
├── cpp/                         # C++ runner
├── schemas/                     # config and result schema definitions
├── tests/                       # correctness and contract checks
├── scripts/                     # model setup and reproducible demo commands
└── results/                     # example reports; large raw runs ignored
```

A config records model and tensor-manifest paths, run ID, batch size, ORT thread counts, concurrency, warm-up count, and measured iteration count. Each runner emits a machine-readable result with the config and environment identifiers, per-request latencies, total measured interval, request/image counts, errors, output summaries, and status. The orchestrator stores those raw files before generating derived CSV/JSON and charts. Schemas should be versioned so Python and C++ cannot silently disagree.

## Five milestone boundaries

| Milestone | Deliverable | Completion check |
| --- | --- | --- |
| 1. Working inference | Pinned model, prepared sample tensors, Python and C++ ONNX Runtime runners | Both run the same tensors and output shapes, values, and top-1 predictions agree within stated tolerance. |
| 2. Benchmark runner | Warm-up, repeated timings, result schema, process-memory sampling | A documented command produces raw JSON and derived CSV; a rerun preserves its configuration and environment. |
| 3. Fair comparison | Batch/thread sweeps and a controlled concurrency experiment | Python and C++ results include p50/p95/p99, throughput, memory, repetitions, machine details, and an explanation of measurement limits. |
| 4. Optimization | One reproducible INT8 quantization experiment | Baseline and INT8 results show latency, throughput, memory, and accuracy or agreement, with any trade-off explained. |
| 5. Resume-ready release | Automated checks, setup guide, example results, charts, demo, findings | A new user can build both runners, run a short benchmark, reproduce the report, and understand what the numbers mean. |

## Scope of the first release

One pretrained image-classification model, CPU execution, Python and C++, and ONNX Runtime form the required path. GPU and multiple inference engines are future extensions. Choose the exact model and dataset during Milestone 1, then pin their source, license, version, and hashes before publishing measured claims.

Milestone 1 uses SqueezeNet 1.0 (opset 12), whose exported input has a fixed batch dimension of 1. Before a batch-size sweep in Milestone 3, validate a dynamic-batch export or choose another pinned model that supports the intended batch sizes. The smoke-test input is generated and has no ground-truth label; accuracy claims require a separate labeled dataset.
