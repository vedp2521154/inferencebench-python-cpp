# InferenceBench: FP32 versus calibrated INT8

Run ID: `20261229T031900085509Z`. ONNX Runtime 1.31.0 on Windows-10-10.0.26100-SP0; 4 logical CPUs; 16.0 GiB RAM.

FP32 SHA-256: `dec81a8684617770b3cf13fadc1d92565d1d453d23935fc6388b792d99c992bd`; INT8 SHA-256: `292cb1d801de1da8c5998d7f0e89b19669ad4a60a465ab71655320a84c0c18d7`.

Model file size: FP32 4.72 MiB; INT8 1.23 MiB.

INT8 uses static QDQ quantization of Conv operators, MinMax calibration on 16 synthetic images, unsigned 8-bit activations, signed 8-bit per-tensor weights. Calibration and evaluation seeds are disjoint.

Evaluation top-1 agreement with FP32: 13/16 (81.2%); mean absolute score difference 7.8507e-05; largest absolute score difference 0.0175227.

| ORT intra threads | Runner | Model | Median p50 ms | Median p95 ms | Median p99 ms | Median images/s | Images/s range | Median peak process MiB |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | python | fp32 | 2.864 | 2.956 | 3.006 | 346.4 | 344.8–348.3 | 65.3 |
| 1 | python | int8 | 2.098 | 2.162 | 2.410 | 475.5 | 430.5–477.0 | 65.1 |
| 1 | cpp | fp32 | 2.780 | 2.865 | 2.901 | 358.4 | 346.2–361.3 | 43.6 |
| 1 | cpp | int8 | 2.176 | 2.224 | 2.265 | 459.6 | 458.8–466.3 | 42.1 |
| 2 | python | fp32 | 1.551 | 2.890 | 2.902 | 599.7 | 575.1–648.8 | 65.0 |
| 2 | python | int8 | 1.399 | 1.471 | 2.082 | 704.9 | 675.1–726.4 | 65.4 |
| 2 | cpp | fp32 | 1.532 | 1.626 | 1.917 | 649.2 | 604.2–651.6 | 43.8 |
| 2 | cpp | int8 | 1.424 | 2.137 | 2.152 | 668.7 | 569.9–703.3 | 42.4 |

## Interpretation and limits

- Every benchmark request is the same prepared synthetic tensor, batch size 1, concurrency 1. Each condition is repeated; model order alternates. Both runners use the same CPU execution provider and ONNX Runtime version. Python/C++ scores are checked for each model and repetition.
- Each latency measures one blocking inference call after model load and warm-up. Throughput is measured calls divided by measured wall time. Percentiles use linear interpolation; raw latencies are in case JSON files.
- Peak process memory is sampled after model load through warm-up and measurement. It is not model-only memory, can miss brief peaks, and does not measure model-loading peak.
- Synthetic evaluation images have no labels and may not resemble real photos. Top-1 agreement and score drift measure changes from FP32, not classification accuracy. A labeled real-image dataset is needed for an accuracy claim.
- Speed and memory results depend on CPU, ONNX Runtime kernels, thread count, cache state, and CI noise. INT8 is an experiment, not a guaranteed speedup.

Source: https://github.com/vedp2521154/inferencebench-python-cpp/actions/runs/52439876116 (full raw artifact: milestone4-full-results).
