# Milestone 3 example: repeated CPU comparison

Source: [passing full GitHub Actions run](https://github.com/vedp2521154/inferencebench-python-cpp/actions/runs/52435787782). The downloadable run artifact contains every raw timing and the generated CSV files. This checked-in report preserves one example after CI artifacts expire.

Configuration: 3 repetitions per condition, 5 warm-up calls and 30 measured requests per runner, 5 ms process-memory sampling. Inputs were the same generated image repeated within each batch.

## What this run shows

- At batch 1, one ORT thread, and one request at a time, Python and C++ were close: median p50 was 2.907 ms and 2.882 ms respectively. This run does not establish a general language winner.
- At batch 4, two ORT threads, and one request at a time, both delivered about 580 images/s. Process-memory peaks were about 90 MiB for Python and 68 MiB for C++; those figures include language/runtime overhead.
- Concurrent-request cases often had wider throughput ranges and higher tail latency. Compare the ranges and p95/p99 before choosing a setting.

Run ID: `20261229T024803768109Z`

Platform: `Windows-10-10.0.26100-SP0`; CPU: `AMD64 Family 26 Model 2 Stepping 1, AuthenticAMD`; logical cores: 4; RAM: 16.0 GiB; ONNX Runtime: 1.31.0.

Model SHA-256: `ef91fcdab2c34d1b39b399762a2a8bc2a859c7392864659eeec900cb5a47387c`; base tensor SHA-256: `4add2a7e34009c9cd9b245fd21195c3c0e4ccee877cb78f08fb0a1eea7172d78`.

Both language runners use the same ONNX Runtime CPU provider, dynamic model, prepared inputs, settings, and machine. Each condition runs at least twice; runner order alternates by repetition. A concurrency level uses that many worker threads sharing one inference session per process. Each request contains the listed batch size.

| Batch | ORT intra threads | Concurrent requests | Runner | Median p50 ms | Median p95 ms | Median p99 ms | Median images/s | Images/s range | Median peak process MiB |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | cpp | 2.882 | 2.967 | 2.980 | 345.9 | 343.6–346.9 | 43.0 |
| 1 | 1 | 1 | python | 2.907 | 2.992 | 3.031 | 341.5 | 340.9–342.2 | 64.7 |
| 1 | 1 | 2 | cpp | 3.004 | 3.081 | 3.086 | 661.3 | 508.8–672.7 | 43.3 |
| 1 | 1 | 2 | python | 2.982 | 3.077 | 3.097 | 665.7 | 624.3–668.5 | 66.0 |
| 1 | 2 | 1 | cpp | 1.611 | 2.926 | 2.952 | 517.2 | 485.7–625.5 | 43.2 |
| 1 | 2 | 1 | python | 1.566 | 1.684 | 1.724 | 619.9 | 615.7–633.7 | 65.3 |
| 1 | 2 | 2 | cpp | 3.082 | 3.773 | 3.883 | 627.6 | 571.1–629.0 | 43.5 |
| 1 | 2 | 2 | python | 3.153 | 3.899 | 4.000 | 615.8 | 563.2–645.6 | 65.6 |
| 2 | 1 | 1 | cpp | 5.729 | 5.997 | 6.054 | 344.8 | 342.8–349.0 | 51.4 |
| 2 | 1 | 1 | python | 5.814 | 5.997 | 6.027 | 343.6 | 336.7–344.0 | 73.6 |
| 2 | 1 | 2 | cpp | 6.029 | 11.230 | 11.263 | 547.4 | 533.2–557.0 | 51.9 |
| 2 | 1 | 2 | python | 6.005 | 9.930 | 10.898 | 591.6 | 581.2–654.4 | 73.8 |
| 2 | 2 | 1 | cpp | 3.140 | 5.175 | 6.196 | 592.3 | 529.8–630.9 | 51.5 |
| 2 | 2 | 1 | python | 3.170 | 4.308 | 5.464 | 609.9 | 559.8–610.4 | 73.6 |
| 2 | 2 | 2 | cpp | 6.166 | 7.879 | 7.947 | 622.2 | 579.6–646.4 | 52.1 |
| 2 | 2 | 2 | python | 6.624 | 8.249 | 8.393 | 546.7 | 534.5–600.0 | 74.3 |
| 4 | 1 | 1 | cpp | 12.247 | 12.676 | 12.718 | 325.8 | 312.1–326.9 | 68.1 |
| 4 | 1 | 1 | python | 12.288 | 12.525 | 12.641 | 325.0 | 324.9–335.3 | 89.8 |
| 4 | 1 | 2 | cpp | 13.548 | 22.517 | 23.256 | 484.9 | 465.3–550.6 | 69.2 |
| 4 | 1 | 2 | python | 12.985 | 22.217 | 22.605 | 552.9 | 545.8–623.0 | 91.0 |
| 4 | 2 | 1 | cpp | 6.510 | 9.070 | 10.873 | 578.6 | 544.5–584.1 | 68.1 |
| 4 | 2 | 1 | python | 6.595 | 8.679 | 10.216 | 582.1 | 485.3–599.0 | 90.2 |
| 4 | 2 | 2 | cpp | 13.497 | 16.129 | 16.354 | 569.3 | 555.0–584.8 | 69.2 |
| 4 | 2 | 2 | python | 13.656 | 16.392 | 17.226 | 565.6 | 541.9–622.5 | 91.5 |

## Interpretation and limits

- Latency is one blocking inference call on an already prepared tensor. Model load, image preprocessing, warm-up, and JSON writing are excluded. Concurrent-request wall time includes worker release/join overhead.
- Throughput uses total completed images divided by the measured wall interval; it is not inferred from a percentile. p50/p95/p99 use linear interpolation. Raw per-request latencies are in each case's runner JSON.
- Memory is sampled process RSS/working set after model load through warm-up and measurement. It includes runtime and language memory, may miss brief peaks, and is not model-only memory.
- The input is one generated image repeated within batches. This is a reproducible performance workload, not an accuracy benchmark or a representative production traffic mix.
- These measurements come from this machine and these short runs. CPU contention, frequency changes, cache state, and CI host noise can change results. Do not generalize a language winner from this report.
- Each case compares all output scores and per-image top-1 predictions before inclusion in the summary. Failed runs stop the experiment; successful rows have zero failed requests.
