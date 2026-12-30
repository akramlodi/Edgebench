# EdgeBench roadmap

| Phase | Acceptance gate | Progress |
|---|---|---|
| 1. Workloads and export | Trusted read-only FaultSense import, grouped splits, frozen ResNet-18 probe, PyTorch parity at batch 1 and 32 | Passed on M4 |
| 2. Optimization | Dynamic MatMul and static QDQ, paired students, physically narrower convolution tensors | Trained and exported |
| 3. Measurement | Isolated trials, raw timings, constraints and Pareto tests, validation-only selection | Native sweep underway |
| 4. Deployment | ARM64 cgroup CPU and memory checks, contention and failure capture | Docker smoke test passed |
| 5. Release | Tests, CI, readable reproduction guide, operator evidence, reports, held-out confirmation | In progress |

Initial inspection found an empty main, Apple M4 with 16 GiB and MPS, Python 3.12 ARM64, torch 2.10 and ORT 1.32 CPU. FaultSense f0e53fc contains trusted local bundles and grouped splits. The dynamic registry omits GRU. A dedicated Colima profile supplies the missing Linux environment.

Future work includes repeated training seeds, longer thermal soaks, a modern exporter once GRU parity is confirmed, and device-specific experiments on real target hardware. Consider quantization-aware training if a validation budget requires it.
