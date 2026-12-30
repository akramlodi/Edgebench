# EdgeBench roadmap
1. Workload packs and CLI. Import the original FaultSense splits read-only, train a frozen ResNet-18 probe, verify dynamic-batch FP32 exports against PyTorch.
2. Optimization. Check graph coverage for dynamic MatMul and static QDQ, compare matched students and physically narrower convolutions.
3. Measurement. Isolate processes, retain raw timings, validate constraints and Pareto dominance. Freeze selection before test.
4. Deployment. Verify ARM64 Linux cgroup quotas, stress and failure capture separately from native measurements.
5. Release. Run tests, publish reproducible measurements, report limitations and document reuse.

Initial inspection found an empty main, Apple M4 with 16 GiB and MPS, Python 3.12 ARM64, torch 2.10 and ORT 1.32 CPU. No Docker CLI. FaultSense f0e53fc contains trusted local bundles and grouped splits. Dynamic GRU is absent from ORT's registry. Avoid claims about recurrent INT8 or hardware acceleration.
