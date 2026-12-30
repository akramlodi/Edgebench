# EdgeBench study

## Results

The [native study](native/README.md) covers 30 configurations with three fresh-process repetitions on an M4 MacBook Air. The [Linux study](linux/README.md) uses an ARM64 Colima VM with cgroup v2. The tables show validation quality and conservative tail latency across repetitions. The [methodology](METHODS.md) defines the measurements and limitations.

### Native deployment decisions

The FaultSense budget required P95 ≤ 0.1 ms, RSS ≤ 100 MiB, size ≤ 0.03 MiB, macro F1 ≥ 0.90 and misses ≤ 1%. The highest validation F1 among feasible stable configurations was the fine-tuned pruned CNN. Its validation F1 was 0.9496 and worst P95 was 0.01392 ms. On the held-out 279 cycles it achieved 0.9169 macro F1, 0.9167 mean component accuracy, 0.01217 ms P95 and 58.5 MiB peak RSS. See the [frozen decision](evidence/fault-11.selection.json) and [confirmation](evidence/fault-11.selection.test.json).

For digits, the budget allowed P95 ≤ 3 ms, RSS ≤ 160 MiB, size ≤ 16 MiB and accuracy ≥ 0.90. Static ResNet-18 had the lowest feasible P95. Validation accuracy was 95.93% and worst P95 was 1.291 ms. The held-out 270 images yielded 95.56% accuracy, 0.9554 macro F1, 0.803 ms P95 and 89.5 MiB peak RSS. See the [decision](evidence/digits-15.selection.json) and [confirmation](evidence/digits-15.selection.test.json).

### What changed

- FaultSense CNN static quantization reduced the ONNX artifact from 0.02691 to 0.01314 MiB and worst P95 from 0.02287 to 0.01733 ms. Validation F1 changed from 0.9264 to 0.9260. CPU profiling showed QLinearConv and QGemm alongside conversion and floating-point operations.
- GRU dynamic quantization reduced size from 0.02424 to 0.02337 MiB. Worst P95 moved from 0.08658 to 0.08754 ms, while mean P50 rose 27% from 0.05237 to 0.06646 ms. Per-repetition P50 was 0.048, 0.057 and 0.052 ms for FP32 against 0.086, 0.057 and 0.057 ms for dynamic. The recurrent kernel remained floating point, with DynamicQuantizeMatMul in the classifier. Dynamic quantization showed no speed benefit here and may be slower. The size of any slowdown needs more repetitions, because one repetition accounts for most of the difference.
- Static ResNet-18 reduced artifact size from 42.65 to 10.78 MiB and worst P95 from 7.027 to 1.291 ms. Validation accuracy rose from 94.44% to 95.93% on this split. The profile includes quantized convolutions and adds plus remaining floating-point operations. The measured accuracy change is specific to this probe and split.
- The independently trained 16-channel student achieved 0.8873 validation F1. Distillation achieved 0.8526 with the same capacity and training seed. This run provides no evidence of a distillation benefit. Repeating training seeds would help establish variability.
- Channel pruning reduced the CNN from 6,894 to 2,686 parameters. Validation F1 fell to 0.5634 before fine-tuning and recovered to 0.9496 afterward. Static quantization of the tuned model reduced size from 0.01109 to 0.00867 MiB and F1 to 0.9350. Its P50 ranged from 0.009 to 0.014 ms against 0.012 to 0.013 ms for FP32, so no speed benefit was established. Fine-tuning materially affected the quality comparison.

### Runtime interpretation

ResNet-18 FP32 benefited from two intra-op threads in the measured sweep. Four threads had more variable tails. Batch eight increased samples per second with a substantially longer per-batch tail. For the tiny CNN, disabling graph optimization removed fusion, but no reliable latency penalty was established. Its worst P95 of 0.0525 ms came from one repetition. The other two were 0.0224 and 0.0198 ms, similar to the 0.0176 to 0.0229 ms measured with full optimization. Threading gains at this scale are small relative to observed variation.

The native sweep used a 1 ms deadline for every task. ResNet-18 FP32 missed it on every call. Static missed 0.5%, 100% and 0% of calls across its three repetitions, with P50 between 0.79 and 1.28 ms. That spread shows how much this machine's state affected native timing. The digit selection used a 3 ms P95 constraint and did not impose a miss-rate constraint. Choose a miss-rate budget explicitly for deployments that require one.

### Is quantization worthwhile for the tiny FaultSense models?

It depends on the model. Static quantization helped the original CNN: P50 was lower in all three native repetitions, F1 was almost unchanged and the file halved. The absolute saving was about 5 microseconds and 14 KiB per model. Peak RSS stayed near 59 MiB because the runtime dominates memory.

The [static profile](evidence/fault/cnn/static.enable_all.profile.json) explains the limited gain. After the first call, the two convolutions fell from roughly 24 to 12 microseconds per inference, while quantize, dequantize and transpose steps added roughly 14. Kernel durations are recorded in whole microseconds with profiling enabled, so they indicate where time goes and do not replace the timed results. The totals in the profile files include a much slower first call.

For the tuned CNN, quantization cost 0.015 F1 without an established speed gain. For the GRU, the recurrent kernel stayed in floating point and there was no benefit. ResNet-18 has far more convolution work to offset the conversion steps, and its worst P95 fell by about 82%.

## Scope

These measurements cover one training seed and one development machine. FaultSense uses one test rig and pre-aligned cycles. Digits uses a frozen ImageNet backbone with a new linear classifier on 64×64 images. It measures digit classification quality, not ImageNet quality. No power, thermal or real-time guarantees were measured. Consult the Linux results for quota and pressure behavior.

- Native measurements overlapped with development activity on the same machine.
- Most FaultSense repetitions timed well under one second of inference. They do not represent sustained load or thermal behavior.
- The distillation comparison used one seed and cannot settle whether distillation helps.

## Linux deployment

The [Linux table](linux/README.md) includes 28 configurations and 84 container runs. Each run verified the ARM64 architecture, CPU quota and memory cap using cgroup v2. The quota matrix covers 1, 2 and 4 CPUs at 256, 512 and 1,024 MiB for the FaultSense CNN. ResNet-18 was tested at one CPU and 256 or 512 MiB.

Three limits apply to this matrix. Every configuration used one inference thread, so it cannot show scaling from additional CPUs. Container memory peaked near 169 MiB, so no memory limit was reached and out-of-memory handling was not exercised. The tuned CNN selected in the native study was not measured on Linux.

At one CPU and 256 MiB, static CNN had 0.0143 ms worst P95 versus 0.0168 ms for FP32. Each missed the 0.1 ms deadline once in 15,000 calls, a worst-repetition rate of 0.02%. Under one background CPU worker and 128 MiB of allocated memory, static reached 0.0150 ms and 0.08% worst misses. FP32 reached 0.0180 ms and 0.26% worst misses. With the background CPU worker alone the order reversed, at 0.36% for static and 0.05% for FP32. These rates vary between short runs and do not establish which variant misses fewer deadlines.

At one CPU and 256 MiB, static ResNet-18 reached 1.141 ms worst P95 and 92.4 MiB peak process RSS. FP32 reached 5.799 ms and 112.7 MiB. At the Linux 5 ms deadline, worst miss rates were 0.1% and 96.2%, respectively. Static is the measured choice for this budget. The virtual machine and macOS results should be interpreted separately.

## Evidence

Each report directory contains trial records and a `timings.zip` archive. Each NPZ file in the archive contains the four timing columns documented in [Methods](METHODS.md). The [export and profile evidence](evidence) includes graph operator counts, numerical parity errors, training histories, selection decisions and held-out results. Model binaries and datasets are generated locally.
