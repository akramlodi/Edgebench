# EdgeBench study

## Results

The [native study](native/README.md) covers 30 configurations with three fresh-process repetitions on an M4 MacBook Air. The [Linux study](linux/README.md) uses an ARM64 Colima VM with cgroup v2. The tables show validation quality and conservative tail latency across repetitions. The [methodology](METHODS.md) defines the measurements and limitations.

### Native deployment decisions

The FaultSense budget required P95 ≤ 0.1 ms, RSS ≤ 100 MiB, size ≤ 0.03 MiB, macro F1 ≥ 0.90 and misses ≤ 1%. The highest validation F1 among feasible stable configurations was the fine-tuned pruned CNN. Its validation F1 was 0.9496 and worst P95 was 0.01392 ms. On the held-out 279 cycles it achieved 0.9169 macro F1, 0.9167 mean component accuracy, 0.01217 ms P95 and 58.5 MiB peak RSS. See the [frozen decision](evidence/fault-11.selection.json) and [confirmation](evidence/fault-11.selection.test.json).

For digits, the budget allowed P95 ≤ 3 ms, RSS ≤ 160 MiB, size ≤ 16 MiB and accuracy ≥ 0.90. Static ResNet-18 had the lowest feasible P95. Validation accuracy was 95.93% and worst P95 was 1.291 ms. The held-out 270 images yielded 95.56% accuracy, 0.9554 macro F1, 0.803 ms P95 and 89.5 MiB peak RSS. See the [decision](evidence/digits-15.selection.json) and [confirmation](evidence/digits-15.selection.test.json).

### What changed

- FaultSense CNN static quantization reduced the ONNX artifact from 0.02691 to 0.01314 MiB and worst P95 from 0.02287 to 0.01733 ms. Validation F1 changed from 0.9264 to 0.9260. CPU profiling showed QLinearConv and QGemm alongside conversion and floating-point operations.
- GRU dynamic quantization reduced size from 0.02424 to 0.02337 MiB. Worst P95 moved from 0.08658 to 0.08754 ms. The recurrent kernel remained floating point, with DynamicQuantizeMatMul in the classifier. The small change is within the range where more repetitions would be needed to establish a speed difference.
- Static ResNet-18 reduced artifact size from 42.65 to 10.78 MiB and worst P95 from 7.027 to 1.291 ms. Validation accuracy rose from 94.44% to 95.93% on this split. The profile includes quantized convolutions and adds plus remaining floating-point operations. The measured accuracy change is specific to this probe and split.
- The independently trained 16-channel student achieved 0.8873 validation F1. Distillation achieved 0.8526 with the same capacity and training seed. This run provides no evidence of a distillation benefit. Repeating training seeds would help establish variability.
- Channel pruning reduced the CNN from 6,894 to 2,686 parameters. Validation F1 fell to 0.5634 before fine-tuning and recovered to 0.9496 afterward. Static quantization of the tuned model reduced size further and yielded 0.9350 F1. Fine-tuning materially affected the quality comparison.

### Runtime interpretation

ResNet-18 FP32 benefited from two intra-op threads in the measured sweep. Four threads had more variable tails. Batch eight increased samples per second with a substantially longer per-batch tail. For the tiny CNN, disabling graph optimization removed fusion and increased the worst measured P95. Threading gains at this scale are small relative to observed variation.

The native sweep used a 1 ms deadline for every task. The digit model's FP32 and static results missed it in at least one repetition, even though static was much faster. The digit selection used a 3 ms P95 constraint and did not impose a miss-rate constraint. Choose a miss-rate budget explicitly for deployments that require one.

## Scope

These measurements cover one training seed and one development machine. FaultSense uses one test rig and pre-aligned cycles. Digits uses a frozen ImageNet backbone with a new linear classifier on 64×64 images. It measures digit classification quality, not ImageNet quality. No power, thermal or real-time guarantees were measured. Consult the Linux results for quota and pressure behavior.

## Linux deployment

The [Linux table](linux/README.md) includes 28 configurations and 84 container runs. Each run verified the ARM64 architecture, CPU quota and memory cap using cgroup v2. The quota matrix covers 1, 2 and 4 CPUs at 256, 512 and 1,024 MiB for the FaultSense CNN. ResNet-18 was tested at one CPU and 256 or 512 MiB.

At one CPU and 256 MiB, static CNN had 0.0143 ms worst P95 versus 0.0168 ms for FP32. Both had zero observed misses at the 0.1 ms deadline. Under one background CPU worker and 128 MiB of allocated memory, static reached 0.0150 ms and 0.1% worst misses. FP32 reached 0.0180 ms and 0.3% worst misses. These are observed rates across short runs.

At one CPU and 256 MiB, static ResNet-18 reached 1.141 ms worst P95 and 92.4 MiB peak process RSS. FP32 reached 5.799 ms and 112.7 MiB. At the Linux 5 ms deadline, worst miss rates were 0.1% and 96.2%, respectively. Static is the measured choice for this budget. The virtual machine and macOS results should be interpreted separately.

## Evidence

Each report directory contains trial records and a `timings.zip` archive. Each NPZ file in the archive contains the four timing columns documented in [Methods](METHODS.md). The [export and profile evidence](evidence) includes graph operator counts, numerical parity errors, training histories, selection decisions and held-out results. Model binaries and datasets are generated locally.
