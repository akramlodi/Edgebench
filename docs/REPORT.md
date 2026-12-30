# EdgeBench study

## TL;DR

EdgeBench compared versions of two classifiers to find the best one to deploy under limits on latency, memory, size and accuracy. FaultSense detects hydraulic faults with very small models. Digits classifies handwritten digits with ResNet-18 and a small CNN.

- **Deploy the fine-tuned FP32 CNN for FaultSense.** It scored 0.976 macro F1 on held-out data, with a worst P95 near 0.017 ms.
- **Deploy the small static INT8 CNN for digits.** It scored 0.978 macro F1 on held-out data at 33 KiB, with a worst P95 near 0.06 ms. Fine-tuned ResNet-18 had higher validation F1, at 0.993, if accuracy matters more than speed.
- **Both met their budgets on macOS and Linux.** Both also ran under a 32 MiB container limit. Plan for about 70 MiB of process memory on a real device.
- **Quantization has to be measured for each model and platform.** INT8 made ResNet-18 about 5 times faster on macOS and halved its smallest working memory limit. It slowed the pruned CNN by about 7% on Linux.
- **Pruning traded accuracy for size and speed.** With equal training it lowered macro F1 by 0.028 on the CNN and 0.013 on ResNet-18. Pruned ResNet-18 kept a quarter of its parameters and ran about 3 times faster.
- **Distillation did not help** on either task with the one group of settings tried.
- **Runtime defaults are not always best.** Full graph optimization made FP32 ResNet-18 about 7% slower on macOS. More threads helped ResNet-18 on both platforms.

The results come from one M4 MacBook Air and containers running on it. They do not cover real edge hardware, power use or long-term heat. ONNX Runtime GRU latency was unstable and is reported as inconclusive.

## Results

The [native study](native/README.md) covers 30 configurations with three fresh-process repetitions on an M4 MacBook Air. The [Linux study](linux/README.md) uses an ARM64 Colima VM with cgroup v2. Follow-up Linux runs cover [stress and thread scaling](linux-stress/README.md) and [small memory caps](linux-memory/README.md). The [compression study](compression/README.md) adds controls with equal training and extends pruning and distillation to ResNet-18. The tables show validation quality and conservative tail latency across repetitions. The [methodology](METHODS.md) defines the measurements and limitations.

### Recommended models

| Task | Model | Held-out macro F1 | Held-out accuracy | Size MiB | Worst native P95 ms | Worst Linux P95 ms |
|:---|:---|---:|---:|---:|---:|---:|
| FaultSense | Fine-tuned CNN, FP32, not pruned | 0.976 | 97.5% | 0.0269 | 0.0173 | 0.0158 |
| Digits | Small student, static INT8, trained on labels | 0.978 | 97.8% | 0.0319 | 0.0575 | 0.0594 |

These come from the [compression study](#compression-study-with-equal-training-controls) and replace the earlier choices below, which were made from a smaller set of candidates. Linux values use one CPU and 256 MiB and come from the [Linux check](#linux-check-of-the-recommended-models).

### Compression study with equal-training controls

The first study compared a pruned CNN that had 35 extra epochs of training with an original that had none. That comparison could not separate pruning from extra training. This study gives both sides the same training.

| Comparison | Control F1 | Treated F1 | Paired difference (95% interval) | Seeds |
|:---|---:|---:|---:|---:|
| Prune half the CNN channels | 0.974 | 0.947 | -0.028 ± 0.004 | 10 |
| Prune half the ResNet-18 channels | 0.996 | 0.983 | -0.013 ± 0.004 | 5 |
| Distill a 24,346-parameter digits student | 0.969 | 0.962 | -0.007 ± 0.007 | 10 |

Values are the best validation macro F1 per seed, listed in the [seed record](evidence/compression-seeds.json).

- **Pruning costs accuracy.** The earlier gain of the pruned CNN over the original came from fine-tuning. The unpruned CNN with the same fine-tuning was better on every seed.
- **Pruning still buys size and speed.** Pruned ResNet-18 has a quarter of the parameters. Its FP32 mean P50 fell from 3.96 to 1.21 ms, and static quantization took it to 0.28 ms in 2.76 MiB with 0.971 validation F1. Before fine-tuning it was at chance level.
- **Distillation did not help on either task.** The digits teacher was the fine-tuned ResNet-18. The effect is small and other temperatures and weightings were not tried.
- **Architecture mattered most.** The digits student reached 0.956 validation F1 at 0.050 ms P50 after static quantization, about 15 times faster than static ResNet-18. A small network suits this simple task, and the result may not carry over to harder ones.

The original budgets were applied to these candidates. FaultSense maximized F1 and [chose the fine-tuned CNN](evidence/compression-fault-2.selection.json), which [scored 0.9761 macro F1](evidence/compression-fault-2.selection.test.json) on held-out data against 0.9169 for the pruned CNN. Digits minimized P95 and [chose the static student](evidence/compression-digits-14.selection.json), which [scored 0.9775](evidence/compression-digits-14.selection.test.json) against 0.9554 for static ResNet-18. Selection used validation data only, but this is the second model per task confirmed on each test split. Fine-tuned ResNet-18 had the highest digits validation F1 at 0.993 and is the choice when quality matters more than latency.

### First native deployment decisions

The FaultSense budget required P95 ≤ 0.1 ms, RSS ≤ 100 MiB, size ≤ 0.03 MiB, macro F1 ≥ 0.90 and misses ≤ 1%. The highest validation F1 among feasible stable configurations was the fine-tuned pruned CNN. Its validation F1 was 0.9496 and worst P95 was 0.01225 ms. On the held-out 279 cycles it achieved 0.9169 macro F1, 0.9167 mean component accuracy, 0.01221 ms P95 and 58.5 MiB peak RSS. See the [frozen decision](evidence/fault-11.selection.json) and [confirmation](evidence/fault-11.selection.test.json).

For digits, the budget allowed P95 ≤ 3 ms, RSS ≤ 160 MiB, size ≤ 16 MiB and accuracy ≥ 0.90. Static ResNet-18 had the lowest feasible P95. Validation accuracy was 95.93% and worst P95 was 0.794 ms. The held-out 270 images yielded 95.56% accuracy, 0.9554 macro F1, 0.804 ms P95 and 89.4 MiB peak RSS. See the [decision](evidence/digits-15.selection.json) and [confirmation](evidence/digits-15.selection.test.json).

### What changed

- FaultSense CNN static quantization reduced the ONNX artifact from 0.02691 to 0.01314 MiB and worst P95 from 0.01842 to 0.01142 ms. Validation F1 changed from 0.9264 to 0.9260. CPU profiling showed QLinearConv and QGemm alongside conversion and floating-point operations.
- GRU dynamic quantization reduced size from 0.02424 to 0.02337 MiB. The recurrent kernel remained floating point, with DynamicQuantizeMatMul in the classifier. Latency was inconclusive. Per-repetition P50 was 0.086, 0.086 and 0.074 ms for FP32 against 0.073, 0.056 and 0.079 ms for dynamic, and an earlier run on a busier machine ordered the two the other way. ONNX Runtime GRU timing stayed unstable between processes when every other configuration was steady. The cause was not identified.
- Static ResNet-18 reduced artifact size from 42.65 to 10.78 MiB and worst P95 from 4.184 to 0.794 ms. Validation accuracy rose from 94.44% to 95.93% on this split. The profile includes quantized convolutions and adds plus remaining floating-point operations. The measured accuracy change is specific to this probe and split.
- The independently trained 16-channel student achieved 0.8873 validation F1. Distillation achieved 0.8526 with the same capacity and training seed. Repeating both across [ten seeds](evidence/fault/distillation-seeds.json) gave a mean of 0.8528 for distillation against 0.8753 from scratch. The paired difference was -0.023 with a 95% interval of ±0.018, and distillation scored lower on eight seeds. At this temperature, weighting and epoch budget, distillation hurt validation F1. Other settings were not tried.
- Channel pruning reduced the CNN from 6,894 to 2,686 parameters. The accuracy gain described here comes from fine-tuning, as the compression study shows. Validation F1 fell to 0.5634 before fine-tuning and recovered to 0.9496 afterward. Natively, static quantization of the tuned model reduced size from 0.01109 to 0.00867 MiB and F1 to 0.9350. Its mean P50 was 0.0090 ms against 0.0115 ms for FP32 and it was faster in every repetition. On Linux it was slightly slower, as described below.

### Runtime interpretation

Repeated P50 values agreed within about 5% for every configuration except the ONNX Runtime GRU variants, and typically within about 1%.

- **Threads.** ResNet-18 FP32 mean P50 fell from 3.98 to 2.33 to 1.70 ms at one, two and four intra-op threads. The tiny CNN improved from 0.0168 to 0.0134 ms with two threads and gained nothing more from four.
- **Graph optimization.** For the tiny CNN, full optimization was about 3% faster at P50 than none. For ResNet-18 FP32 it was about 7% slower than the disabled, basic and extended levels, at 3.98 against 3.73 ms, in every repetition. The default level is not always the fastest, so measure it for each model.
- **PyTorch against ONNX Runtime.** ONNX Runtime FP32 was more than twice as fast for the tiny CNN and slower for ResNet-18, at 3.98 ms against 2.98 ms for PyTorch. It used far less memory in both cases, at 125 against 312 MiB for ResNet-18.
- **Batch size.** Batch eight more than doubled samples per second for the tiny CNN and gave no throughput gain for ResNet-18, while its per-batch latency rose about eightfold.
- **Parallel execution.** Parallel mode with two inter-op threads gave no benefit for either model.

The native sweep used a 1 ms deadline for every task. ResNet-18 FP32 missed it on every call at every thread count and optimization level. Static missed at most 0.3% of calls. The digit selection used a 3 ms P95 constraint and did not impose a miss-rate constraint. Choose a miss-rate budget explicitly for deployments that require one.

### Is quantization worthwhile for the tiny FaultSense models?

It depends on the model. Static quantization helped the original CNN: P50 was lower in all three native repetitions, F1 was almost unchanged and the file halved. The absolute saving was about 6 microseconds per inference and 14 KiB per model. Peak RSS stayed near 59 MiB because the runtime dominates memory.

The [static profile](evidence/fault/cnn/static.enable_all.profile.json) explains the limited gain. After the first call, the two convolutions fell from roughly 24 to 12 microseconds per inference, while quantize, dequantize and transpose steps added roughly 14. Kernel durations are recorded in whole microseconds with profiling enabled, so they indicate where time goes and do not replace the timed results. The totals in the profile files include a much slower first call.

For the tuned CNN, quantization cost 0.015 F1. It was about 22% faster on macOS and about 7% slower on Linux, so the answer also depends on the platform. For the GRU, the recurrent kernel stayed in floating point and no reliable benefit was found. ResNet-18 has far more convolution work to offset the conversion steps, and its worst P95 fell by about 81%.

## Scope

These measurements cover one development machine. Published models use one training seed. The distillation and pruning comparisons were repeated across seeds. FaultSense uses one test rig and pre-aligned cycles. The first digits model uses a frozen ImageNet backbone with a new linear classifier on 64×64 images, and the compression study also fine-tunes the backbone. It measures digit classification quality, not ImageNet quality. No power, thermal or real-time guarantees were measured. Consult the Linux results for quota and pressure behavior.

- Native results come from a repeat run on AC power with the machine left alone and no macOS thermal warnings. Ordinary background services and the editor were still open. The repeat replaced an earlier run that overlapped with development work, whose repetitions typically differed by 29%.
- Most native FaultSense repetitions timed well under one second of inference. They do not represent sustained load or thermal behavior.

## Linux deployment

The [Linux table](linux/README.md) includes 28 configurations and 84 container runs. Each run verified the ARM64 architecture, CPU quota and memory cap using cgroup v2. The quota matrix covers 1, 2 and 4 CPUs at 256, 512 and 1,024 MiB for the FaultSense CNN. ResNet-18 was tested at one CPU and 256 or 512 MiB.

Three limits apply to this first matrix. Every configuration used one inference thread, so it cannot show scaling from additional CPUs. Container memory peaked near 169 MiB, so no memory limit was reached. It omits the tuned CNN. The follow-up study below addresses all three.

At one CPU and 256 MiB, static CNN had 0.0143 ms worst P95 versus 0.0168 ms for FP32. Each missed the 0.1 ms deadline once in 15,000 calls, a worst-repetition rate of 0.02%. Under one background CPU worker and 128 MiB of allocated memory, static reached 0.0150 ms and 0.08% worst misses. FP32 reached 0.0180 ms and 0.26% worst misses. With the background CPU worker alone the order reversed, at 0.36% for static and 0.05% for FP32. These rates vary between short runs and do not establish which variant misses fewer deadlines.

At one CPU and 256 MiB, static ResNet-18 reached 1.141 ms worst P95 and 92.4 MiB peak process RSS. FP32 reached 5.799 ms and 112.7 MiB. At the Linux 5 ms deadline, worst miss rates were 0.1% and 96.2%, respectively. Static is the measured choice for this budget. The virtual machine and macOS results should be interpreted separately.

### Follow-up: tuned model, threads and sustained load

The [stress study](linux-stress/README.md) completed all 17 configurations with three repetitions each.

- **Tuned CNN.** At one CPU and 256 MiB it reached 0.0102 ms worst P95 against 0.0156 ms for the original CNN, with higher validation F1. With a background CPU worker, worst P95 was 0.0115 ms and worst misses of the 0.1 ms deadline were 0.04%.
- **Quantizing the tuned CNN.** Static P50 was slightly higher than FP32 in every repetition, at 0.0093 to 0.0097 ms against 0.0089 to 0.0090 ms. It also lost 0.015 F1. FP32 is the better choice for this model.
- **Thread scaling.** With threads matched to the CPU quota, ResNet-18 FP32 mean P50 fell from 4.96 to 2.72 to 1.85 ms at 1, 2 and 4 CPUs. Static fell from 0.81 to 0.60 to 0.48 ms. The tuned CNN gained nothing, and its worst P95 was higher with four threads.
- **Sustained load.** Static ResNet-18 ran for about 50 seconds of continuous inference per repetition. P95 stayed between 0.815 and 0.857 ms in every sixth of each run, with no upward drift. The slowest single call took 5.1 ms, and 0.002% of calls missed the 5 ms deadline in the worst repetition. This is too short to characterize thermal behavior.

### Follow-up: minimum memory

The [memory study](linux-memory/README.md) lowered the container cap until models failed. Failures were consistent across all three repetitions and Docker reported each as an out-of-memory kill.

| Model | Killed at | Smallest cap that ran |
|:---|---:|---:|
| Tuned CNN FP32 and static | 24 MiB | 32 MiB |
| ResNet-18 static | 48 MiB | 64 MiB |
| ResNet-18 FP32 | 96 MiB | 128 MiB |

Static quantization halved the smallest working cap for ResNet-18 and made no difference for the tuned CNN, where the runtime dominates. Latency at the smallest working caps was close to that at larger ones. These caps are optimistic for a real device. Process RSS exceeds them, at about 66 MiB for the tuned CNN, because cached library pages already resident in the VM are not charged to the container. Plan device memory from RSS.

### Linux deployment decisions

The native budgets were applied to the one CPU, 256 MiB results, before the compression study added stronger candidates. They selected the same two models. Validation chose the [tuned FP32 CNN](evidence/linux-fault-0.selection.json) and [static ResNet-18](evidence/linux-digits-11.selection.json). On held-out data the [CNN](evidence/linux-fault-0.selection.test.json) had 0.0099 ms P95, 0.004% misses and 0.9169 macro F1. [ResNet-18](evidence/linux-digits-11.selection.test.json) had 0.884 ms P95, no misses and 95.56% accuracy. The same artifacts were already confirmed on this test split in the native study, so these runs confirm Linux latency and identical quality. They are not new evidence of generalization.

### Linux check of the recommended models

The [recommended model study](linux-recommended/README.md) ran the same artifacts in ARM64 containers. The original budgets at one CPU and 256 MiB again selected the [fine-tuned CNN](evidence/linux-recommended-fault-0.selection.json) and the [static student](evidence/linux-recommended-digits-9.selection.json).

- **Fine-tuned CNN, FP32.** Worst P95 was 0.0158 ms against 0.0103 ms for the pruned CNN, with validation F1 of 0.976 against 0.950. With a background CPU worker and 128 MiB of allocated memory it was 0.0167 ms, with 0.07% worst misses of the 0.1 ms deadline.
- **Fine-tuned CNN, static.** Quantization cut mean P50 by 15% and cost 0.002 F1, unlike for the pruned CNN, where it was slower on Linux. It is a sound alternative when size or latency matters more.
- **Static student.** Worst P95 was 0.0594 ms against 0.846 ms for static fine-tuned ResNet-18. Under the same CPU and memory pressure it was 0.0630 ms, with 0.13% worst misses of its 5 ms deadline. Those rare stalls come from sharing one CPU, because 99% of calls finished within 0.08 ms.
- **Memory.** Both ran at a 32 MiB cap and were killed at 24 MiB in every repetition. Peak process RSS was 68 to 70 MiB, which remains the safer planning figure.

Confirmation runs gave the same held-out quality as on macOS, with P95 of [0.0154 ms](evidence/linux-recommended-fault-0.selection.test.json) and [0.0594 ms](evidence/linux-recommended-digits-9.selection.test.json). They reuse the test splits and check Linux behavior only.

## Evidence

Each report directory contains trial records and a `timings.zip` archive. Each NPZ file in the archive contains the four timing columns documented in [Methods](METHODS.md). The [export and profile evidence](evidence) includes graph operator counts, numerical parity errors, training histories, selection decisions and held-out results. Model binaries and datasets are generated locally.
