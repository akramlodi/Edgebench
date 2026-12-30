# Experimental protocol

## Data boundaries

The build adapter imports FaultSense's own loader, target encoding, sensor alignment, head widths and fitted normalization. It reconstructs a portable sequential model from the trained encoder, mean/max pooling and original classifier. No retraining or split regeneration is needed for the teacher. The prepared UCI 447 data contains 1,628 training, 298 validation and 279 test cycles separated by complete combinations of component states. Each model receives 17 channels by 60 time steps. Accuracy averages the four component decisions. F1 averages class F1 within each component and then across components. Absent classes receive zero. This reproduces the FaultSense validation metric on its full splits. These are correlated cycles from one test rig.

For the second task, scikit-learn digits images are divided by 16, resized from 8×8 to 64×64 with bilinear interpolation, broadcast into three channels and normalized with ImageNet channel statistics. Two stratified splits with seed 447 yield 1,257 training and 270 examples each for validation and test. The frozen [torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) extracts 512 features on MPS when available. A new ten-class linear layer trains on those features for 150 full-batch AdamW steps at 0.01 on CPU. Inference executes the complete network. The smaller spatial dimensions reduce computation relative to a 224×224 workload.

## Model transformations

- Export uses the PyTorch 2.10 TorchScript exporter, inference mode via eval and disabled gradients for parity, opset 17 and dynamic batch axes. This exporter is deprecated. The GRU export warns about variable batches, so batch 1 and up to 32 validation items are checked. ONNX checker, ORT loading, shape, finite values and elementwise tolerances (absolute 0.0001, relative 0.00001) gate FP32 exports.
- Static [ORT quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) uses signed 8-bit QDQ, per-channel weights where supported and min/max calibration on 128 training rows sampled without replacement with seed 447. The allowlist is Conv, Gemm and MatMul. Dynamic signed weights target MatMul including compatible Gemm rewrites. Operator traces are collected separately. Quantized outputs are checked for shape and finite values and evaluated on labels. No FP32 equivalence is assumed after PTQ.
- The CNN students use two 16-channel convolutions. Both begin from identical initialization and use the same batches, dropout, AdamW at 0.003, seed 447 and 35 CPU epochs. The supervised term sums per-head cross entropy. The distilled loss is 0.5 times supervised loss plus 0.5 times squared temperature times the sum of teacher-to-student KL divergences at temperature 3. The teacher runs in eval mode. Each run retains its highest validation macro F1 checkpoint.
- Pruning ranks each convolution's output channels by L1 norm of retained input weights scaled by the absolute batch-normalization gain divided by running standard deviation including epsilon. It copies selected filters, biases, normalization statistics, next-layer inputs and both pooling branches of the linear classifier. Fine-tuning uses the same supervised protocol with learning rate 0.001.

## Timers and resources

Each repetition spawns a new Python process or container. The runner shuffles configuration order with seed 447 plus repetition index. Every configuration uses a seeded stream of validation row indices sampled with replacement. All label metrics use a separate pass over the complete split. Torch uses CPU eval with gradients disabled. ORT uses CPUExecutionProvider exclusively. Calls are synchronous. MPS training time is never counted as inference.

| Field | Definition |
|---|---|
| load, cold | Model deserialization or ORT session creation, then cumulative time through first prediction including decoding. Backend imports, process launch and data preparation are excluded. OS file caches may be warm. |
| pre, post | Mean time for selecting and normalizing an in-memory batch and decoding concatenated logits. The raw hydraulic alignment and image resize happen offline. |
| mean, std, p50, p95, p99 | Model invocation in ms including the Python binding and NumPy/Torch conversion where needed. Population standard deviation. |
| pipeline95 | P95 from batch preparation through decoded predictions. No network, sensor I/O, image loading or queuing. |
| throughput | Samples per second in the timed pipeline loop including timing and bookkeeping. Batch latency is per invocation. |
| cpu | Process CPU time delta divided by elapsed wall time times 100. Multiple threads can exceed 100%. Short loops are sensitive to counter granularity. |
| rss, overhead | Process high-water RSS through timing, in MiB, and its difference from resident memory immediately before backend setup. Includes interpreter and runtime. Allocations after timing are excluded. |
| cgroup | Linux CPU quota and period, memory cap, cgroup peak bytes, throttling counters and memory events. Includes pressure workers and later evaluation. Separate from process RSS. |
| size, parameters | Serialized artifact MiB excluding shared preprocessing, dependencies and data. Parameters count the source model, including the same logical weights after quantization. |
| misses | Fraction of model invocations strictly exceeding the configured deadline. No latency guarantee follows from a zero observed rate. |
| stable | Exact class agreement with the first batch on five repeats, plus matching full-split prediction hashes and model digests across repetitions. |

The native matrix uses 50 warmups, 2,000 timed calls per run at batch one and 1,000 at batch eight. Three independent process repetitions share the same trained weights. The native deadline is 1 ms. Linux uses 0.1 ms for the tiny CNN and 5 ms for ResNet-18. See the TOML matrices for per-group counts. The Linux follow-up matches intra-op threads to the CPU quota, times 50,000 calls for the CNNs and includes 60,000-call ResNet-18 runs. The distillation comparison uses seeds 447 and 1 through 9, with paired initialization and batches, and reports best validation macro F1. Its interval is a paired t interval. The stored NPZ array `ms` has columns pre, model, post and pipeline. JSON trial records preserve individual timings, versions, seeds, digests and outcome. Summary values use maxima for resource peaks, P95, P99 and miss rates and means of repetition statistics otherwise. Inspect individual records for timestamps and cgroup counters.

## Selection and limitations

Use fixed task, split, batch, system, deadline and pressure conditions. The four-dimensional frontier maximizes accuracy and minimizes P95, RSS and size. A point dominates another when no dimension is worse and at least one is better. The selected objective may also be F1, throughput or misses. Selection excludes incomplete, failed or inconsistent configurations. Tie breaks favor F1, lower P95, lower RSS and smaller artifacts.

The example budgets illustrate use of the selector. They are not production requirements. Validation is reused for checkpoint and deployment choices. Confirmation evaluates a single frozen choice per task. Multiple repetitions characterize runtime variation, not training uncertainty.

For tighter measurements keep the Mac plugged in, cool it between sweeps, close background applications and hold OS power mode constant. The published native run was repeated on AC power with the machine left alone, though background services and the editor stayed open. The first Linux matrix ran during active development. There was no CPU pinning, temperature logging or controlled cooldown. Repetition ranges expose some of this variation. Differences of a few microseconds demand replication. Containers approximate CPU time and memory budgets on a virtual Linux ARM64 machine. They cannot establish target processor performance, accelerator use, power draw, functional safety or hard real-time guarantees.
