# EdgeBench

EdgeBench is a local Python CLI that helps you decide which version of a trained classifier to deploy on a small device, given limits on latency, memory, size and accuracy.

- **Convert.** Export PyTorch models to ONNX and check that the outputs match.
- **Shrink.** Quantize to INT8, prune channels, fine-tune, or distill a smaller student.
- **Measure.** Benchmark latency, memory, throughput, accuracy and deadline misses in fresh processes, on macOS or in resource-limited ARM64 Linux containers.
- **Choose.** Rank candidates on validation data under your budgets, explain the choice and confirm it on held-out data.

[Measured results](docs/REPORT.md) · [macOS tables](docs/native/README.md) · [ARM64 Linux tables](docs/linux/README.md) · [Compression tables](docs/compression/README.md) · [Methodology](docs/METHODS.md) · [Roadmap](ROADMAP.md)

## What we tested

The study uses two classification tasks. FaultSense detects hydraulic system faults from sensor data with very small CNN and GRU models. Digits classifies handwritten digits with ResNet-18 and a small CNN.

| Experiment | Question |
|:---|:---|
| FP32 and INT8 | Does quantization make a model faster, and what does it cost in accuracy? |
| Pruning and distillation | Do they beat training a model properly in the first place? |
| Runtime settings | Do threads, batching or graph optimization help? |
| Linux resource limits | What happens with 1 to 4 CPUs, little memory or a busy machine? |
| Sustained load | Does latency drift over about 50 seconds of continuous inference? |

Every benchmark configuration ran three times in a fresh process or container.

## What we found

| Recommended model | Held-out macro F1 | Size | Worst P95, macOS | Worst P95, Linux |
|:---|---:|---:|---:|---:|
| FaultSense: fine-tuned CNN, FP32 | 0.976 | 27.6 KiB | 0.017 ms | 0.016 ms |
| Digits: small CNN, static INT8 | 0.978 | 32.7 KiB | 0.057 ms | 0.059 ms |

- **Quantization depends on the model and platform.** INT8 made ResNet-18 about 5 times faster on macOS, but slowed the pruned CNN on Linux.
- **Pruning saved size and time but cost accuracy.** It first appeared to improve accuracy. Giving the unpruned model the same extra training showed that the gain came from the training.
- **Distillation did not help** on either task with the one group of settings tried.
- **A small model can beat a compressed large one.** The small digits CNN was about 14 times faster than INT8 ResNet-18.
- **Default settings are not always fastest.** Full graph optimization made FP32 ResNet-18 about 7% slower on macOS.

All timings come from one M4 MacBook Air. The containers limit CPU and memory but do not reproduce a real edge device, and power and long-term heat were not measured. Digits is an easy task, so the small-model result may not carry over to harder ones. See the [full report](docs/REPORT.md) for evidence and caveats.

## Quick start

Use Python 3.12 and [uv](https://docs.astral.sh/uv/) on Apple Silicon or Linux. The lock selects CPU PyTorch wheels on Linux. Run commands from this checkout. The offline fixture needs no dataset download after installation.

```bash
git clone https://github.com/akramlodi/Edgebench.git
cd Edgebench
uv sync --locked --extra build
source .venv/bin/activate
edgebench --help
edgebench register examples.tiny:create
edgebench export tiny/linear
edgebench quantize tiny/linear dynamic
edgebench benchmark configs/tiny.toml demo --reps 2
edgebench compare demo
edgebench report demo work/demo-report
```

Open `work/demo-report/README.md`. These short runs test the pipeline. Use the full matrices for tail measurements. Choose a fresh run name each time. If macOS hides an editable installation's path file and the entry point cannot import the package, use `python -m edgebench` from the repository root.

## Reproduce the study

**Trust boundary.** Only load locally trusted Python factories, PyTorch checkpoints and joblib bundles. They can execute code. Keep data, model artifacts and traces under the ignored `work/` directory.

Use a prepared [FaultSense checkout](https://github.com/akramlodi/fault-sense) with `data/split.json`, sensor arrays and `artifacts/{cnn,gru}.joblib`. The study used commit `f0e53fcbc4201098e7f28d58d81f5412ba281e12`. If needed, prepare a **fresh sibling clone** in its own environment before activating EdgeBench.

```bash
git clone https://github.com/akramlodi/fault-sense.git ../fault-sense
(
  cd ../fault-sense
  git checkout f0e53fcbc4201098e7f28d58d81f5412ba281e12
  uv sync --locked
  .venv/bin/python -m faultsense.data
  .venv/bin/python -m faultsense.train cnn
  .venv/bin/python -m faultsense.train gru
)
source .venv/bin/activate
./reproduce.sh ../fault-sense
```

The script imports existing models read-only, trains students, fits the digits probe, exports, quantizes, profiles and runs the native matrix. The first digits run fetches torchvision's official ImageNet ResNet-18 weights. Training runs locally. The script writes native reports under `work/reports/` and leaves selection and confirmation explicit. For a subset, use individual commands.

```bash
edgebench faultsense ../fault-sense
edgebench export fault/cnn --opset 17
edgebench quantize fault/cnn static --count 128
edgebench inspect fault/cnn/static
edgebench profile fault/cnn/static
edgebench train scratch --width 16
edgebench train distilled --width 16 --temp 3 --alpha 0.5
edgebench train tuned --width 16
edgebench export fault/tuned
edgebench benchmark configs/smoke.toml smoke
```

Prune, fine-tune or distill any registered convolutional or linear model. Each command saves a new model and refuses to overwrite an existing one.

```bash
edgebench prune digits/resnet18 pruned --ratio 0.5
edgebench finetune digits/pruned pruned-ft --epochs 20 --lr 0.0003 --device auto
edgebench finetune digits/resnet18 resnet18-ft --epochs 20 --lr 0.0003 --device auto
edgebench distill digits/resnet18-ft student-kd --student examples.students:image_cnn --lr 0.003
edgebench distill digits/resnet18-ft student --student examples.students:image_cnn --lr 0.003 --alpha 0
```

Compare a pruned model with an unpruned one that had the same fine-tuning, and a distilled student with its `--alpha 0` counterpart. Otherwise extra training can look like a compression benefit. Use `--keep LAYER` for layers whose width must not change. If export reports a small logit difference on a model with large logits, see `edgebench export --help` for `--atol`. Run `./compression.sh` after `reproduce.sh` to repeat the compression study.

`train` runs the original FaultSense recipe. `train tuned` saves both `fault/pruned` and `fault/tuned`. Export each checkpoint after training. Rebuilding a checkpoint requires re-export and re-quantization before comparison. Use `edgebench digits`, `edgebench export digits/resnet18` and `edgebench quantize digits/resnet18 static` to run the vision workload independently. The native matrix requires all variants.

## Choose a deployment

```bash
edgebench select native fault --p95 0.1 --rss 100 --size 0.03 --f1 0.90 --misses 0.01 --objective f1
edgebench select native digits --p95 3 --rss 160 --size 16 --accuracy 0.90 --objective p95
```

Use milliseconds, MiB and fractions. These are example budgets. The selector considers completed, prediction-stable runs at batch one by default. It filters on worst repeated tails, RSS and miss rate. It reports feasible count, rationale, winning settings and four-dimensional Pareto IDs. No feasible result exits nonzero. See `edgebench select --help` for alternate objectives and resource strata.

Freeze the decision before running `edgebench confirm PATH_TO_SELECTION_JSON` on the path printed by select. Confirmation checks the artifact digest, switches to test and refuses to overwrite that decision's previous confirmation. Keep test results out of subsequent tuning.

## ARM64 Linux

Use an ARM64 Docker engine with cgroup v2 and at least four virtual CPUs. On this Mac the isolated profile used the following commands.

```bash
brew install docker colima
colima start edgebench --activate=false --cpu 4 --memory 3 --disk 12 --mount "$PWD:w"
export DOCKER_CONTEXT=colima-edgebench
docker info --format '{{.Architecture}}'
docker build --platform linux/arm64 -t edgebench:local .
edgebench benchmark configs/linux.toml linux
edgebench report linux work/reports/linux
edgebench select linux fault --cpus 1 --memory 256 --objective p95
edgebench benchmark configs/linux-stress.toml linux-stress
edgebench benchmark configs/linux-memory.toml linux-memory
edgebench report linux-memory work/reports/linux-memory
edgebench benchmark configs/linux-recommended.toml linux-recommended
colima stop edgebench
unset DOCKER_CONTEXT
```

Use the existing engine directly on ARM64 Linux. The image contains only the CPU inference dependencies. Rebuild it when changing worker code. The launcher bind-mounts `work/`, disables networking during trials, sets memory and swap limits and cleans up each container. A Docker build requires network access. The full Linux matrix needs the CNN and ResNet-18 FP32 and static variants. The stress and memory configurations also need the tuned CNN. The recommended model run needs the compression study models. It and the memory run are expected to exit nonzero, because some caps are too small for the models. Reports list those failures. Failed configurations leave JSON diagnostics. A partially successful matrix can still be reported.

## Extend EdgeBench

The supported contract is one dynamic-batch float32 input and one float32 logit matrix. Each task has one or more categorical heads. Non-batch dimensions are fixed by the workload. Supply integer labels starting at zero, concatenated logits in head order, and disjoint train, validation and test indices.

1. Adapt [examples/tiny.py](examples/tiny.py). A trusted factory calls `edgebench.pack.register` with arrays, split indices and class counts. Pass train-only normalization statistics, or a `transform="module:function"` accepting a NumPy batch. Optional `metrics="module:function"` receives labels and predictions shaped (samples, heads) and returns additional JSON metrics. Install custom modules in the worker environment too, including the Docker image when applicable.
2. Save an importable PyTorch module with `edgebench.build.save(task, name, model)` and export it. Alternatively, after registering the data, run `edgebench import-onnx TASK/NEW_MODEL model.onnx` for a self-contained FP32 graph. Imported graphs have no PyTorch reference. Their parameter count is an initializer-element estimate.
3. Reference `TASK/MODEL/VARIANT` in TOML. The variants are `torch`, `fp32`, `static` and `dynamic`. Each group's grid expands as a Cartesian product. See [native](configs/native.toml) and [Linux](configs/linux.toml) examples. Keep environments and task definitions fixed within a study.

The generic engine supports classification. Training, distillation and pruning work on any registered PyTorch classifier, except that recurrent networks cannot be pruned. Imported ONNX graphs can be quantized and benchmarked but not trained or pruned. A student factory receives the preprocessed input shape and logit count, as in [examples/students.py](examples/students.py). GRU quantization only covers the compatible classifier. CoreML, accelerators for inference and QAT are outside this release.

## Development

```bash
python -m pytest -q
ruff check .
ruff format --check .
```

GitHub Actions runs the offline fixture tests on Linux. The full performance study runs manually on local hardware. [MIT license](LICENSE) applies to EdgeBench code. Upstream models and datasets retain their own terms.
