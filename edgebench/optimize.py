"""Structured pruning, supervised and distilled training and operator-limited PTQ."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .build import brief, device, load, save, seed, validate
from .pack import ROOT, Data, read, write
from .registry import resolve


def compact(teacher, width, prune=False):
    if not 0 < width < 32:
        raise ValueError("Choose width 1..31")
    src, _, head = teacher
    layers = []
    channels = torch.arange(src[0].in_channels)
    with torch.no_grad():
        for i in (0, 3):
            old, bn = src[i : i + 2]
            conv = nn.Conv1d(len(channels), width, old.kernel_size, padding=old.padding)
            norm = nn.BatchNorm1d(width)
            # Rank folded filter magnitudes on retained input channels.
            w = old.weight[:, channels]
            ranks = (
                w.abs().sum((1, 2))
                * bn.weight.abs()
                / torch.sqrt(bn.running_var + bn.eps)
            )
            keep = ranks.topk(width).indices
            if prune:
                conv.weight.copy_(w[keep])
                conv.bias.copy_(old.bias[keep])
                for attr in ("weight", "bias", "running_mean", "running_var"):
                    getattr(norm, attr).copy_(getattr(bn, attr)[keep])
            channels = keep
            layers.extend([conv, norm, nn.ReLU()])
        fc = nn.Linear(width * 2, head[1].out_features)
        if prune:
            fc.weight.copy_(
                head[1].weight[:, torch.cat([channels, channels + old.out_channels])]
            )
            fc.bias.copy_(head[1].bias)
    return nn.Sequential(
        nn.Sequential(*layers),
        deepcopy(teacher[1]),
        nn.Sequential(nn.Dropout(0.15), fc),
    )


def fit(
    task,
    model,
    teacher=None,
    epochs=35,
    lr=0.001,
    batch=64,
    temp=3.0,
    alpha=0.5,
    random_seed=447,
    backend="cpu",
):
    """Train on the train split. Return the best validation F1 model and a record.

    Every categorical head contributes a cross entropy term. A teacher adds the
    temperature-scaled divergence for each head, weighted by alpha.
    """
    if temp <= 0 or not 0 <= alpha <= 1 or min(epochs, batch, lr) <= 0:
        raise ValueError("Invalid training settings")
    dev = device() if backend == "auto" else backend
    d, v = Data(task, "train"), Data(task)
    y = torch.tensor(d.y, device=dev)
    model.to(dev)

    def features(data, idx):
        return torch.from_numpy(data.prep(idx)).to(dev)

    def outputs(net, data):
        with torch.no_grad():
            return torch.cat(
                [
                    net(features(data, slice(i, i + 2048)))
                    for i in range(0, len(data.x), 2048)
                ]
            )

    logits = outputs(teacher.to(dev).eval(), d) if teacher is not None else None
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    history, best, kept = [], -1, None
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(d.x)).split(batch):
            if len(idx) == 1 < len(d.x):
                continue  # Batch normalization cannot train on one row.
            a = model(features(d, idx.numpy())).split(d.widths, 1)
            loss = sum(F.cross_entropy(z, c) for z, c in zip(a, y[idx].T))
            if logits is not None:
                b = logits[idx].split(d.widths, 1)
                soft = sum(
                    F.kl_div(
                        F.log_softmax(z / temp, 1),
                        F.softmax(t / temp, 1),
                        reduction="batchmean",
                    )
                    for z, t in zip(a, b)
                )
                loss = (1 - alpha) * loss + alpha * temp**2 * soft
            opt.zero_grad()
            loss.backward()
            opt.step()
        score = v.scores(v.predict(outputs(model.eval(), v).cpu().numpy()))["f1"]
        history.append(score)
        if score > best:
            best, kept = score, deepcopy(model)
    return kept, dict(
        val_f1=history,
        seed=random_seed,
        temp=temp,
        alpha=alpha,
        device=dev,
        lr=lr,
        batch=batch,
        parameters=count(kept),
    )


def count(model):
    return sum(p.numel() for p in model.parameters())


def store(task, name, model, record, filename="train.json"):
    save(task, name, model)
    write(ROOT / task / name / filename, record)


def unused(task, name):
    if (ROOT / task / name).exists():
        raise ValueError(f"{task}/{name} already exists, choose a new model name")


def train(
    mode, width=16, epochs=35, temp=3.0, alpha=0.5, random_seed=447, backend="cpu"
):
    """The published FaultSense recipe with fixed names and learning rates."""
    seed(random_seed)
    teacher = load(ROOT / "fault/cnn")
    model = compact(teacher, width, mode == "tuned")
    if mode == "tuned":
        save("fault", "pruned", deepcopy(model))
    model, record = fit(
        "fault",
        model,
        teacher if mode == "distilled" else None,
        epochs,
        0.001 if mode == "tuned" else 0.003,
        temp=temp,
        alpha=alpha,
        random_seed=random_seed,
        backend=backend,
    )
    store("fault", mode, model, record | dict(width=width))


def finetune(task, name, new, random_seed=447, **settings):
    unused(task, new)
    seed(random_seed)
    model, record = fit(
        task, load(ROOT / task / name), random_seed=random_seed, **settings
    )
    store(task, new, model, record | dict(source=name))


def distill(task, name, new, student, random_seed=447, **settings):
    """Seed before building the student so alpha 0 is a matched scratch baseline."""
    unused(task, new)
    teacher = load(ROOT / task / name)
    d = Data(task)
    seed(random_seed)
    # Preprocessing can change the stored shape, such as broadcasting to RGB.
    shape = d.prep(slice(0, 1)).shape[1:]
    model = resolve(student)(shape, sum(d.widths))
    check_outputs(model, d)
    model, record = fit(task, model, teacher, random_seed=random_seed, **settings)
    store(task, new, model, record | dict(teacher=name, student=student))


def check_outputs(model, d):
    x = torch.from_numpy(d.prep(slice(0, min(2, len(d.x)))))
    with torch.no_grad():
        shape = tuple(model.eval()(x).shape)
    if shape != (len(x), sum(d.widths)):
        raise ValueError(f"Expected {sum(d.widths)} logits per row, got shape {shape}")


def prune(task, name, new, ratio=0.5, keep=()):
    """Remove whole channels from every dependent layer, including residual sums."""
    import torch_pruning as tp

    unused(task, new)
    if not 0 < ratio < 1:
        raise ValueError("Choose a ratio between 0 and 1")
    model = load(ROOT / task / name)
    if any(isinstance(m, nn.RNNBase) for m in model.modules()):
        raise ValueError("Recurrent layers cannot be pruned, use distill instead")
    d = Data(task)
    named = dict(model.named_modules())
    if missing := set(keep) - set(named):
        raise ValueError(f"Unknown layers {sorted(missing)}")
    x = torch.from_numpy(d.prep(slice(0, 1)))
    # The last weighted layer to run produces the logits and must keep its width.
    ran = []
    layers = (nn.Linear, nn.modules.conv._ConvNd)
    hooks = [
        m.register_forward_hook(lambda m, *_: ran.append(m))
        for m in model.modules()
        if isinstance(m, layers)
    ]
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    if not ran:
        raise ValueError("No convolution or linear layers to prune")
    before = count(model)
    try:
        tp.pruner.BasePruner(
            model,
            x,
            importance=tp.importance.GroupMagnitudeImportance(p=1),
            pruning_ratio=ratio,
            ignored_layers=[ran[-1], *(named[k] for k in keep)],
        ).step()
        check_outputs(model, d)
    except Exception as e:
        raise ValueError(
            f"Cannot prune {task}/{name}: {brief(e)}. Use --keep for layers whose width must not change"
        ) from e
    after = count(model)
    if after >= before:
        raise ValueError("Pruning removed no parameters")
    store(
        task,
        new,
        model,
        dict(source=name, ratio=ratio, keep=list(keep), before=before, after=after),
        "prune.json",
    )


def quantize(task, name, kind, count=128):
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_dynamic,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    path = ROOT / task / name
    src = path / "fp32.onnx"
    dst = path / (kind + ".onnx")
    if kind == "dynamic":
        quantize_dynamic(
            str(src),
            str(dst),
            op_types_to_quantize=["MatMul"],
            weight_type=QuantType.QInt8,
        )
        op = "MatMulInteger"
    else:
        d = Data(task, "train")
        idx = np.random.default_rng(447).permutation(len(d.x))[:count]
        batches = iter(np.array_split(idx, int(np.ceil(len(idx) / 8))))

        key = read(src.with_suffix(".json"))["inputs"][0]

        class Reader(CalibrationDataReader):
            def get_next(self):
                i = next(batches, None)
                return None if i is None else {key: d.prep(i)}

        pre = path / "pre.onnx"
        quant_pre_process(str(src), str(pre), skip_optimization=True)
        quantize_static(
            str(pre),
            str(dst),
            Reader(),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            op_types_to_quantize=["Conv", "Gemm", "MatMul"],
        )
        op = "QuantizeLinear"
    validate(task, dst)
    meta = read(dst.with_suffix(".json"))
    if not meta["ops"].get(op):
        dst.unlink()
        dst.with_suffix(".json").unlink()
        raise ValueError("No supported operators were quantized")
    if kind == "static":
        meta["calibration_train_indices"] = idx.tolist()
        write(dst.with_suffix(".json"), meta)
