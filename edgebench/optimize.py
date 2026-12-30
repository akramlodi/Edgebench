"""Physical channel selection, paired training and operator-limited PTQ."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .build import device, load, save, seed, validate
from .pack import ROOT, Data, read, write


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


def train(
    mode, width=16, epochs=35, temp=3.0, alpha=0.5, random_seed=447, backend="cpu"
):
    seed(random_seed)
    if temp <= 0 or not 0 <= alpha <= 1 or epochs < 1:
        raise ValueError("Invalid training settings")
    dev = device() if backend == "auto" else backend
    teacher = load(ROOT / "fault/cnn")
    model = compact(teacher, width, mode == "tuned")
    if mode == "tuned":
        save("fault", "pruned", deepcopy(model))
    model.to(dev)
    d, v = Data("fault", "train"), Data("fault")
    x = torch.from_numpy(d.prep(slice(None))).to(dev)
    y = torch.tensor(d.y, device=dev)
    val = torch.from_numpy(v.prep(slice(None))).to(dev)
    with torch.no_grad():
        logits = teacher.to(dev)(x)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001 if mode == "tuned" else 0.003)
    history = []
    best = -1
    for epoch in range(epochs):
        model.train()
        for idx in torch.randperm(len(x)).split(64):
            a = model(x[idx]).split(d.widths, 1)
            b = logits[idx].split(d.widths, 1)
            loss = sum(F.cross_entropy(z, c) for z, c in zip(a, y[idx].T))
            if mode == "distilled":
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
        with torch.no_grad():
            score = v.scores(v.predict(model.eval()(val).cpu().numpy()))["f1"]
        history.append(score)
        if score > best:
            best = score
            save("fault", mode, deepcopy(model))
    write(
        ROOT / "fault" / mode / "train.json",
        dict(
            val_f1=history,
            seed=random_seed,
            temp=temp,
            alpha=alpha,
            width=width,
            device=dev,
        ),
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
