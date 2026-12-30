import hashlib
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from google.protobuf.message import DecodeError
from torch import nn

from .pack import ROOT, Data, read, register, write


def seed(s=447):
    torch.manual_seed(s)
    np.random.seed(s)
    torch.set_num_threads(2)


def device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def save(task, name, model):
    path = ROOT / task / name
    path.mkdir(parents=True, exist_ok=True)
    torch.save(model.cpu().eval(), path / "torch.pt")


def faultsense(source):
    import joblib

    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source.resolve()))
    from faultsense import data, models
    from faultsense.features import aligned

    data.DATA = source / "data"
    raw, y, folds = data.load()
    for name in ["cnn", "gru"]:
        bundle = joblib.load(source / "artifacts" / (name + ".joblib"))
        if name == "cnn":
            mean, scale = bundle.mean, bundle.scale
            register(
                "fault",
                aligned(raw),
                y,
                folds,
                models.WIDTHS,
                mean,
                scale,
                heads=list(data.LEVELS),
            )
        else:
            np.testing.assert_array_equal(mean, bundle.mean)
            np.testing.assert_array_equal(scale, bundle.scale)
        save(
            "fault",
            name,
            nn.Sequential(
                bundle.model.encoder
                if name == "cnn"
                else Sequence(bundle.model.encoder),
                Pool(),
                bundle.model.head,
            ),
        )


class Sequence(nn.Module):
    def __init__(self, gru):
        super().__init__()
        self.gru = gru

    def forward(self, x):
        return self.gru(x.transpose(1, 2))[0].transpose(1, 2)


class Pool(nn.Module):
    def forward(self, x):
        return torch.cat((x.mean(2), x.amax(2)), 1)


def digits():
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    from torchvision.models import resnet18

    os.environ.setdefault("TORCH_HOME", str(ROOT.resolve() / "cache"))
    seed()
    x, y = load_digits(return_X_y=True)
    train, held = train_test_split(
        np.arange(len(y)), test_size=0.3, stratify=y, random_state=447
    )
    val, test = train_test_split(
        held, test_size=0.5, stratify=y[held], random_state=447
    )
    x = nn.functional.interpolate(
        torch.tensor(x, dtype=torch.float32).view(-1, 1, 8, 8) / 16,
        size=64,
        mode="bilinear",
        align_corners=False,
    )
    register(
        "digits",
        x.numpy(),
        y,
        dict(train=train, val=val, test=test),
        [10],
        np.array([0.485, 0.456, 0.406])[:, None, None],
        np.array([0.229, 0.224, 0.225])[:, None, None],
    )
    d = Data("digits", "train")
    dev = device()
    net = resnet18(weights="DEFAULT").eval().to(dev)
    net.fc = nn.Identity()
    with torch.no_grad():
        features = torch.cat(
            [
                net(torch.from_numpy(d.prep(i)).to(dev)).cpu()
                for i in np.array_split(np.arange(len(train)), 40)
            ]
        )
    net.cpu()
    head = nn.Linear(512, 10)
    opt = torch.optim.AdamW(head.parameters(), lr=0.01)
    labels = torch.tensor(d.y[:, 0])
    for _ in range(150):
        opt.zero_grad()
        nn.functional.cross_entropy(head(features), labels).backward()
        opt.step()
    net.fc = head
    save("digits", "resnet18", net)
    write(ROOT / "digits/resnet18/train.json", dict(device=dev, epochs=150, seed=447))


def load(path):
    return torch.load(path / "torch.pt", map_location="cpu", weights_only=False).eval()


def brief(e):
    """First line only. Exporter and runtime errors can append whole graphs."""
    return (str(e).strip() or type(e).__name__).splitlines()[0]


def validate(task, path, model=None, atol=1e-4):
    d = Data(task)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    # ONNX and ORT raise direct Exception subclasses, so narrower types miss them.
    try:
        g = onnx.load(path)
        onnx.checker.check_model(g, full_check=True)
        s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    except Exception as e:
        raise ValueError(f"Invalid or unsupported ONNX graph: {brief(e)}") from e
    (inp,) = s.get_inputs()
    (out,) = s.get_outputs()
    if (
        inp.type != "tensor(float)"
        or out.type != "tensor(float)"
        or isinstance(inp.shape[0], int)
    ):
        raise ValueError("Expected dynamic batch and float32 input/output")
    errors = []
    with torch.no_grad():
        for n in (1, min(32, len(d.x))):
            x = d.prep(slice(0, n))
            try:
                z = s.run(None, {inp.name: x})[0]
            except Exception as e:
                raise ValueError(
                    f"Graph cannot run {task} inputs shaped {x.shape}: {brief(e)}"
                ) from e
            if z.shape != (n, sum(d.widths)) or not np.isfinite(z).all():
                raise ValueError("Invalid logits")
            if model is not None:
                ref = model(torch.from_numpy(x)).numpy()
                errors.append(float(abs(ref - z).max()))
                if not np.allclose(ref, z, atol=atol, rtol=1e-5):
                    raise ValueError(
                        f"PyTorch and ONNX logits differ by up to {errors[-1]:.2g}, above the tolerance {atol:g}. "
                        f"The largest logit is {abs(ref).max():.3g}. Raise --atol only if this is float32 rounding"
                    )
    write(
        path.with_suffix(".json"),
        dict(
            inputs=[inp.name, inp.type, inp.shape],
            output=[out.name, out.type, out.shape],
            ops=Counter(n.op_type for n in g.graph.node),
            parameters=sum(p.numel() for p in model.parameters())
            if model is not None
            else sum(int(np.prod(t.dims)) for t in g.graph.initializer)
            if path.stem == "fp32"
            else read(path.with_name("fp32.json"))["parameters"],
            errors=errors,
            atol=atol if errors else None,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        ),
    )


def export(task, name, opset=17, atol=1e-4):
    path = ROOT / task / name
    model = load(path)
    x = torch.from_numpy(Data(task).prep(slice(0, 1)))
    dst = path / "fp32.onnx"
    try:
        torch.onnx.export(
            model,
            x,
            str(dst),
            opset_version=opset,
            dynamo=False,
            input_names=["x"],
            output_names=["logits"],
            dynamic_axes={k: {0: "batch"} for k in ["x", "logits"]},
        )
    except torch.onnx.OnnxExporterError as e:
        raise ValueError(f"Cannot export {task}/{name}: {brief(e)}") from e
    validate(task, dst, model, atol)


def import_graph(task, name, source):
    """Only single-file models are supported so size accounting stays meaningful."""
    import shutil
    from tempfile import TemporaryDirectory

    try:
        graph = onnx.load(source, load_external_data=False)
    except DecodeError as e:
        raise ValueError(f"{source} is not a readable ONNX file") from e
    if any(
        t.data_location == onnx.TensorProto.EXTERNAL for t in graph.graph.initializer
    ):
        raise ValueError("External weights are unsupported")
    dest = ROOT / task / name
    if dest.exists():
        raise ValueError("Choose a new model name")
    with TemporaryDirectory() as temp:
        path = Path(temp) / "fp32.onnx"
        shutil.copyfile(source, path)
        validate(task, path)
        shutil.copytree(temp, dest)
