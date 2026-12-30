"""Portable datasets shared by every backend. Keep torch out of runtime imports."""

import json
from pathlib import Path

import numpy as np

from .registry import parts, resolve

ROOT = Path("work")


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def read(path):
    return json.loads(path.read_text())


def register(task, x, y, folds, widths, mean=0, scale=1, **metadata):
    parts(task)
    base = ROOT / task
    x = np.asarray(x, dtype="f")
    if not np.issubdtype(np.asarray(y).dtype, np.integer):
        raise ValueError("Use integer labels")
    if not np.isfinite(mean).all() or not np.isfinite(scale).all():
        raise ValueError("Nonfinite normalization")
    y = np.asarray(y, dtype=int).reshape(len(x), -1)
    if sorted(np.concatenate(list(folds.values())).tolist()) != list(
        range(len(x))
    ) or set(folds) != {"train", "val", "test"}:
        raise ValueError("Expected disjoint complete train/val/test indices")
    if (
        y.shape[1] != len(widths)
        or (y < 0).any()
        or (y >= widths).any()
        or not np.isfinite(x).all()
        or np.any(np.asarray(scale) <= 0)
    ):
        raise ValueError("Invalid features, targets or scale")
    for k, idx in folds.items():
        if not len(idx):
            raise ValueError("Empty split")
        folder = base / k
        folder.mkdir(parents=True, exist_ok=True)
        for name, arr in dict(x=x[idx], y=y[idx], ids=idx).items():
            np.save(folder / name, arr)
    write(
        base / "task.json",
        dict(
            shape=x.shape[1:],
            widths=widths,
            mean=np.asarray(mean).tolist(),
            scale=np.asarray(scale).tolist(),
            **metadata,
        ),
    )


class Data:
    def __init__(self, task, split="val"):
        path = ROOT / task
        self.meta = read(path / "task.json")
        self.transform = (
            resolve(self.meta["transform"]) if "transform" in self.meta else None
        )
        self.metrics = resolve(self.meta["metrics"]) if "metrics" in self.meta else None
        self.widths = self.meta["widths"]
        self.mean, self.scale = [
            np.asarray(self.meta[k], dtype="f") for k in ("mean", "scale")
        ]
        self.x, self.y = [
            np.load(path / split / (k + ".npy"), mmap_mode="r") for k in ("x", "y")
        ]

    def prep(self, idx):
        if self.transform:
            return np.ascontiguousarray(self.transform(self.x[idx]), dtype="f")
        return np.ascontiguousarray((self.x[idx] - self.mean) / self.scale)

    def predict(self, z):
        return np.column_stack(
            [a.argmax(1) for a in np.split(z, np.cumsum(self.widths)[:-1], axis=1)]
        )

    def scores(self, p):
        heads = []
        for y, a, n in zip(self.y.T, p.T, self.widths, strict=True):
            cm = np.bincount(n * y + a, minlength=n * n).reshape(n, n)
            heads.append(
                float((2 * cm.diagonal() / np.maximum(1, cm.sum(0) + cm.sum(1))).mean())
            )
        extra = self.metrics(self.y, p) if self.metrics else {}
        return dict(
            extra,
            accuracy=float((p == self.y).mean()),
            f1=float(np.mean(heads)),
            head_f1=heads,
        )
