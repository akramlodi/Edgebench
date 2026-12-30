"""Offline smoke fixture with two labels and a known decision boundary."""

import numpy as np

from edgebench.pack import register


def extra_metrics(y, p):
    return {"correct": int((y == p).sum())}


def create():
    import torch

    from edgebench.build import save

    x = np.random.default_rng(447).normal(size=(256, 4)).astype("f")
    y = (x[:, 0] > 0).astype(int)
    register(
        "tiny",
        x,
        y,
        {
            "train": np.arange(128),
            "val": np.arange(128, 192),
            "test": np.arange(192, 256),
        },
        [2],
        metrics="examples.tiny:extra_metrics",
    )
    net = torch.nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        net.weight.zero_()
        net.weight[:, 0] = torch.tensor([-1.0, 1.0])
    save("tiny", "linear", net)
