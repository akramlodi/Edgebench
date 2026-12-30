import numpy as np
import pytest
import torch
from click.testing import CliRunner

from edgebench.cli import main
from edgebench.experiment import DEFAULT, execute, expand, results, suite
from edgebench.pack import Data, read, register
from edgebench.registry import parts
from edgebench.select import candidates, choose, frontier


def point(i, latency, f1, rss=80):
    return dict(id=i, p95=latency, f1=f1, accuracy=f1, rss=rss, size=1, stable=True)


def test_selection():
    rows = [
        point(1, 2, 0.9),
        point(2, 1, 0.85),
        point(3, 3, 0.89),
        point(4, 3, 0.85, 50),
    ]
    assert frontier(rows) == [rows[i] for i in (0, 1, 3)]
    assert choose(rows, {"p95": 0.1}) is None
    assert choose(rows, {"f1": 0.88})["winner"]["id"] == 1
    assert choose(rows, {}, "accuracy")["winner"]["id"] == 1
    rows[1]["stable"] = False
    assert choose(rows, {})["winner"]["id"] == 1


def test_pack(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    x = np.ones((6, 4))
    y = np.tile([[0, 1], [1, 0]], (3, 1))
    folds = dict(train=[0, 1], val=[2, 3], test=[4, 5])
    register("a", x, y, folds, [2, 2], 1, 2)
    d = Data("a")
    assert not d.prep([0]).any()
    assert d.scores(d.predict(np.array([[1, 0, 0, 1], [0, 1, 1, 0]])))["f1"] == 1
    with pytest.raises(ValueError):
        register("a", x, y, folds | {"test": [1, 2]}, [2, 2])
    with pytest.raises(ValueError):
        parts("../a", 2)


def test_failures(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "bad.toml"
    config.write_text('[settings]\nsplit="test"\n[[group]]\nmodels=["a/b/c"]')
    with pytest.raises(ValueError):
        expand(config)
    out = tmp_path / "fail.json"
    execute(
        DEFAULT | dict(task="missing", model="x", variant="fp32"), out, timeout=0.001
    )
    assert "timed out" in read(out)["error"]


def test_export_quantize_and_select(tmp_path, monkeypatch):
    import os
    from pathlib import Path

    from edgebench.build import export, import_graph
    from edgebench.optimize import quantize
    from examples.tiny import create

    monkeypatch.setenv("PYTHONPATH", os.getcwd())
    monkeypatch.chdir(tmp_path)
    create()
    export("tiny", "linear")
    base = Path("work/tiny/linear")
    import_graph("tiny", "imported", base / "fp32.onnx")
    assert read(base / "fp32.json")["errors"] == [0, 0]
    quantize("tiny", "linear", "dynamic")
    quantize("tiny", "linear", "static", 32)
    assert read(base / "dynamic.json")["ops"]["MatMulInteger"] == 1
    assert max(read(base / "static.json")["calibration_train_indices"]) < 128
    c = DEFAULT | dict(
        task="tiny", model="linear", variant="fp32", iterations=10, warmup=1
    )
    folder = Path("work/test-run")
    suite([c], folder, 2)
    r = list(results(folder))[0]
    assert r["stable"] and r["correct"] == 64 and r["p99"] >= r["p50"]
    assert not candidates(folder, "tiny", 8)
    runner = CliRunner()
    assert (
        runner.invoke(main, ["select", "test-run", "tiny", "--size", "0"]).exit_code
        == 1
    )
    assert runner.invoke(main, ["select", "test-run", "tiny"]).exit_code == 0
    decision = next(folder.glob("*.selection.json"))
    assert runner.invoke(main, ["confirm", str(decision)]).exit_code == 0
    assert runner.invoke(main, ["confirm", str(decision)]).exit_code == 1


def test_report_lists_failures():
    from edgebench.report import failures

    c = DEFAULT | dict(task="a", model="b", variant="fp32", cpus=1, memory=16)
    trials = [
        {"file": "0-0.json"},
        {"file": "1-0.json", "error": "OOM killed exit status 137"},
        {"file": "1-1.json", "error": "Traceback\nValueError: x|y"},
    ]
    plan = dict(trials=[c, c], reps=2)
    assert failures(plan, trials[:1]) == []
    (row,) = failures(plan, trials)[5:]
    assert row.startswith("| 1 | a b fp32 1c 16MiB | 2 of 2 | OOM killed")


class Unsupported(torch.nn.Module):
    def forward(self, x):
        return torch.linalg.svd(x, full_matrices=False)[0][:, :2]


def test_graph_errors_are_brief(tmp_path, monkeypatch):
    from edgebench.build import export, save
    from examples.tiny import create

    monkeypatch.chdir(tmp_path)
    create()
    save("tiny", "svd", Unsupported())
    export("tiny", "linear")
    register(
        "wide", np.ones((3, 5)), [0, 1, 0], dict(train=[0], val=[1], test=[2]), [2]
    )
    (tmp_path / "bad.onnx").write_text("garbage")
    (tmp_path / "empty.onnx").write_bytes(b"")
    for args, expected in [
        (["export", "tiny/svd"], "linalg_svd"),
        (["import-onnx", "tiny/bad", "bad.onnx"], "not a readable ONNX file"),
        (["import-onnx", "tiny/empty", "empty.onnx"], "Invalid or unsupported"),
        (["import-onnx", "wide/x", "work/tiny/linear/fp32.onnx"], "cannot run"),
    ]:
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 1 and isinstance(result.exception, SystemExit)
        errors = result.output[result.output.index("Error:") :].strip()
        assert expected in errors and len(errors.splitlines()) == 1
    assert not (tmp_path / "work/tiny/bad").exists()


def test_pruning():
    from torch import nn

    from edgebench.build import Pool
    from edgebench.optimize import compact

    teacher = nn.Sequential(
        nn.Sequential(
            nn.Conv1d(17, 32, 5),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 32, 3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
        ),
        Pool(),
        nn.Sequential(nn.Dropout(), nn.Linear(64, 14)),
    )
    small = compact(teacher, 12, True)
    assert small[0][3].weight.shape == (12, 12, 3)
    assert small[2][1].in_features == 24
