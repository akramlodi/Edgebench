"""Expand a TOML matrix, with an independent worker for each trial."""

import itertools
import json
import random
import subprocess
import sys
import tomllib
import uuid
from pathlib import Path

from .pack import ROOT, read, write

DEFAULT = dict(
    batch=1,
    threads=1,
    inter=1,
    mode="sequential",
    graph="enable_all",
    warmup=50,
    iterations=2000,
    seed=447,
    deadline=1.0,
    split="val",
)


def expand(file):
    doc = tomllib.loads(Path(file).read_text())
    trials = []
    for g in doc["group"]:
        for model, values in itertools.product(
            g["models"], itertools.product(*g.get("grid", {}).values())
        ):
            task, name, variant = model.split("/")
            c = (
                DEFAULT
                | doc.get("settings", {})
                | dict(zip(g.get("grid", {}), values))
                | dict(task=task, model=name, variant=variant)
            )
            if c["split"] != "val":
                raise ValueError("Use confirm for test")
            if (
                min(
                    c[k]
                    for k in ["batch", "threads", "inter", "iterations", "deadline"]
                )
                <= 0
            ):
                raise ValueError("Expected positive limits")
            trials.append(c)
    return trials


def execute(c, out, timeout=300):
    out.parent.mkdir(parents=True, exist_ok=True)
    args = [json.dumps(c), str(out)]
    cmd = [sys.executable, "-m", "edgebench.worker", *args]
    container = None
    if c.get("cpus"):
        container = "edgebench-" + uuid.uuid4().hex
        cmd = [
            "docker",
            "run",
            "--name",
            container,
            "--platform",
            "linux/arm64",
            "--network",
            "none",
            "--cpus",
            str(c["cpus"]),
            "--memory",
            f"{c['memory']}m",
            "--memory-swap",
            f"{c['memory']}m",
            "-v",
            f"{ROOT.resolve()}:/app/work",
            "edgebench:local",
            *args,
        ]
    out.unlink(missing_ok=True)
    try:
        subprocess.run(cmd, timeout=timeout, check=True, capture_output=True, text=True)
        if not out.exists():
            raise RuntimeError("Worker produced no result")
    except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
        msg = str(exc)
        if isinstance(exc, subprocess.CalledProcessError):
            msg = exc.stderr[-1200:] or msg
            if container and exc.returncode == 137:
                msg = "SIGKILL / possible OOM " + msg
        write(out, dict(config=c, error=msg))
        print(msg, file=sys.stderr)
    finally:
        if container:
            try:
                subprocess.run(
                    ["docker", "rm", "-f", container], capture_output=True, timeout=20
                )
            except (OSError, subprocess.TimeoutExpired):
                pass


def suite(trials, folder, reps):
    if folder.exists():
        raise ValueError(f"{folder} already exists, choose another run name")
    if not trials or reps < 1:
        raise ValueError("Empty experiment")
    write(folder / "plan.json", dict(trials=trials, reps=reps))
    for rep in range(reps):
        order = list(enumerate(trials))
        random.Random(447 + rep).shuffle(order)
        for i, c in order:
            print(
                f"{rep + 1}/{reps} #{i} {c['task']}/{c['model']}/{c['variant']}",
                flush=True,
            )
            execute(c, folder / f"{i}-{rep}.json")


def results(folder):
    plan = read(folder / "plan.json")
    for i, c in enumerate(plan["trials"]):
        paths = [folder / f"{i}-{r}.json" for r in range(plan["reps"])]
        if not all(p.exists() for p in paths):
            continue
        rows = list(map(read, paths))
        if any("error" in r or r["config"] != c for r in rows):
            continue
        first = rows[0]
        row = dict(id=i, **first)
        for k in ("rss", "misses", "p95", "p99", "pipeline95"):
            row[k] = max(r[k] for r in rows)
        for k in ("p50", "mean", "throughput", "load", "cold", "cpu", "pre", "post"):
            row[k] = sum(r[k] for r in rows) / len(rows)
        row["stable"] = all(
            r["stable"]
            and r["predictions"] == first["predictions"]
            and r["sha256"] == first["sha256"]
            for r in rows
        )
        row["p95_runs"] = [r["p95"] for r in rows]
        yield row
