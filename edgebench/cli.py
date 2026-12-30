"""Thin command adapters. Keep heavy imports lazy."""

import hashlib
import json
from pathlib import Path

import click

from .experiment import DEFAULT, execute, expand, results, suite
from .pack import ROOT, read, write
from .registry import parts, resolve
from .select import candidates, choose


class Commands(click.Group):
    def invoke(self, ctx):
        try:
            return super().invoke(ctx)
        except (
            OSError,
            RuntimeError,
            ValueError,
            KeyError,
            ImportError,
            AssertionError,
        ) as e:
            raise click.ClickException(str(e)) from e


@click.group(cls=Commands)
def main():
    """Optimize and benchmark classification workloads locally."""


@main.command()
@click.argument("source", type=click.Path(exists=True, path_type=Path))
def faultsense(source):
    """Import trusted local FaultSense CNN and GRU bundles."""
    from .build import faultsense

    faultsense(source)


@main.command()
def digits():
    """Fit a linear probe on frozen ResNet-18 features."""
    from .build import digits

    digits()


@main.command()
@click.argument("name")
@click.option("--opset", default=17, show_default=True)
def export(name, opset):
    """Validate and export TASK/MODEL to ONNX."""
    from .build import export, seed

    seed()
    export(*parts(name, 2), opset)


@main.command()
@click.argument("name")
@click.argument("kind", type=click.Choice(["static", "dynamic"]))
@click.option("--count", default=128, type=click.IntRange(1))
def quantize(name, kind, count):
    """Apply train-calibrated QDQ or dynamic MatMul to TASK/MODEL."""
    from .optimize import quantize

    quantize(*parts(name, 2), kind, count)


@main.command()
@click.argument("mode", type=click.Choice(["scratch", "distilled", "tuned"]))
@click.option("--width", default=16)
@click.option("--epochs", default=35)
@click.option("--temp", default=3.0)
@click.option("--alpha", default=0.5)
@click.option("--seed", default=447)
@click.option("--device", type=click.Choice(["auto", "cpu"]), default="cpu")
def train(mode, width, epochs, temp, alpha, seed, device):
    """Train a FaultSense student. Tuned saves both pruned and fine-tuned models."""
    from .optimize import train

    train(mode, width, epochs, temp, alpha, seed, device)


@main.command()
@click.argument("name")
def inspect(name):
    """Read graph coverage and metadata for TASK/MODEL/VARIANT."""
    click.echo((ROOT / name).with_suffix(".json").read_text())


@main.command()
@click.argument("config", type=click.Path(exists=True))
@click.argument("run")
@click.option("--reps", default=3, show_default=True)
def benchmark(config, run, reps):
    """Run native or Docker trials from CONFIG into work/RUN."""
    parts(run)
    suite(expand(config), ROOT / run, reps)
    rows = list(results(ROOT / run))
    count = len(read(ROOT / run / "plan.json")["trials"])
    if len(rows) != count:
        raise click.ClickException(
            f"{count - len(rows)} configurations failed. See work/{run} for diagnostics."
        )


@main.command()
@click.argument("name")
@click.option("--graph", default="enable_all")
def profile(name, graph):
    """Collect an ORT trace for TASK/MODEL/VARIANT outside timing runs."""
    task, model, variant = parts(name, 3)
    if variant == "torch":
        raise click.BadParameter("Select an ONNX variant")
    out = ROOT / name
    dst = out.with_suffix("." + graph + ".profile.json")
    execute(
        DEFAULT
        | dict(task=task, model=model, variant=variant, profile=True, graph=graph),
        dst,
    )
    click.echo(dst.read_text())
    if "error" in read(dst):
        raise click.ClickException("Profiling failed")


@main.command()
@click.argument("run")
def compare(run):
    """List complete configurations and worst P95, peak MiB and mean F1."""
    for r in results(ROOT / run):
        c = r["config"]
        click.echo(
            f"{r['id']:3} {c['task']}/{c['model']}/{c['variant']} batch={c['batch']} threads={c['threads']} {r['p95']:.5f} ms {r['rss']:.1f} MiB F1={r['f1']:.4f} stable={r['stable']}"
        )


@main.command()
@click.argument("run")
@click.argument("task")
@click.option("--batch", default=1)
@click.option("--cpus", type=int)
@click.option("--memory", type=int)
@click.option("--busy", default=0)
@click.option("--pressure", default=0)
@click.option("--p95", type=float)
@click.option("--rss", type=float)
@click.option("--size", type=float)
@click.option("--misses", type=float)
@click.option("--f1", type=float)
@click.option("--accuracy", type=float)
@click.option(
    "--objective",
    type=click.Choice(["f1", "accuracy", "throughput", "rss", "size", "p95", "misses"]),
    default="p95",
)
def select(run, task, batch, cpus, memory, busy, pressure, objective, **limits):
    """Filter validation results using ms, MiB and fractions. Save the decision."""
    folder = ROOT / run
    rows = candidates(folder, task, batch, cpus, memory, busy, pressure)
    decision = choose(
        rows, {k: v for k, v in limits.items() if v is not None}, objective
    )
    if decision is None:
        raise click.ClickException(
            "No stable configuration satisfies these requirements"
        )
    dst = folder / f"{task}-{decision['winner']['id']}.selection.json"
    write(dst, decision)
    click.echo(dst)
    click.echo(json.dumps(decision, indent=2))


@main.command()
@click.argument("decision", type=click.Path(exists=True, path_type=Path))
def confirm(decision):
    """Run a frozen selection on test once and check its artifact digest."""
    r = read(decision)["winner"]
    c = r["config"]
    path = (
        ROOT
        / c["task"]
        / c["model"]
        / (c["variant"] + (".pt" if c["variant"] == "torch" else ".onnx"))
    )
    if hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]:
        raise click.ClickException("Model changed")
    folder = decision.parent / (decision.stem + ".test")
    suite([c | dict(split="test")], folder, 1)
    click.echo((folder / "0-0.json").read_text())
    if not list(results(folder)):
        raise click.ClickException("Confirmation failed")


@main.command()
@click.argument("run")
@click.argument("dest", type=click.Path(path_type=Path))
def report(run, dest):
    """Generate Markdown, figures and JSON for a run."""
    from .report import generate

    generate(ROOT / run, dest)


@main.command()
@click.argument("factory")
def register(factory):
    """Execute a trusted MODULE:FUNCTION that builds workload packs."""
    resolve(factory)()


@main.command("import-onnx")
@click.argument("name")
@click.argument("source", type=click.Path(exists=True, path_type=Path))
def import_onnx(name, source):
    """Validate a self-contained FP32 graph for an existing TASK/MODEL."""
    from .build import import_graph

    import_graph(*parts(name, 2), source)
