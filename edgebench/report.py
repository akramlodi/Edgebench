"""Publish separate task views with four-dimensional frontier membership."""

import numpy as np

from .experiment import results
from .pack import read, write
from .select import frontier


def label(c):
    fields = [c["model"], c["variant"]]
    if c["threads"] != 1:
        fields.append(f"{c['threads']}t")
    if c["batch"] != 1:
        fields.append(f"b{c['batch']}")
    if c["graph"] != "enable_all":
        fields.append(c["graph"].replace("enable_", ""))
    if c["mode"] != "sequential":
        fields.append(c["mode"])
    if "cpus" in c:
        fields.append(f"{c['cpus']}c {c['memory']}MiB")
        if c.get("busy"):
            fields.append("busy")
        if c.get("pressure"):
            fields.append(f"+{c['pressure']}MiB")
    return " ".join(fields)


COLORS = {
    "fp32": "#00799a",
    "static": "#e27531",
    "dynamic": "#b23869",
    "torch": "#5a58b5",
}
MARKS = {"fp32": "o", "static": "s", "dynamic": "^", "torch": "D"}
NAMES = {
    "fp32": "ONNX FP32",
    "static": "ONNX static INT8",
    "dynamic": "ONNX dynamic INT8",
    "torch": "PyTorch",
}


def plain(c, *free):
    """True when every runtime setting outside `free` has its default value."""
    base = dict(
        batch=1, threads=1, inter=1, mode="sequential", graph="enable_all"
    ) | dict(busy=0, pressure=0)
    return all(c.get(k, v) == v for k, v in base.items() if k not in free)


def spread(r):
    """Distance from mean P50 to the fastest and slowest repetition."""
    runs = r["p50_runs"]
    return [[max(0, r["p50"] - min(runs))], [max(0, max(runs) - r["p50"])]]


def by_model(rows):
    """One entry per model and precision, from the tightest resource budget."""
    found = {}
    for r in sorted(rows, key=lambda r: [r["config"].get(k, 0) for k in BUDGET]):
        c = r["config"]
        if plain(c):
            found.setdefault(c["model"], {}).setdefault(c["variant"], r)
    return found


BUDGET = ("cpus", "memory")


def thread_series(rows):
    """Lines of P50 against threads. Container quotas must match the threads."""
    series = {}
    for r in rows:
        c = r["config"]
        if plain(c, "threads") and c.get("cpus", c["threads"]) == c["threads"]:
            series.setdefault((c["model"], c["variant"]), {}).setdefault(
                c["threads"], r
            )
    return {k: v for k, v in series.items() if len(v) > 1}


def budget_series(rows):
    """P50 for each model and precision measured under several resource budgets."""
    series = {}
    for r in rows:
        c = r["config"]
        if "cpus" in c and plain(c):
            series.setdefault((c["model"], c["variant"]), {}).setdefault(
                (c["cpus"], c["memory"]), r
            )
    return {k: v for k, v in series.items() if len(v) > 1}


def comparisons(folder, dest, task, rows):
    """Draw only the panels this run has data for. Return whether any exist."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models, threads, budgets = by_model(rows), thread_series(rows), budget_series(rows)
    variants = [
        v for v in COLORS if v != "torch" and any(v in m for m in models.values())
    ]
    style = dict(capsize=4, elinewidth=1.2, markersize=8, mec="white")
    used = {v for m in models.values() for v in m if v != "torch"}
    used |= {v for s in (threads, budgets) for _, v in s}

    def ink(v):
        return dict(color=COLORS[v], marker=MARKS[v])

    def heading(series, title):
        """Name the model in the title, or beside each series when there are several."""
        names = sorted({m for m, _ in series})
        return f"{title}: {names[0]}" if len(names) == 1 else title

    def name_series(ax, series, model, x, y):
        if len({m for m, _ in series}) > 1:
            ax.annotate(
                model, (x, y), xytext=(8, 6), textcoords="offset points", fontsize=9
            )

    def grouped(ax, metric, title, xlabel, form, factor=1):
        height = 0.34
        for i, m in enumerate(models.values()):
            present = [v for v in variants if v in m]
            for k, v in enumerate(present):
                value = m[v][metric] * factor
                y = i + (k - (len(present) - 1) / 2) * height
                ax.barh(y, value, height * 0.88, color=COLORS[v])
                ax.annotate(
                    form(value),
                    (value, y),
                    xytext=(4, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=9,
                )
        ax.set_yticks(range(len(models)), list(models))
        ax.set_ylim(len(models) - 0.4, -0.6)
        ax.set(title=title, xlabel=xlabel)
        ax.margins(x=0.18)
        ax.grid(axis="y", visible=False)

    def latency(ax):
        grouped(
            ax,
            "p50",
            "Latency by model and precision",
            "Mean P50 (ms)",
            "{:.3g}".format,
        )

    def quality(ax):
        grouped(
            ax,
            "f1",
            "Quality by model and precision",
            "Validation macro F1 (%)",
            "{:.1f}".format,
            100,
        )

    def scaling(ax):
        for (model, v), points in threads.items():
            xs = sorted(points)
            ax.plot(xs, [points[n]["p50"] for n in xs], lw=2, color=COLORS[v])
            for n in xs:
                ax.errorbar(n, points[n]["p50"], spread(points[n]), **style, **ink(v))
            name_series(ax, threads, model, xs[-1], points[xs[-1]]["p50"])
        ax.set_xticks(sorted({n for p in threads.values() for n in p}))
        ax.set(
            title=heading(threads, "Thread scaling"),
            xlabel="Intra-op threads",
            ylabel="P50 (ms)",
        )

    def sensitivity(ax):
        ticks = sorted({b for p in budgets.values() for b in p})
        for (model, v), points in budgets.items():
            for b, r in points.items():
                ax.errorbar(ticks.index(b), r["p50"], spread(r), **style, **ink(v))
            last = max(points)
            name_series(ax, budgets, model, ticks.index(last), points[last]["p50"])
        ax.set_xticks(range(len(ticks)), [f"{c}\n{m}" for c, m in ticks])
        ax.set_xlim(-0.5, len(ticks) - 0.5)
        ax.set(
            title=heading(budgets, "Resource budgets"),
            xlabel="CPU quota (top) and memory cap in MiB (bottom)",
            ylabel="P50 (ms)",
        )

    panels = [quality, latency] if len(models) > 1 or len(variants) > 1 else []
    panels += [scaling] if threads else []
    panels += [sensitivity] if budgets else []
    if not panels:
        return False
    fig, axs = plt.subplots(
        1,
        len(panels),
        figsize=(5 * len(panels), max(4, 1.8 + 0.7 * len(models))),
        layout="constrained",
        squeeze=False,
    )
    fig.suptitle(f"{task}  /  {folder.name}     •     comparisons", fontsize=16)
    for ax, draw in zip(axs.flat, panels):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.18)
        ax.set_axisbelow(True)
        draw(ax)
        if draw in (scaling, sensitivity):
            ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    keys = [
        plt.Line2D([], [], ls="", ms=9, label=NAMES[v], **ink(v))
        for v in COLORS
        if v in used
    ]
    fig.legend(handles=keys, loc="outside lower center", ncols=4, frameon=False)
    fig.savefig(dest / f"{task}-comparisons.png", dpi=140)
    plt.close(fig)
    return True


def timing_table(group):
    lines = [
        "",
        "### Startup, pipeline and CPU",
        "",
        "Repetition means, except worst pipeline P95 and worst memory overhead. Load and cold start exclude process launch and library imports. Cold start is the time through the first prediction.",
        "",
        "| ID | Configuration | Parameters | Load ms | Cold start ms | Preprocess ms | Model mean ± SD ms | Postprocess ms | Pipeline P95 ms | CPU % | Overhead MiB |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in group:
        lines.append(
            f"| {r['id']} | {label(r['config'])} | {r['parameters']:,} | {r['load']:.2f} | {r['cold']:.2f} | {r['pre']:.4f} | {r['mean']:.4f} ± {r['std']:.4f} | {r['post']:.4f} | {r['pipeline95']:.4f} | {r['cpu']:.0f} | {r['overhead']:.1f} |"
        )
    return lines


def charts(folder, dest, task, rows, front, reps):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = COLORS
    fig, axs = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    fig.suptitle(f"{task}  /  {folder.name}     •     validation", fontsize=18)
    for ax in axs.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.18)
        ax.set_axisbelow(True)
    for r in rows:
        c = r["config"]
        col = colors.get(c["variant"], "gray")
        for ax, k, xlabel in zip(
            axs[0], ["p95", "size"], ["Worst P95 (ms)", "Artifact (MiB)"]
        ):
            ax.scatter(
                r[k],
                r["accuracy"] * 100,
                color=col,
                s=70,
                marker="D" if r["id"] in front else "o",
                edgecolors="white",
                linewidths=0.5,
            )
            ax.set(xlabel=xlabel, ylabel="Accuracy (%)", xscale="log")
        axs[1, 0].bar(str(r["id"]), r["rss"], color=col)
    axs[1, 0].set(xlabel="Configuration ID", ylabel="Peak RSS (MiB)")
    ax = axs[1, 1]
    if "cpus" in rows[0]["config"]:
        for r in rows:
            ax.bar(
                str(r["id"]),
                100 * r["misses"],
                color=colors.get(r["config"]["variant"], "gray"),
            )
        ax.set(xlabel="Configuration ID", ylabel="Worst deadline misses (%)")
    else:
        for r in rows:
            i = r["id"]
            c = r["config"]
            if (
                c["batch"] != 1
                or c["threads"] != 1
                or c["mode"] != "sequential"
                or c["graph"] != "enable_all"
                or c["model"] in ("scratch", "distilled", "pruned")
            ):
                continue
            a = np.concatenate(
                [np.load(folder / f"{i}-{j}.npz")["ms"][:, 1] for j in range(reps)]
            )
            q = np.linspace(0, 0.999, 500)
            ax.plot(np.quantile(a, q), 1 - q, label=f"{i} {label(c)}", lw=1.6)
        if ax.lines:
            ax.legend(fontsize=8)
            ax.set(xscale="log", yscale="log")
        ax.set(xlabel="Inference time (ms)", ylabel="Fraction exceeding time")
    fig.savefig(dest / f"{task}.png", dpi=140)
    plt.close(fig)


def failures(plan, trials):
    """List every configuration with a failed repetition and its first error."""
    errors = {}
    for t in trials:
        if "error" in t:
            errors.setdefault(int(t["file"].split("-")[0]), []).append(t["error"])
    if not errors:
        return []
    lines = [
        "",
        "## Failed configurations",
        "",
        "| ID | Configuration | Failed repetitions | First error |",
        "|---:|:---|---:|:---|",
    ]
    for i, found in sorted(errors.items()):
        c = plan["trials"][i]
        # The last stderr line names the exception in a Python traceback.
        cause = (found[0].strip().splitlines() or ["unknown"])[-1].replace("|", "/")
        lines.append(
            f"| {i} | {c['task']} {label(c)} | {len(found)} of {plan['reps']} | {cause[:160]} |"
        )
    return lines


def generate(folder, dest):
    plan = read(folder / "plan.json")
    rows = list(results(folder))
    if not rows:
        raise ValueError("No completed configurations")
    if len({r["env"]["os"] for r in rows}) != 1:
        raise ValueError("Report each OS separately")
    write(dest / "summary.json", rows)
    trials = []
    for path in sorted(folder.glob("[0-9]*-[0-9]*.json")):
        trials.append({"file": path.name, **read(path)})
    write(dest / "trials.json", trials)
    lines = [
        f"# {folder.name} measurements",
        "",
        f"{rows[0]['env']['os']} · {plan['reps']} repetitions · {len(rows)} of {len(plan['trials'])} configurations complete.",
        "",
        "The table uses worst repetition P95, P99, peak RSS and deadline miss rate. P50 and throughput are repetition means. IDs match [summary](summary.json) and [individual trials](trials.json).",
        "",
        "Teal represents ORT FP32, orange static QDQ, magenta dynamic and purple PyTorch. Diamonds mark non-dominated stable batch-one candidates within each resource and pressure setting. Overlapping points share coordinates on these projections.",
    ]
    for task in sorted({r["config"]["task"] for r in rows}):
        group = [r for r in rows if r["config"]["task"] == task]
        strata = {}
        for r in group:
            c = r["config"]
            if c["batch"] == 1 and r["stable"]:
                strata.setdefault(
                    tuple(
                        c.get(k, 0)
                        for k in ("cpus", "memory", "busy", "pressure", "deadline")
                    ),
                    [],
                ).append(r)
        front = [r["id"] for subset in strata.values() for r in frontier(subset)]
        charts(folder, dest, task, group, front, plan["reps"])
        compared = comparisons(folder, dest, task, group)
        lines += [
            "",
            f"## {task}",
            "",
            f"![Trade-offs]({task}.png)",
            "",
            *(
                [
                    f"![Comparisons]({task}-comparisons.png)",
                    "",
                    "Latency markers and bars show mean P50. Whiskers span the fastest and slowest repetition.",
                    "",
                ]
                if compared
                else []
            ),
            f"Frontier IDs {sorted(front)}",
            "",
            "| ID | Configuration | Accuracy | Macro F1 | MiB | RSS MiB | P50 ms | P95 ms | P99 ms | Samples/s | Miss % |",
            "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in group:
            lines.append(
                f"| {r['id']} | {label(r['config'])} | {r['accuracy']:.4f} | {r['f1']:.4f} | {r['size']:.5f} | {r['rss']:.1f} | {r['p50']:.5f} | {r['p95']:.5f} | {r['p99']:.5f} | {r['throughput']:.0f} | {100 * r['misses']:.3f} |"
            )
        lines += timing_table(group)
    lines += failures(plan, trials)
    (dest / "README.md").write_text("\n".join(lines) + "\n")
