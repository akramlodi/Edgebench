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


def charts(folder, dest, task, rows, front, reps):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {
        "torch": "#5e619a",
        "fp32": "#166d84",
        "static": "#e27531",
        "dynamic": "#b23869",
    }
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
        lines += [
            "",
            f"## {task}",
            "",
            f"![Trade-offs]({task}.png)",
            "",
            f"Frontier IDs {sorted(front)}",
            "",
            "| ID | Configuration | Accuracy | Macro F1 | MiB | RSS MiB | P50 ms | P95 ms | P99 ms | Samples/s | Miss % |",
            "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in group:
            lines.append(
                f"| {r['id']} | {label(r['config'])} | {r['accuracy']:.4f} | {r['f1']:.4f} | {r['size']:.5f} | {r['rss']:.1f} | {r['p50']:.5f} | {r['p95']:.5f} | {r['p99']:.5f} | {r['throughput']:.0f} | {100 * r['misses']:.3f} |"
            )
    lines += failures(plan, trials)
    (dest / "README.md").write_text("\n".join(lines) + "\n")
