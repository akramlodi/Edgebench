"""Conservative feasibility using worst repetition tails and resource peaks."""

from .experiment import results


def frontier(rows):
    def vector(r):
        return (-r["accuracy"], r["p95"], r["rss"], r["size"])

    def dominates(a, b):
        return a != b and all(x <= y for x, y in zip(a, b))

    return [r for r in rows if not any(dominates(vector(s), vector(r)) for s in rows)]


def choose(rows, limits, objective="p95"):
    def acceptable(r):
        return r["stable"] and all(
            r[k] >= v if k in ("accuracy", "f1") else r[k] <= v
            for k, v in limits.items()
        )

    eligible = list(filter(acceptable, rows))
    if not eligible:
        return None
    sign = -1 if objective in ("f1", "accuracy", "throughput") else 1
    best = min(
        eligible,
        key=lambda r: (sign * r[objective], -r["f1"], r["p95"], r["rss"], r["size"]),
    )
    return dict(
        winner=best,
        limits=limits,
        objective=objective,
        eligible=len(eligible),
        pareto=[r["id"] for r in frontier(eligible)],
        reason=f"Best {objective} among {len(eligible)} stable feasible configurations, ties favor F1 then P95, RSS and size",
    )


def candidates(folder, task, batch, cpus=None, memory=None, busy=0, pressure=0):
    selected = []
    for r in results(folder):
        c = r["config"]
        if (
            c["task"],
            c["batch"],
            c.get("cpus"),
            c.get("memory"),
            c.get("busy", 0),
            c.get("pressure", 0),
        ) == (task, batch, cpus, memory, busy, pressure) and c["split"] == "val":
            selected.append(r)
    if len({(r["env"]["os"], r["config"]["deadline"]) for r in selected}) > 1:
        raise ValueError("Mixed environments or deadlines")
    return selected
