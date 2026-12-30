"""One fresh CPU process per repetition. No training dependencies for ORT."""

import hashlib
import json
import platform
import resource
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import psutil

from .pack import ROOT, Data, read, write

clock = time.perf_counter_ns
MIB = 2**20


def limits(c):
    base = Path("/sys/fs/cgroup")
    quota, period = map(int, (base / "cpu.max").read_text().split())
    memory = int((base / "memory.max").read_text())
    if (
        quota / period != c["cpus"]
        or memory != c["memory"] * MIB
        or platform.machine() != "aarch64"
    ):
        raise RuntimeError("Unverified ARM64 cgroup v2 limits")
    return dict(
        cpu_max=[quota, period],
        memory_max=memory,
        peak=int((base / "memory.peak").read_text()),
        cpu_stat=(base / "cpu.stat").read_text(),
        events=(base / "memory.events").read_text(),
    )


def runtime(c, path):
    if c["variant"] == "torch":
        import torch

        torch.set_num_threads(c["threads"])
        torch.set_num_interop_threads(c["inter"])
        torch.set_grad_enabled(False)
        start = clock()
        model = torch.load(path, map_location="cpu", weights_only=False).eval()
        return (
            lambda x: model(torch.from_numpy(x)).numpy(),
            torch.__version__,
            start,
            None,
        )
    import onnxruntime as ort

    opt = ort.SessionOptions()
    opt.intra_op_num_threads = c["threads"]
    opt.inter_op_num_threads = c["inter"]
    opt.execution_mode = getattr(ort.ExecutionMode, "ORT_" + c["mode"].upper())
    opt.graph_optimization_level = getattr(
        ort.GraphOptimizationLevel, "ORT_" + c["graph"].upper()
    )
    opt.enable_profiling = c.get("profile", False)
    opt.profile_file_prefix = str(ROOT / "trace")
    start = clock()
    s = ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])
    key = s.get_inputs()[0].name
    return lambda x: s.run(None, {key: x})[0], ort.__version__, start, s


def measure(c, out):
    task, name, variant = c["task"], c["model"], c["variant"]
    path = ROOT / task / name / (variant + (".pt" if variant == "torch" else ".onnx"))
    data = Data(task, c["split"])
    proc = psutil.Process()
    b = c["batch"]
    ids = np.arange(b) % len(data.x)
    x = data.prep(ids)
    base = proc.memory_info().rss
    run, version, start, session = runtime(c, path)
    ready = clock()
    first = data.predict(run(x))
    cold = clock()
    if c.get("profile"):
        for _ in range(10):
            run(x)
        trace = Path(session.end_profiling())
        kernels = Counter()
        for e in read(trace):
            a = e.get("args", {})
            if "provider" in a:
                kernels[a["provider"] + "/" + a["op_name"]] += e["dur"]
        return dict(trace=str(trace), kernel_us=kernels)
    for _ in range(c["warmup"]):
        run(x)
    rng = np.random.default_rng(c["seed"])
    order = rng.integers(len(data.x), size=(c["iterations"], b))
    samples = np.empty((len(order), 4))
    before = proc.cpu_times()
    begin = clock()
    for j, i in enumerate(order):
        t = clock()
        features = data.prep(i)
        u = clock()
        z = run(features)
        v = clock()
        data.predict(z)
        w = clock()
        samples[j] = (u - t, v - u, w - v, w - t)
    elapsed = (clock() - begin) / 1e9
    after = proc.cpu_times()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )
    samples /= 1e6
    latency = samples[:, 1]
    p50, p95, p99 = np.percentile(latency, [50, 95, 99])
    stable = all(np.array_equal(first, data.predict(run(x))) for _ in range(5))

    def evaluate(i):
        logits = run(data.prep(i))
        if not np.isfinite(logits).all():
            raise ValueError("Nonfinite output")
        return data.predict(logits)

    predictions = np.vstack(
        [evaluate(slice(i, i + b)) for i in range(0, len(data.x), b)]
    )
    np.savez_compressed(out.with_suffix(".npz"), ms=samples)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if variant != "torch" and read(path.with_suffix(".json"))["sha256"] != digest:
        raise ValueError("Graph differs from validated artifact")
    result = dict(
        config=c,
        env=dict(
            os=platform.platform(),
            arch=platform.machine(),
            cpu=platform.processor(),
            cores=psutil.cpu_count(),
            ram=psutil.virtual_memory().total,
            python=platform.python_version(),
            numpy=np.__version__,
            runtime=version,
            time=time.time(),
        ),
        size=path.stat().st_size / MIB,
        parameters=read(path.with_name("fp32.json"))["parameters"],
        sha256=digest,
        rss=peak / MIB,
        overhead=(peak - base) / MIB,
        baseline=base / MIB,
        load=(ready - start) / 1e6,
        cold=(cold - start) / 1e6,
        p50=p50,
        p95=p95,
        p99=p99,
        mean=latency.mean(),
        std=latency.std(),
        pre=samples[:, 0].mean(),
        post=samples[:, 2].mean(),
        pipeline95=np.percentile(samples[:, 3], 95),
        throughput=b * len(order) / elapsed,
        cpu=100 * (after.user + after.system - before.user - before.system) / elapsed,
        misses=float((latency > c["deadline"]).mean()),
        stable=stable,
        predictions=hashlib.sha256(predictions.tobytes()).hexdigest(),
        **data.scores(predictions),
    )
    if c.get("cpus"):
        result["cgroup"] = limits(c)
    return result


def main(c, out):
    jobs = []
    try:
        if c.get("cpus"):
            limits(c)
            for _ in range(c.get("busy", 0)):
                jobs.append(
                    subprocess.Popen([sys.executable, "-c", "while True: pass"])
                )
            if c.get("pressure"):
                jobs.append(
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-c",
                            f"import time; x=bytearray({int(c['pressure']) * MIB});print(1,flush=True);time.sleep(3600)",
                        ],
                        stdout=subprocess.PIPE,
                    )
                )
                if not jobs[-1].stdout.readline():
                    raise RuntimeError("Memory pressure failed")
        result = measure(c, out)
        if any(p.poll() is not None for p in jobs):
            raise RuntimeError("Pressure worker exited")
        write(out, result)
    finally:
        for p in jobs:
            p.terminate()
            p.wait()


if __name__ == "__main__":
    main(json.loads(sys.argv[1]), Path(sys.argv[2]))
