"""Lot 82: paired CPU timings, raw output checks and reproducible receipts.

Linux only. Run children in isolated processes with identical CPU affinity.
No compilation, data generation, model initialization or oracle in timings.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time

import cpu_external_neural as neural

CASES = (
    ("gemm-small", "gemm", [64, 128, 64], ("nimml", "numpy", "torch")),
    ("gemm-large", "gemm", [512, 512, 512], ("nimml", "numpy", "torch")),
    ("knn-small", "knn", [1024, 64, 16, 5], ("nimml", "sklearn")),
    ("knn-large", "knn", [4096, 128, 32, 5], ("nimml", "sklearn")),
    ("mlp-small", "mlp", [32, 64, 64, 16], ("nimml", "torch")),
    ("mlp-large", "mlp", [64, 256, 256, 64], ("nimml", "torch")),
    ("cnn-small", "cnn", [2, 3, 8, 4, 12, 12], ("nimml", "torch")),
    ("cnn-large", "cnn", [4, 8, 16, 8, 24, 24], ("nimml", "torch")),
    ("lm-prefill-small", "lm-prefill", [32, 8, 32, 4, 2, 64, 128, 1], ("nimml", "torch")),
    ("lm-prefill-large", "lm-prefill", [128, 8, 64, 4, 2, 128, 256, 2], ("nimml", "torch")),
    ("lm-decode-small", "lm-decode", [32, 8, 32, 4, 2, 64, 128, 1], ("nimml", "torch")),
    ("lm-decode-large", "lm-decode", [128, 8, 64, 4, 2, 128, 256, 2], ("nimml", "torch")),
)
TOLERANCES = {"gemm": (5e-5, 3e-5), "knn": (2e-6, 2e-6),
              "mlp": (2e-5, 2e-4), "cnn": (3e-5, 3e-4),
              "lm-prefill": (8e-5, 2e-4), "lm-decode": (8e-5, 2e-4)}
ROOT = Path(__file__).resolve().parents[1]


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def peak_rss():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1])
    raise RuntimeError("VmHWM unavailable")


def shapes(cfg):
    d = cfg["dims"]
    if cfg["task"] == "gemm":
        m, k, n = d
        return {"a": (m, k), "b": (k, n)}
    if cfg["task"] == "knn":
        nt, nq, width, _ = d
        return {"x": (nt, width), "y": (nt, 1), "q": (nq, width)}
    if cfg["task"] == "cnn":
        return neural.cnn_shapes(d)
    if cfg["task"].startswith("lm-"):
        return neural.lm_shapes(d)
    batch, ni, nh, no = d
    return {"x": (batch, ni), "y": (batch, no), "p0": (ni, nh),
            "p1": (nh,), "p2": (nh, no), "p3": (no,)}


def inputs(path, cfg):
    import numpy as np
    return {key: np.fromfile(path / (key + ".f32"), dtype="<f4").reshape(shape)
            for key, shape in shapes(cfg).items()}


def flatten(arrays):
    import numpy as np
    return np.concatenate([np.asarray(a).reshape(-1) for a in arrays])


def generate(path, cfg):
    import numpy as np
    path.mkdir()
    rng = np.random.default_rng(cfg["seed"])
    for key, shape in shapes(cfg).items():
        if cfg["task"] == "cnn" or cfg["task"].startswith("lm-"):
            neural.neural_fixture_value(rng, cfg["task"], cfg["dims"], key, shape).astype(
                "<f4").tofile(path / (key + ".f32"))
            continue
        a = rng.uniform(-0.5, 0.5, size=shape).astype("<f4")
        # Stable, non-saturating MLP initialization.
        if key in ("p0", "p2"):
            a *= np.float32(1 / math.sqrt(shape[0]))
        if key in ("p1", "p3"):
            a *= np.float32(0.1)
        a.tofile(path / (key + ".f32"))
    if cfg["task"] == "knn":
        # Avoid ambiguous k-th neighbours from FP32 distance rounding.
        # Reject and regenerate each borderline query, without changing train rows.
        a = inputs(path, cfg)
        train = a["x"].astype(np.float64)
        queries = a["q"]
        k = cfg["dims"][3]
        for j in range(len(queries)):
            for attempt in range(1000):
                d = np.sum((train - queries[j].astype(np.float64)) ** 2, axis=1)
                pair = np.partition(d, [k - 1, k])
                if pair[k] - pair[k - 1] > 1e-4:
                    break
                queries[j] = rng.uniform(-0.5, 0.5, size=queries.shape[1])
            else:
                raise RuntimeError("cannot produce separated KNN fixture")
        queries.astype("<f4").tofile(path / "q.f32")
    write_json(path / "case.json", cfg)


def oracle(path, cfg):
    """FP64 mathematical reference; outside every timed child process."""
    import numpy as np
    a = {k: v.astype(np.float64) for k, v in inputs(path, cfg).items()}
    if cfg["task"] == "gemm":
        return flatten([a["a"] @ a["b"]])
    if cfg["task"] == "knn":
        k = cfg["dims"][3]
        result = []
        for q in a["q"]:
            d = np.sum((a["x"] - q) ** 2, axis=1)
            idx = np.argsort(d, kind="stable")[:k]
            result.append(a["y"][idx].mean())
        return np.asarray(result)
    if cfg["task"] == "cnn":
        return flatten(neural.cnn_oracle(a, cfg))
    if cfg["task"].startswith("lm-"):
        return neural.lm_oracle(a, cfg)
    x, y = a["x"], a["y"]
    w1, b1, w2, b2 = [a[f"p{i}"] for i in range(4)]
    losses = []
    for _ in range(cfg["warmup"] + cfg["repeats"]):
        h = np.tanh(x @ w1 + b1)
        residual = h @ w2 + b2 - y
        losses.append(np.mean(residual ** 2))
        g = 2 * residual / residual.size
        gh = (g @ w2.T) * (1 - h ** 2)
        w1 -= 0.01 * (x.T @ gh)
        b1 -= 0.01 * gh.sum(axis=0)
        w2 -= 0.01 * (h.T @ g)
        b2 -= 0.01 * g.sum(axis=0)
    return flatten([losses, w1, b1, w2, b2, np.tanh(x @ w1 + b1) @ w2 + b2])


def worker(backend, fixture, output, threads):
    import numpy as np
    from threadpoolctl import threadpool_limits, threadpool_info
    cfg = json.loads((fixture / "case.json").read_text())
    a = inputs(fixture, cfg)
    task = cfg["task"]
    losses = []
    samples = []
    if backend == "torch" and task.startswith("lm-"):
        arrays, samples, version, pools, metadata = neural.measure_torch_lm(a, cfg, threads)
        rss = peak_rss()
        flatten(arrays).astype("<f4").tofile(output / "values.f32")
        write_json(output / "measurement.json", {
            "backend": backend, "version": version, "threads": threads,
            "samples_ns": samples, "peak_rss_kib": rss, "threadpools": pools,
            "affinity": sorted(os.sched_getaffinity(0)), **metadata,
        })
        return
    if backend == "numpy" and task == "gemm":
        version = np.__version__
        c = np.empty((a["a"].shape[0], a["b"].shape[1]), dtype=np.float32)

        def run():
            np.matmul(a["a"], a["b"], out=c)
            return c

    elif backend == "sklearn" and task == "knn":
        import sklearn
        from sklearn.neighbors import KNeighborsRegressor
        version = sklearn.__version__
        model = KNeighborsRegressor(n_neighbors=cfg["dims"][3], algorithm="brute",
                                    metric="euclidean", weights="uniform",
                                    n_jobs=threads)
        model.fit(a["x"], a["y"])

        def run():
            return model.predict(a["q"])

    elif backend == "torch" and task in ("gemm", "mlp", "cnn"):
        import torch
        version = torch.__version__
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        torch.set_float32_matmul_precision("highest")
        t = {k: torch.from_numpy(v) for k, v in a.items()}
        if task == "gemm":
            c = torch.empty((t["a"].shape[0], t["b"].shape[1]), dtype=torch.float32)

            def run():
                return torch.mm(t["a"], t["b"], out=c)

        else:
            p = [t[f"p{i}"].clone().requires_grad_() for i in range(4)]
            opt = torch.optim.SGD(p, lr=0.01, momentum=0, foreach=False)

            def predict():
                if task == "cnn":
                    import torch.nn.functional as F
                    return F.conv2d(torch.tanh(F.conv2d(t["x"], p[0], p[1],
                                                       padding=1)), p[2], p[3], padding=1)
                return torch.tanh(t["x"] @ p[0] + p[1]) @ p[2] + p[3]

            def run():
                opt.zero_grad(set_to_none=False)
                loss = ((predict() - t["y"]) ** 2).mean()
                loss.backward()
                opt.step()
                return loss.detach()
    else:
        raise ValueError(f"unsupported backend/task: {backend}/{task}")

    with threadpool_limits(limits=threads):
        pools = threadpool_info()
        for i in range(cfg["warmup"] + cfg["repeats"]):
            start = time.perf_counter_ns()
            value = run()
            ns = time.perf_counter_ns() - start
            if i >= cfg["warmup"]:
                samples.append(ns)
            if task in ("mlp", "cnn"):
                losses.append(float(value))
        if task in ("mlp", "cnn"):
            with torch.no_grad():
                final = predict()
            arrays = [losses, *(v.detach().numpy() for v in p), final.numpy()]
        elif backend == "torch":
            arrays = [value.numpy()]
        else:
            arrays = [value]
        rss = peak_rss()
    flatten(arrays).astype("<f4").tofile(output / "values.f32")
    write_json(output / "measurement.json", {
        "backend": backend, "version": version, "threads": threads,
        "samples_ns": samples, "peak_rss_kib": rss, "threadpools": pools,
        "affinity": sorted(os.sched_getaffinity(0)),
    })


def checked_measurement(path, backend, threads, cfg, expected):
    import numpy as np
    m = json.loads((path / "measurement.json").read_text())
    samples = m["samples_ns"]
    if (m["backend"] != backend or m["threads"] != threads or
            len(samples) != cfg["repeats"] or
            any(not isinstance(n, int) or n <= 0 for n in samples) or
            m["peak_rss_kib"] <= 0):
        raise AssertionError(f"invalid measurement: {path}")
    values = np.fromfile(path / "values.f32", dtype="<f4").astype(np.float64)
    if values.shape != expected.shape or not np.isfinite(values).all():
        raise AssertionError(f"invalid numerical output: {path}")
    atol, rtol = TOLERANCES[cfg["task"]]
    err = np.abs(values - expected)
    allowed = atol + rtol * np.abs(expected)
    ratio = err / allowed
    m.update({"max_abs_error": float(err.max()),
              "rmse_vs_fp64": float(np.sqrt(np.mean(err ** 2))),
              "max_tolerance_ratio": float(ratio.max()),
              "oracle_pass": bool(np.all(ratio <= 1)),
              "output_sha256": sha(path / "values.f32"),
              "median_ns": statistics.median(samples),
              "p90_ns": float(np.percentile(samples, 90)),
              "atol": atol, "rtol": rtol})
    # Persist numerical diagnostics even when a backend fails.
    write_json(path / "checked.json", m)
    if not m["oracle_pass"]:
        idx = int(np.argmax(ratio))
        raise AssertionError(f"{path}: oracle failed at {idx}: "
                             f"actual={values[idx]} expected={expected[idx]} "
                             f"ratio={ratio[idx]}")
    return m


def read_optional(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def host_info():
    cpuinfo = read_optional("/proc/cpuinfo") or ""
    first = cpuinfo.split("\n\n")[0]
    return {"platform": platform.platform(), "python": sys.version,
            "cpu": first, "available_cpus": sorted(os.sched_getaffinity(0)),
            "cpu_max": read_optional("/sys/fs/cgroup/cpu.max"),
            "memory_max": read_optional("/sys/fs/cgroup/memory.max"),
            "commit": subprocess.check_output(
                ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
            "dirty": bool(subprocess.check_output(
                ["git", "-C", str(ROOT), "status", "--porcelain",
                 "--untracked-files=no"], text=True).strip())}


def campaign(args):
    import numpy as np
    from threadpoolctl import threadpool_limits
    if sys.platform != "linux" or sys.byteorder != "little":
        raise RuntimeError("benchmark currently requires little-endian Linux")
    cpus = sorted(os.sched_getaffinity(0))
    budgets = [int(x) for x in args.threads.split(",")]
    if (len(set(budgets)) != len(budgets) or not budgets or
            min(budgets) < 1 or max(budgets) > len(cpus) or
            args.warmup < 1 or args.repeats < 3):
        raise ValueError("invalid budgets/warmup/repeats or insufficient CPUs")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    host = host_info()
    host.update(numpy_version=np.__version__, nim_worker_sha256=sha(args.nim.resolve()),
                budgets=budgets, warmup=args.warmup, repeats=args.repeats, smoke=args.smoke)
    if args.baseline_nim is not None:
        if not args.baseline_commit:
            raise ValueError("--baseline-commit required with --baseline-nim")
        host.update(baseline_commit=args.baseline_commit,
                    baseline_worker_sha256=sha(args.baseline_nim.resolve()))
    elif args.baseline_commit:
        raise ValueError("--baseline-nim required with --baseline-commit")
    write_json(output / "host.json", host)
    rows, details = [], []
    for case, task, dims, backends in CASES:
        if args.smoke and case.endswith("-large"):
            continue
        fixture = output / case
        cfg = {"case": case, "task": task, "dims": dims,
               "warmup": args.warmup, "repeats": args.repeats, "seed": 20261228}
        generate(fixture, cfg)
        with threadpool_limits(limits=1):
            expected = oracle(fixture, cfg)
        if not np.isfinite(expected).all():
            raise AssertionError(f"nonfinite oracle: {case}")
        expected.astype("<f8").tofile(fixture / "oracle.f64")
        write_json(fixture / "sha256.json", {
            p.name: sha(p) for p in sorted(fixture.iterdir()) if p.is_file()})
        for threads in budgets:
            affinity = cpus[:threads]
            affinity_arg = ",".join(map(str, affinity))
            order = list(backends)
            if args.baseline_nim is not None:
                order.append("nimml-base")
            random.Random(cfg["seed"] + threads).shuffle(order)
            for backend in order:
                path = fixture / f"{backend}-t{threads}"
                path.mkdir()
                env = os.environ.copy()
                for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                            "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
                    env[key] = str(threads)
                env.update(OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE")
                if backend in ("nimml", "nimml-base"):
                    binary = args.nim if backend == "nimml" else args.baseline_nim
                    cmd = [str(binary.resolve()), str(fixture), str(path), str(threads)]
                else:
                    cmd = [sys.executable, str(Path(__file__).resolve()), "worker",
                           backend, str(fixture), str(path), str(threads)]
                with (path / "worker.log").open("w") as log:
                    try:
                        subprocess.run(["taskset", "-c", affinity_arg, *cmd], env=env,
                                       stdout=log, stderr=subprocess.STDOUT, check=True,
                                       timeout=240)
                    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                        # Surface child errors in the CI log as well as the artifact.
                        log.flush()
                        print((path / "worker.log").read_text(errors="replace")[-8000:],
                              file=sys.stderr, flush=True)
                        raise
                m = checked_measurement(path, "nimml" if backend == "nimml-base" else backend,
                                        threads, cfg, expected)
                m["backend"] = backend
                if m["affinity"] != affinity:
                    raise AssertionError(f"incorrect affinity: {path}")
                if any(p.get("num_threads", 0) > threads
                       for p in m.get("threadpools", [])):
                    raise AssertionError(f"threadpool exceeded budget: {path}")
                m.update(case=case, task=task, dims=dims, affinity=affinity)
                details.append(m)
                seconds = m["median_ns"] / 1e9
                unit = ("GFLOP/s" if task == "gemm" else
                        "queries/s" if task == "knn" else
                        "tokens/s" if task.startswith("lm-") else
                        "images/s" if task == "cnn" else "samples/s")
                work = (2 * math.prod(dims) / 1e9 if task == "gemm" else
                        dims[1] if task in ("knn", "lm-decode") else dims[0])
                rows.append(dict(case=case, backend=backend, threads=threads,
                                 median_ms=m["median_ns"]/1e6, p90_ms=m["p90_ns"]/1e6,
                                 throughput=work/seconds, unit=unit,
                                 peak_rss_mib=m["peak_rss_kib"]/1024,
                                 max_abs_error=m["max_abs_error"],
                                 max_tolerance_ratio=m["max_tolerance_ratio"],
                                 kv_allocated_bytes=m.get("kv_allocated_bytes") if task.startswith("lm-") else None,
                                 kv_reserved_bytes=m.get("kv_reserved_bytes") if task.startswith("lm-") else None))
                print(case, backend, threads, f"{seconds*1000:.4f} ms",
                      f"oracle_ratio={m['max_tolerance_ratio']:.4g}",
                      f"rss_mib={m['peak_rss_kib']/1024:.2f}", flush=True)
    by_key = {(r["case"], r["backend"], r["threads"]): r for r in rows}
    for r in rows:
        base = by_key[(r["case"], "nimml", r["threads"])]
        r["speedup_nimml_vs_backend"] = r["median_ms"] / base["median_ms"]
        previous = by_key.get((r["case"], "nimml-base", r["threads"]))
        r["candidate_vs_base"] = (previous["median_ms"] / base["median_ms"]
                                   if previous else None)
        one = by_key.get((r["case"], r["backend"], 1))
        r["scaling_vs_one_thread"] = one["median_ms"] / r["median_ms"] if one else None
        r["parallel_efficiency"] = (r["scaling_vs_one_thread"]/r["threads"]
                                    if one else None)
    with (output / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / "report.json", {"schema": "nimml-cpu-external/v1",
                                        "rows": rows, "measurements": details})
    print(f"PASS: {len(rows)} paired backend measurements; {output}")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        _, _, backend, fixture, output, threads = sys.argv
        worker(backend, Path(fixture), Path(output), int(threads))
        return
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nim", type=Path, required=True, help="compiled Nim worker")
    p.add_argument("--baseline-nim", type=Path, help="same worker built against baseline")
    p.add_argument("--baseline-commit", help="exact source commit for baseline worker")
    p.add_argument("--output", type=Path, required=True, help="new result directory")
    p.add_argument("--threads", default="1,2,4")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=9)
    p.add_argument("--smoke", action="store_true", help="small shape in each domain")
    campaign(p.parse_args())


if __name__ == "__main__":
    main()
