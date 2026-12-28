#!/usr/bin/env python3
"""Replay lot 72 real cache reads and independent single-token sessions."""
import argparse
import itertools
import json
import statistics
import subprocess
from pathlib import Path

ISA = {"backendAvx2": 1, "backendAvx512": 2, "backendNeon": 3}
ARMS = ("prior", "half", "tail", "width", "current", "repeat")
PAGES = ("half", "tail", "width", "current")
MODES = (*PAGES, "decode2", "decode8", "vote2", "vote8", "controls")
MODEL_KEY = ("d", "dtype", "product", "pre", "backend", "page", "restart", "train")
PAGE_KEY = ("width", "page", "keys", "dtype", "backend")
med = statistics.median


def grid(mode, seed, backends, smoke):
    if mode in PAGES:
        for dtype in ("f32", "f64"):
            h = 8 if dtype == "f32" else 4
            cases = {
                "half": [(64, h, 96), (128, h, 96), (128, 3*h, 96), (128, 2*h, 96)],
                "tail": [(64, 1, 25), (128, 3, 33), (128, 7, 63), (128, 15, 93),
                         (128, 64, 127), (64, 64, 64)],
                "width": [(w, 16, 96) for w in (15, 16, 28, 30, 32, 34, 48, 64, 96, 128, 192, 256, 257)],
                "current": [(w, 8, 97) for w in (28, 30, 32, 34, 128)] +
                           [(128, 16, 97), (192, 16, 97), (128, 64, 513)]
            }
            for be, shape in itertools.product(backends, cases[mode]):
                yield (*shape, dtype, be)
    elif mode == "controls":
        for d in (112, 120, 128, 136):
            yield (d, "f32", "precise", 1, "backendAuto", 8, 0, "current")
        for d, dtype, arithmetic, page in [(512, "f32", "native", 16),
                                          (512, "f64", "precise", 8), (768, "f32", "precise", 16)]:
            yield (d, dtype, arithmetic, 2, "backendAuto", page, 0, "current")
        for be in backends[1:]:
            yield (512, "f32", "precise", 2, be, 8, 0, "current")
    else:
        pre = int(mode[-1])
        for start in range(1 if smoke else 3):
            for product in ("native", "precise"):
                order = ["prior", "current"]
                if (seed // 2 + start) % 2:
                    order.reverse()
                for train in order:
                    yield (512, "f32", product, pre, "backendAuto", 8, start, train)


def run(exe, raw, inventory, mode, seed, smoke):
    with inventory.open("wb") as target:
        subprocess.run([exe, "--lot72-backends"], stdout=target, check=True)
    with raw.open("wb") as target:
        if mode in PAGES:
            subprocess.run([exe, "--lot72-pages", mode, str(seed)], stdout=target, check=True)
        else:
            duration = "smoke" if smoke else "full"
            if mode.startswith("vote"):
                duration = "vote-smoke" if smoke else "vote"
            for key in grid(mode, seed, inventory.read_text().splitlines(), smoke):
                args = [exe, "--lot72-model", str(seed), *map(str, key), duration]
                subprocess.run(args, stdout=target, check=True)


def compare(prior, current):
    assert len(prior) == len(current) and prior
    ratios = [x/y for x, y in zip(prior, current)]
    return dict(pairs=len(ratios), speedup=med(ratios), wins=sum(v > 1 for v in ratios),
                prior_ns=med(prior), candidate_ns=med(current))


def expected(isa, dtype, width, size, n, arm, budget, avx2):
    # Rebuild the ORIGINAL work estimate and the NEW key coverage separately.
    lanes = (0, 8, 16, 4)[isa] // (2 if dtype == "f64" else 1)
    old = width in (64, 128)
    score = 1 if not (old and lanes and min(n, size) >= lanes) else (
        .25 if lanes >= 8 else .5 if lanes >= 4 else .75)
    value = 1 if not (lanes and width >= lanes) else (
        .5 if lanes >= 8 else .75 if lanes >= 4 else 1)
    work = 4 * n * width * (score + value)
    workers = budget if work >= 65536 else 1
    vector = half = tail = 0
    full = arm in ("current", "repeat")
    if lanes and (old or (16 <= width <= 256 and (arm == "width" or full))):
        for start in range(0, n, size):
            count = min(n - start, size)
            rest = count % lanes
            vector += count - rest
            if isa == 2 and avx2 and (full or arm == "half") and rest >= lanes//2:
                half += lanes//2
                rest -= lanes//2
            if full or arm == "tail":
                tail += rest
    return (4*(vector+half+tail), 4*half, 4*tail, workers, work)


def positive(x):
    return type(x) is int and x > 0


def pages(r, mode, avx2):
    assert r["mode"] == mode and r["iters"] == 4 and len(r["runs"]) == 20
    times = {"prior": [], mode: []}
    counts = {}
    for i, t in enumerate(r["runs"]):
        rep, pos = divmod(i, 2)
        arm = "prior" if (r["seed"] + rep + pos) % 2 == 0 else mode
        assert (t["rep"], t["pos"], t["arm"]) == (rep, pos, arm)
        assert positive(t["ns"]) and t["allocs"] == r["iters"]
        counters = expected(r["isa"], r["dtype"], r["width"], r["page"], r["keys"], arm, 2, avx2)
        assert (t["vector"], t["half"], t["tail"], t["workers"], t["work"]) == counters
        assert t["scalar"] + t["vector"] == 4*r["keys"]
        counts[arm] = t["vector"]
        times[arm].append(t["ns"])
    return dict(extra_vector_keys=counts[mode]-counts["prior"], **compare(times["prior"], times[mode]))


def check_votes(r, projections):
    """Reconstruct every settled ISA decision from the same three pairs."""
    assert len(r["isa_trials"]) == 13
    for (k, m, isa, _, initial, _, _), trials in zip(projections, r["isa_trials"]):
        if not (r["backend"] == "backendAuto" and r["isa"] == 2 and k*m >= 65536):
            assert trials == []
            continue
        narrow, wide = trials
        assert len(narrow) == len(wide) == 3 and all(map(positive, narrow+wide))
        target = (r["dtype"] == "f32" and k == 512 and r["dec"] == 2 and
                  m == (256 if r["product"] == "precise" else 512))
        threshold = 3 if target and r["train"] == "current" else 2
        votes = sum(a*1.05 < b for a, b in zip(narrow, wide))
        prefer = votes >= threshold and med(narrow)*1.05 < med(wide)
        assert isa == (1 if prefer else 2)
        if target:
            assert initial == (2 if prefer else 1)


def session(r, smoke, avx2, vote):
    d, dtype, _, pre, _, size, start, train = (r[k] for k in MODEL_KEY)
    n = 24 if smoke else 96
    budget = 1 if d < 256 else 2
    assert r["tokens"] == n and r["dec"] == budget and r["vote"] is vote
    assert len(r["runs"]) == (2 if vote else 1+len(ARMS)*(2 if smoke else 4))
    shape = [(d, d), (d, d//2), (d, d//2), (d, d), (d, d*3//2), (d*3//2, d)]*2 + [(d, 128)]
    cold = r["runs"][0]
    assert len(cold["projection"]) == 13
    check_votes(r, cold["projection"])
    for (k, m, isa, tasks, initial, small, fixed), dims in zip(cold["projection"], shape):
        assert (k, m) == dims and isa in ({1, 2} if r["isa"] == 2 and avx2 else {r["isa"]}) | {0}
        assert int(isa != 0) <= tasks <= (budget if isa else 0)
        assert initial in range(budget+1) and small+fixed in (0, m)
    # Forty tensor payloads per append and two per layer on each page boundary.
    assert cold["allocs"] == 40*n + 4*(n//size + int(n % size != 0))
    times = {arm: [] for arm in ARMS}
    coverage = {}
    for arm in ARMS:
        counts = [expected(r["isa"], dtype, d//4, size, 33+i, arm, budget, avx2) for i in range(n)]
        coverage[arm] = tuple(sum(col) for col in zip(*counts))[:4]
    for i, t in enumerate(r["runs"]):
        if vote:
            rep, pos, arm = i-1, 0, "current"
        elif i == 0:
            rep, pos, arm = -1, 0, train
        else:
            rep, pos = divmod(i-1, len(ARMS))
            order = pos if rep % 2 == 0 else len(ARMS)-pos-1
            arm = ARMS[(order + r["seed"] + start + rep//2) % len(ARMS)]
        assert (t["rep"], t["pos"], t["arm"]) == (rep, pos, arm)
        assert t["projection"] == cold["projection"] and t["allocs"] == cold["allocs"]
        assert (t["vector"], t["half"], t["tail"], t["chunks"]) == coverage[arm]
        assert len(t["ns"]) == n and all(map(positive, t["ns"]))
        if i:
            times[arm].append(sum(t["ns"]))
    tests = {}
    if not vote:
        tests = {arm: compare(times["prior"], times[arm]) for arm in ARMS[1:]}
        tests["repeat_over_current"] = compare(times["current"], times["repeat"])
    return dict(tests=tests, cold_ns=sum(cold["ns"]), tasks=[p[3] for p in cold["projection"]],
                warm_ns=med(times["current"]), isa_by_projection=[p[2] for p in cold["projection"]],
                allocs=cold["allocs"])


def stability(rows):
    groups = []
    for product, train in itertools.product(("native", "precise"), ("prior", "current")):
        subset = [r for r in rows if r["product"] == product and r["train"] == train]
        assert sorted(r["restart"] for r in subset) == [0, 1, 2]
        target = (0, 3, 6, 9) if product == "native" else (1, 2, 7, 8)
        signatures = {tuple(r["tasks"]) for r in subset}
        groups.append(dict(product=product, train=train, task_patterns=len(signatures),
                           target_patterns=len({tuple(t[j] for j in target) for t in signatures}),
                           isa_patterns=len({tuple(r["isa_by_projection"]) for r in subset}),
                           cold_ns=med(r["cold_ns"] for r in subset)))
    return groups


def validate(raw, inventory, mode, seed, smoke=False):
    if not __debug__:
        raise RuntimeError("Enable assertions for qualification")
    backends = inventory.read_text().splitlines()
    assert backends and backends[0] == "backendAuto" and len(set(backends)) == len(backends)
    available = {ISA[k] for k in backends[1:]} or {0}
    assert 3 not in available or available == {3}
    rows, seen = [], set()
    with raw.open() as stream:
        for line in stream:
            r = json.loads(line)
            assert r["seed"] == seed and r["backend"] in backends
            assert r["isa"] in (available if r["backend"] == "backendAuto" else {ISA[r["backend"]]})
            fields = PAGE_KEY if mode in PAGES else MODEL_KEY
            key = tuple(r[k] for k in fields)
            assert key not in seen
            seen.add(key)
            report = (pages(r, mode, 1 in available) if mode in PAGES
                      else session(r, smoke, 1 in available, mode.startswith("vote")))
            rows.append({**dict(zip(fields, key)), **report})
    assert seen == set(grid(mode, seed, backends, smoke)), "incomplete grid"
    result = dict(schema=1, mode=mode, seed=seed, smoke=smoke, backends=backends, results=rows)
    if mode.startswith(("decode", "vote")) and not smoke:
        result["restarts"] = stability(rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("seed", type=int)
    for name in ("raw", "inventory", "report"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--smoke", action="store_true")
    a = parser.parse_args()
    if not 0 <= a.seed < 1000000:
        parser.error("seed outside 0..999999")
    if a.exe:
        run(a.exe.resolve(), a.raw, a.inventory, a.mode, a.seed, a.smoke)
    result = validate(a.raw, a.inventory, a.mode, a.seed, a.smoke)
    a.report.write_text(json.dumps(result, indent=2) + "\n")
    print(f"lot72-{a.mode} seed={a.seed} smoke={a.smoke} cases={len(result['results'])}")


if __name__ == "__main__":
    main()
