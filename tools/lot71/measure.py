#!/usr/bin/env python3
"""Independent lots 71/75 comparisons. Validate raw receipts before summarizing."""
import argparse
import itertools
import json
import statistics
import subprocess
from pathlib import Path

ISA = {"backendAvx2": 1, "backendAvx512": 2, "backendNeon": 3}
SITES = ("q", "kv", "kv", "out", "up", "down")
KEY = (0, 1, 1, 0, 2, 3)
ARMS = {
    "native": ["current", "prior", "q1", "q2", "out1", "out2", "up1", "up2", "down1", "down2"],
    "kv": ["current", "prior", "kv1", "kv2"],
    "small": ["current", "prior", "withoutSmall", "repeat"],
}
SHAPES = [(48, 18), (48, 22), (48, 24), (48, 31), (48, 32), (48, 48),
          (112, 56), (120, 60), (128, 63), (128, 64), (136, 68), (88, 120)]
MED = statistics.median


def grid(mode, seed, backends, smoke):
    """Each cold observation gets a new process. Reverse the budget order by seed."""
    if mode == "tail":
        yield from itertools.product(("f32", "f64"), backends, SHAPES)
    elif mode == "pool":
        yield from (1, 2, 4, 8)
    else:
        widths = (112, 120, 128, 136) if mode == "small" else (512,)
        types = ("f32",) if mode == "native" else ("f32", "f64")
        budgets = (1,) if mode == "small" else ((2, 8) if seed % 4 < 2 else (8, 2))
        starts = range(1 if smoke or mode == "small" else 3)
        yield from itertools.product(widths, types, budgets, backends, starts)


def run(exe, raw, inventory, mode, seed, smoke):
    with inventory.open("wb") as target:
        subprocess.run([exe, "--lot71-backends"], stdout=target, check=True)
    with raw.open("wb") as target:
        if mode in ("pool", "tail"):
            subprocess.run([exe, "--lot71-" + mode, str(seed)], stdout=target, check=True)
        else:
            for key in grid(mode, seed, inventory.read_text().splitlines(), smoke):
                args = [exe, "--lot71-session", mode, str(seed), *map(str, key),
                        "smoke" if smoke else "full"]
                subprocess.run(args, stdout=target, check=True)


def positive(x):
    return type(x) is int and x > 0


def choice(trials, incumbent):
    """Rebuild the two-participant vote from the 14 actual operations."""
    assert len(trials) == 14
    x = {1: [], 2: []}
    for i, t in enumerate(trials):
        expected = (1, 2, 2, 1)[i % 4]
        assert t["tasks"] == expected and positive(t["ns"])
        if i >= 2:
            x[expected].append(t["ns"])
    win = lambda a, b: a * 1.07 < b
    other = 3 - incumbent
    a, b = x[other], x[incumbent]
    if (sum(map(win, a, b)) >= 5 and
            all(win(MED(a[i:i+3]), MED(b[i:i+3])) for i in (0, 3))):
        return other
    return incumbent


def check_projection(row, allowed):
    """Check all thirteen shapes and which fields may differ in each arm."""
    mode, d = row["mode"], row["d"]
    shapes = [(d, d), (d, d//2), (d, d//2), (d, d), (d, d*3//2), (d*3//2, d)] * 2 + [(d, 128)]
    traces = row["trials"]
    reference = row["runs"][0]["projection"]
    assert len(traces) == 4 and len(reference) == 13
    for ix, trace in enumerate(traces):
        active = mode != "small" and allowed != {0} and (ix != 1 or mode == "kv")
        assert len(trace) == (14 if active else 0)
    for r in row["runs"]:
        arm = r["arm"]
        assert len(r["projection"]) == 13
        for j, p in enumerate(r["projection"]):
            k, n, isa, tasks, initial, cells, fixed = p
            assert (k, n) == shapes[j] and all(type(v) is int for v in p)
            if mode == "small":
                kv = (k, n) == (128, 64) and allowed != {0}
                dense = (j < 12 and k*n < 16384 and arm != "withoutSmall"
                         and not kv and allowed != {0})
                fallback = k*n < (8192 if j < 12 else 16384) and not dense
                assert isa in ({0} if fallback else allowed)
                assert (tasks, initial, cells, fixed) == (int(isa != 0), 0, n*int(dense), n*int(kv))
                if arm != "withoutSmall" or not reference[j][5]:
                    assert p == reference[j]
                continue
            assert isa in allowed and isa == reference[j][2] and cells == fixed == 0
            if j == 12 or not traces[KEY[j % 6]]:
                assert tasks == int(isa != 0) and initial == 0
                continue
            trace = traces[KEY[j % 6]]
            site = SITES[j % 6]
            # Each key spans two blocks. Q and output share the trained
            # schedule, but the forced arms must affect only their own site.
            assert isa == reference[(0, 1, 4, 5)[KEY[j % 6]]][2]
            changed = isa == 2 and row["dtype"] == "f32" and (
                (mode == "kv" and site == "kv") or (mode == "native" and site in ("q", "out")))
            assert initial == (1 if changed else 2)
            predicted = choice(trace, 2 if arm == "prior" else initial)
            if arm in (site + "1", site + "2"):
                predicted = int(arm[-1])
            assert tasks == predicted, (arm, j, p, predicted)


def compare(base, candidate):
    assert len(base) == len(candidate) and base
    ratios = [a / b for a, b in zip(base, candidate)]
    return dict(pairs=len(ratios), wins=sum(v > 1 for v in ratios),
                speedup=MED(ratios), base_ns=MED(base), candidate_ns=MED(candidate))


def session(row, allowed, smoke):
    mode = row["mode"]
    arms = ARMS[mode]
    seed, start = row["seed"], row["restart"]
    reps = 2 if smoke else 6
    tokens = 24 if smoke else 96
    assert row["tokens"] == tokens and row["dec"] == (1 if mode == "small" else 2)
    assert len(row["runs"]) == 1 + reps * len(arms)
    per_arm = {arm: [] for arm in arms}
    allocs = row["runs"][0]["allocs"]
    assert len(allocs) == 2 and all(map(positive, allocs))
    for ix, r in enumerate(row["runs"]):
        assert r["allocs"] == allocs
        assert all(positive(r[k]) for k in ("prefill", "first", "early"))
        assert r["first"] < r["early"]
        assert (r["tail"] == 0 if smoke else positive(r["tail"]))
        if ix == 0:
            assert (r["arm"], r["rep"], r["pos"]) == ("train", -1, 0)
        else:
            rep, pos = divmod(ix-1, len(arms))
            direction = pos if rep % 2 == 0 else len(arms)-1-pos
            arm = arms[(direction + seed + start + rep//2) % len(arms)]
            assert (r["arm"], r["rep"], r["pos"]) == (arm, rep, pos)
            per_arm[arm].append(r)
    check_projection(row, allowed)
    pairs = [("prior", "current")]
    if mode == "small":
        pairs += [("withoutSmall", "prior"), ("repeat", "current")]
    else:
        pairs += [(a, b) for a, b in zip(arms[2::2], arms[3::2])]
    def metric(a, key):
        return [r["early"] + r["tail"] if key == "decode" else r[key] for r in per_arm[a]]
    metrics = ["prefill", "first", "early", "decode"]
    if not smoke:
        metrics.append("tail")
    tests = {b + "_over_" + a: {key: compare(metric(a, key), metric(b, key))
                                for key in metrics} for a, b in pairs}
    result = {k: v for k, v in row.items() if k not in ("runs", "trials")}
    result.update(tests=tests, allocs=allocs, train=row["runs"][0]["projection"],
                  prior=per_arm["prior"][0]["projection"])
    return result


def tail(row, allowed):
    k, n = row["k"], row["n"]
    assert row["iters"] == 64 and len(row["runs"]) == 24
    samples = {True: [], False: []}
    for i, r in enumerate(row["runs"]):
        rep, pos = divmod(i, 2)
        assert r["rep"] == rep and r["pos"] == pos
        assert r["old"] is ((rep + pos + row["seed"]) % 2 == 0)
        assert positive(r["ns"]) and r["isa"] in allowed
        assert r["isa"] == row["runs"][0]["isa"]
        fixed = (k, n) == (128, 64)
        cells = n if r["isa"] else 0
        assert (r["kv64"], r["small"]) == ((cells, 0) if fixed else (0, cells))
        samples[r["old"]].append(r["ns"] / row["iters"])
    isa = row["runs"][0]["isa"]
    lanes = {2: 8, 3: 2}.get(isa)
    affected = bool(lanes and n % (4*lanes) >= 2*lanes)
    return dict(k=k, n=n, dtype=row["dtype"], backend=row["backend"], isa=isa,
                grouped=affected, **compare(samples[True], samples[False]))


def pool(row):
    t = row["threads"]
    assert len(row["runs"]) == 128
    data = {False: [], True: []}
    for i, r in enumerate(row["runs"]):
        rep, pos = divmod(i, 2)
        assert r["rep"] == rep and r["pos"] == pos and positive(r["ns"])
        assert r["unlock"] is ((rep + pos + row["seed"]) % 2 == 1)
        a = r["arrival"]
        assert len(a) == t and all(type(x) is int and 0 <= x <= r["ns"] for x in a)
        data[r["unlock"]].append((r["ns"], max(a), r["ns"]-max(a)))

    def summary(samples):
        total, last, join = zip(*samples)
        return dict(total_ns=MED(total), last_arrival_ns=MED(last),
                    return_after_last_ns=MED(join), p95_total_ns=sorted(total)[60])

    return dict(threads=t, locked=summary(data[False]), unlocked=summary(data[True]),
                paired=compare([r[0] for r in data[False]], [r[0] for r in data[True]]))


def stability(results, mode):
    """Compare fresh processes only, excluding changes caused by switching ISA."""
    groups = {}
    for r in results:
        groups.setdefault((r["backend"], r["dtype"], r["pre"]), []).append(r)
    target = (0, 3) if mode == "native" else (1, 2)
    rows = []
    for (backend, dtype, pre), group in sorted(groups.items()):
        assert sorted(x["restart"] for x in group) == [0, 1, 2]
        row = dict(backend=backend, dtype=dtype, pre=pre)
        for field in ("train", "prior"):
            choices = [tuple((p[2], p[3]) for p in r[field]) for r in group]
            pairs = [(a, b) for u, v in itertools.combinations(choices, 2)
                     for a, b in zip(u, v) if a[0] == b[0]]
            row[field] = dict(
                task_patterns=len({tuple(t for _, t in xs) for xs in choices}),
                target_patterns=len({tuple(xs[i][1] for i in target) for xs in choices}),
                matched_isa=len(pairs), changed_tasks=sum(a[1] != b[1] for a, b in pairs))
        rows.append(row)
    return rows


def validate(raw, inventory, mode, seed, smoke=False):
    if not __debug__:
        raise RuntimeError("Enable assertions for qualification")
    backends = inventory.read_text().splitlines()
    assert backends and backends[0] == "backendAuto" and len(set(backends)) == len(backends)
    available = {ISA[b] for b in backends[1:]} or {0}
    assert 3 not in available or available == {3}
    results, seen = [], set()
    with raw.open() as stream:
        for line in stream:
            row = json.loads(line)
            assert row["seed"] == seed
            if mode == "pool":
                key = row["threads"]
                report = pool(row)
            else:
                be = row["backend"]
                allowed = available if be == "backendAuto" else {ISA[be]}
                if mode == "tail":
                    key = (row["dtype"], be, (row["k"], row["n"]))
                    report = tail(row, allowed)
                else:
                    assert row["mode"] == mode
                    key = (row["d"], row["dtype"], row["pre"], be, row["restart"])
                    report = session(row, allowed, smoke)
            assert key not in seen, key
            seen.add(key)
            results.append(report)
    assert seen == set(grid(mode, seed, backends, smoke)), "incomplete or unexpected grid"
    report = dict(schema=1, mode=mode, seed=seed, smoke=smoke, backends=backends, results=results)
    if not smoke and mode in ("native", "kv"):
        report["restarts"] = stability(results, mode)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=[*ARMS, "pool", "tail"])
    parser.add_argument("seed", type=int)
    parser.add_argument("raw", type=Path)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--exe", type=Path, help="run before validating")
    parser.add_argument("--smoke", action="store_true", help="local short grid")
    a = parser.parse_args()
    if not 0 <= a.seed < 1000000:
        parser.error("seed outside 0..999999")
    if a.exe:
        run(a.exe.resolve(), a.raw, a.inventory, a.mode, a.seed, a.smoke)
    report = validate(a.raw, a.inventory, a.mode, a.seed, a.smoke)
    a.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"lot71-{a.mode} seed={a.seed} smoke={a.smoke} cases={len(report['results'])}")


if __name__ == "__main__":
    main()
