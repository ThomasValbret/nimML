#!/usr/bin/env python3
"""Replay lot 73 kernel pairs and reconstruct both votes from real calls."""
import argparse
import hashlib
import itertools
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lot72.measure import ISA, MODEL_KEY, compare, expected, positive

KERNELS = ("splat", "order", "store", "all")
VOTES74 = ("vote2", "vote8")
MODES = (*KERNELS, "up", "down", "decode2", "decode8", "controls", *VOTES74)
ARCH = {1: "avx2", 2: "avx512", 3: "neon"}
KERNEL_KEY = ("arch", "dtype", "op", "k", "n")


def grid(mode, seed, backends, smoke):
    if mode in KERNELS:
        for be, dtype in itertools.product(backends[1:], ("f32", "f64")):
            arch = ARCH[ISA[be]]
            for k, n in [(64, 64), (128, 128), (512, 256), (512, 512), (512, 768), (768, 512)]:
                for op in ("native", "precise"):
                    yield arch, dtype, op, k, n
            for op in ("strict", "accurate", "ordered", "widen", "small", "kv"):
                if dtype == "f64" and op == "widen":
                    continue
                yield (arch, dtype, op, 120, 60) if op == "small" else (arch, dtype, op, 128, 64)
    elif mode == "controls":
        for d in (112, 120, 128, 136):
            yield d, "f32", "precise", 1, "backendAuto", 8, 0, "current"
        for d, dtype, product, size in [(512, "f32", "native", 16), (512, "f32", "precise", 64),
                                        (512, "f64", "native", 8), (512, "f64", "precise", 8),
                                        (768, "f32", "precise", 16)]:
            yield d, dtype, product, 2, "backendAuto", size, 0, "current"
        for be in backends[1:]:
            yield 512, "f32", "native", 2, be, 8, 0, "current"
    else:
        single = mode in ("up", "down")
        ceilings = [2, 8] if single else [int(mode[-1])]
        products = ["native"] if single else ["native", "precise"]
        for start, pre, product in itertools.product(range(1 if smoke else 3), ceilings, products):
            versions = ["prior", mode if single else "current"]
            if mode in VOTES74:
                versions = ["prior74", "current74"]
            if (seed//2 + start) % 2:
                versions.reverse()
            for train in versions:
                yield 512, "f32", product, pre, "backendAuto", 8, start, train


def collect(exe, raw, inventory, mode, seed, smoke):
    inventory.write_bytes(subprocess.check_output([exe, "--lot73-backends"]))
    duration = "smoke" if smoke else "full"
    with raw.open("wb") as target, tempfile.TemporaryDirectory() as tmp:
        if mode in KERNELS:
            subprocess.run([exe, exe.with_name(mode + ".so"), exe.with_name("current.so"),
                            mode, str(seed), duration], stdout=target, check=True)
            return
        reference = {}
        for case in grid(mode, seed, inventory.read_text().splitlines(), smoke):
            dest = Path(tmp) / "logits.bin"
            args = [exe, "--lot73-model", str(seed), *map(str, case), duration, dest]
            r = json.loads(subprocess.check_output(args))
            data = dest.read_bytes()
            dest.unlink()
            assert len(data) == (r["tokens"]+1)*128*(4 if r["dtype"] == "f32" else 8)
            # Same weights, page and arithmetic, across policies, pools and restarts.
            key = case[:3] + (case[5],)
            assert reference.setdefault(key, data) == data
            r["logits"] = hashlib.sha256(data).hexdigest()
            target.write((json.dumps(r, separators=(",", ":")) + "\n").encode())


def kernel(r, mode, smoke):
    arch, dtype, op, k, n = (r[name] for name in KERNEL_KEY)
    lanes = {"avx2": 4, "avx512": 8, "neon": 2}[arch]
    if dtype == "f32" and op in ("strict", "native"):
        lanes *= 2
    width = n if op in ("kv", "small") else lanes
    if op in ("native", "precise"):
        width *= 2 if arch == "avx2" else 4
    rows = {"strict": 4, "accurate": 2}.get(op, 1)
    assert r["mode"] == mode and r["width"] == width and r["rows"] == rows
    assert r["iters"] == (1 if smoke else max(2, 524288 // (k*n*rows)))
    assert len(r["runs"]) == (4 if smoke else 20)
    timings = [[], []]
    for i, (arm, ns) in enumerate(r["runs"]):
        assert arm == (r["seed"]//2 + i//2 + i%2) % 2 and positive(ns)
        timings[arm].append(ns)
    return compare(*timings)


def task_vote(trace, initial, unanimous=False):
    if not initial:
        assert trace == []
        return 1
    assert [s["tasks"] for s in trace] == [1, 2, 2, 1]*3 + [1, 2]
    assert all(positive(s["ns"]) for s in trace)
    a, b = [[s["ns"] for s in trace[2:] if s["tasks"] == task] for task in (3-initial, initial)]
    sustained = sum(u*1.07 < v for u, v in zip(a, b)) >= (6 if unanimous else 5) and all(
        median(a[i:i+3])*1.07 < median(b[i:i+3]) for i in [0, 3])
    return 3-initial if sustained else initial


def votes(r, projection):
    d, dtype, prod, _, be, _, _, train = (r[f] for f in MODEL_KEY)
    incumbent = "current" if train in ("prior74", "current74") else train
    shapes = [(d, d), (d, d//2), (d, d//2), (d, d), (d, d*3//2), (d*3//2, d)]*2 + [(d, 128)]
    assert len(projection) == len(r["isa_trials"]) == 13 and len(r["tasks"]) == 4
    assert projection[:6] == projection[6:12] and projection[0] == projection[3] and projection[1] == projection[2]
    for j, (k, n, isa, tasks, initial, small, kv) in enumerate(projection):
        assert (k, n) == shapes[j]
        target = dtype == "f32" and d == 512 and (
            (prod == "precise" and j % 6 in (1, 2)) or
            (prod == "native" and j < 12 and (j % 6 in (0, 3) or
             (j % 6 == 4 and incumbent in ("up", "current")) or
             (j % 6 == 5 and incumbent in ("down", "current")))))
        trials = r["isa_trials"][j]
        if j == 12 and k*n < 16384:
            # The tied head is transposed, outside the short dense kernel.
            assert trials == [] and [isa, tasks, initial, small, kv] == [0]*5
            continue
        if be == "backendAuto" and r["isa"] == 2 and k*n >= 65536:
            narrow, wide = trials
            assert len(narrow) == len(wide) == 3 and all(map(positive, narrow+wide))
            count = sum(x*1.05 < y for x, y in zip(narrow, wide))
            prefer = count >= (3 if target else 2) and median(narrow)*1.05 < median(wide)
            assert isa == (1 if prefer else 2)
        else:
            assert trials == [] and isa == r["isa"]
        fixed = prod == "precise" and (k, n) == (128, 64)
        assert kv == (n if fixed else 0)
        assert small == (n if prod == "precise" and k*n < 16384 and not fixed and j < 12 else 0)
        if j == 12:
            assert tasks == 1 and not initial
            continue
        index = (0, 1, 1, 0, 2, 3)[j % 6]
        pair = prod == "precise" or dtype == "f64"
        active = r["dec"] == 2 and (k*n >= 262144 or (pair and k*n == 131072))
        assert initial == ((1 if target and isa == 2 else 2) if active else 0)
        strict = train == "current74" and isa == 2 and (
            index == 0 or (prod == "native" and index in (2, 3)))
        assert tasks == task_vote(r["tasks"][index], initial, strict)


def model(r, smoke, avx2):
    d, dtype, _, _, _, page, _, _ = (r[f] for f in MODEL_KEY)
    n = 24 if smoke else 96
    dec = 1 if d < 256 else 2
    assert r["tokens"] == n and r["dec"] == dec
    assert len(r["runs"]) == (2 if smoke else 4)
    projected = r["runs"][0]["projection"]
    votes(r, projected)
    chunks = [expected(r["isa"], dtype, d//4, page, 33+i, "current", dec, avx2)[3] for i in range(n)]
    times = []
    for i, t in enumerate(r["runs"]):
        assert t["rep"] == i and t["projection"] == projected
        assert t["allocs"] == 40*n + 4*((31+n)//page - 31//page)
        assert t["chunks"] == chunks and positive(t["prefill"])
        assert len(t["ns"]) == n and all(map(positive, t["ns"]))
        times.append(sum(t["ns"]))
    return dict(cold_ns=times[0], warm_ns=median(times[1:]), tasks=[p[3] for p in projected],
                isa=[p[2] for p in projected], logits=r["logits"])


def validate(raw, inventory, mode, seed, smoke=False):
    if not __debug__:
        raise RuntimeError("Enable assertions for qualification")
    backends = inventory.read_text().splitlines()
    assert backends in (["backendAuto", "backendAvx2"], ["backendAuto", "backendAvx2", "backendAvx512"],
                        ["backendAuto", "backendNeon"])
    expected_cases = list(grid(mode, seed, backends, smoke))
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    assert len(rows) == len(expected_cases)
    results, hashes = [], {}
    for r, case in zip(rows, expected_cases):
        fields = KERNEL_KEY if mode in KERNELS else MODEL_KEY
        assert r["seed"] == seed and tuple(r[f] for f in fields) == case
        if mode in KERNELS:
            summary = kernel(r, mode, smoke)
        else:
            assert r["isa"] == ISA.get(r["backend"], ISA[backends[-1]])
            assert len(r["logits"]) == 64 and len(bytes.fromhex(r["logits"])) == 32
            assert hashes.setdefault(case[:3]+(case[5],), r["logits"]) == r["logits"]
            summary = model(r, smoke, "backendAvx2" in backends)
        results.append({**dict(zip(fields, case)), **summary})
    groups = []
    if not smoke and mode not in (*KERNELS, "controls"):
        for key in sorted({(x["pre"], x["product"], x["train"]) for x in results}):
            entries = [x for x in results if (x["pre"], x["product"], x["train"]) == key]
            assert [x["restart"] for x in entries] == [0, 1, 2]
            patterns = {tuple(x["tasks"]) for x in entries}
            groups.append(dict(pre=key[0], product=key[1], train=key[2],
                               task_patterns=len(patterns), up_patterns=len({p[4] for p in patterns}),
                               down_patterns=len({p[5] for p in patterns}),
                               isa_patterns=len({tuple(x["isa"]) for x in entries}),
                               warm_ns=median(x["warm_ns"] for x in entries)))
    return dict(schema=1, mode=mode, seed=seed, smoke=smoke, backends=backends, results=results, restarts=groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("seed", type=int)
    for name in ("raw", "inventory", "report"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.exe:
        collect(args.exe.resolve(), args.raw, args.inventory, args.mode, args.seed, args.smoke)
    report = validate(args.raw, args.inventory, args.mode, args.seed, args.smoke)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    lot = 74 if args.mode in VOTES74 else 73
    print(f"lot{lot}-{args.mode} seed={args.seed} smoke={args.smoke} cases={len(report['results'])}")
