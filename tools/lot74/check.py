#!/usr/bin/env python3
"""Replay complete three-way local timings. Performance is not a CI assertion."""
import csv
import itertools
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def collect(path, bias):
    results = defaultdict(list)
    with path.open() as f:
        reader = csv.reader(f)
        header = next(reader)
        assert header[:2] == (["isa", "grad"] if bias else ["symbol", "case"])
        for row in reader:
            shape, measurements = row[:-5], list(map(int, row[-5:]))
            i, calls, old, intrinsic, actual = measurements
            names = 1 if bias else 2
            key = tuple(shape[:names]) + tuple(map(int, shape[names:]))
            assert i == len(results[key]) and min(measurements[1:]) > 0
            if bias:
                assert calls == 300000 // (key[2]*key[3] + 32) + 100
            elif key[0].startswith("nml_avx"):
                reps = 600000 // (key[2]+24) + 200
                assert calls == (reps//4 if key[1].startswith("add_bias") else reps)
            else:
                assert calls == (40000 if key[0].startswith("nml_compact_") else 60000) // key[2]
            results[key].append((old / actual, intrinsic / actual))
    assert results and all(len(reps) == 18 for reps in results.values())
    return {key: tuple(map(median, zip(*reps))) for key, reps in results.items()}


def validate(folder):
    if not __debug__:
        raise RuntimeError("Enable assertions for qualification")
    total = collect(folder / "total.csv", False)
    order = collect(folder / "order.csv", False)
    bias = collect(folder / "bias.csv", True)
    guards = (folder / "guards.txt").read_text().splitlines()
    assert guards in (["avx2 guard page PASS 1428 calls"],
                      ["avx2 guard page PASS 1428 calls", "avx512 guard page PASS 2772 calls"])
    isas = [line.split()[0] for line in guards]
    assert set(bias) == set(itertools.product(
        isas, (0, 1), (2, 3, 4, 5, 16, 64),
        (1, 2, 3, 4, 5, 7, 8, 11, 15, 16, 17, 23, 24, 31, 32, 33, 47, 48, 63, 64, 65, 95, 128),
        (1, 16)))
    expected = {(f"nml_{isa}_{op}_ps", op, n) for isa, op, n in itertools.product(
        isas, ("add", "sub", "mul", "scale", "add_bias_rows", "add_bias_rows_grad"),
        (1, 3, 7, 8, 11, 15, 16, 17, 23, 31, 32, 63, 64, 95, 120, 128, 136, 257, 511, 256, 768, 1023, 1024))}
    if len(isas) == 2:
        ops = {"dense": "grad_rows", "index": "grad_rows", "dot": "attn_scores",
               "query": "attn_query_grad", "grad": "attn_grad", "kv": "attn_kv_grad",
               "pair": "attn_kv_pair_grad", "compact": "attn_kv_compact_grad",
               "compactpair": "attn_kv_compact_pair_grad"}
        expected.update((f"nml_{ops[tag]}_avx512_{dtype}", tag, n)
                        for tag, dtype, n in itertools.product(ops, ("f32", "f64"), (16, 32, 64, 128)))
        half = "nml_compact_avx512h" if ("nml_compact_avx512h", "fp16", 16) in total else "nml_compact_avx512"
        expected.update((half if tag in ("fast16", "fp16") else "nml_compact_avx512", tag, k)
                        for tag, k in itertools.product(("fp16", "bf16", "fast16", "fastbf"), (16, 32, 64, 128, 256)))
    assert set(total) == set(order) == expected
    return total, order, bias


def report(folder):
    total, order, bias = validate(folder)
    pitches = defaultdict(list)
    with (folder / "stride.csv").open() as f:
        rows = csv.reader(f)
        next(rows)
        for row in rows:
            w, n, rep, packed, padded, extra = map(int, row)
            assert rep == len(pitches[w, n]) and min(packed, padded, extra) > 0
            pitches[w, n].append((packed/4096, padded/4096, extra/4096))
    widths = [8, 16] if any(k[0] == "avx512" for k in bias) else [8]
    assert set(pitches) == {(w, n) for w in widths for n in range(1, w+1)}
    assert all(len(seq) == 18 for seq in pitches.values())
    groups = defaultdict(list)
    for (isa, grad, h, n, ring), ratios in bias.items():
        w = 16 if isa == "avx512" else 8
        name = "gradient" if grad else "bias"
        if n <= 4*w:
            groups[f"{isa} {name}"].append(ratios)
            if n % w:
                groups[f"{isa} {name} partial"].append(ratios)
            if grad and w == 16 and n > 32 and h <= 4:
                groups["avx512 short wide gradient"].append(ratios)
        else:
            groups[f"{isa} {name} fallback"].append(ratios)
    for (sym, case, n), ratios in total.items():
        if sym.startswith("nml_avx"):
            if case.startswith("add_bias"):
                continue
            isa = sym.split("_")[1]
            kind = "partial" if n % (16 if isa == "avx512" else 8) else "full"
            groups[f"{isa} {case} {kind}"].append(ratios)
        else:
            dtype = sym.split("_")[-1] if "compact_avx" not in sym else ""
            groups[f"{case} {dtype}"].append(ratios)
            groups[f"order only {case} {dtype}"].append(order[sym, case, n])
    print("case,shapes,reference_over_current,intrinsics_over_current")
    for group, values in sorted(groups.items()):
        a, b = map(median, zip(*values))
        print(f"{group.strip()},{len(values)},{a:.4f},{b:.4f}")
    print("lanes,columns,packed_ns,vector_stride_ns,vector_plus_one_ns")
    for (w, n), values in sorted(pitches.items()):
        a, b, c = map(median, zip(*values))
        print(f"{w},{n},{a:.2f},{b:.2f},{c:.2f}")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
