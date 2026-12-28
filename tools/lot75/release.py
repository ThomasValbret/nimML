#!/usr/bin/env python3
"""Pair independent release processes, compare complete outputs, replay receipts."""
import argparse
import hashlib
import json
import re
import struct
import subprocess
import tempfile
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median

BASE = "034b581048d5ac4de1626b0b7d1cbd757a339eb4"
LOGITS = 97 * 128


def schedule(tip, seed, smoke):
    assert re.fullmatch("[0-9a-f]{40}", tip) and tip != BASE
    products = ("native", "precise")
    reverse = seed // 2 % 2
    for start in range(1 if smoke else 4):
        for i in range(2):
            product = products[i ^ reverse ^ (start % 2)]
            pair = (BASE, tip) if (start + reverse + i) % 2 == 0 else (tip, BASE)
            yield start, product, pair


def measure(args):
    with tempfile.TemporaryDirectory(dir=args.run) as tmp, args.file.open("w") as log:
        expected = {}
        for start, product, pair in schedule(args.tip, args.seed, args.smoke):
            for revision in pair:
                dest = Path(tmp) / "logits.bin"
                proc = subprocess.run(
                    [args.run / revision / "model", str(args.seed), str(args.threads),
                     product, "2" if args.smoke else "6", dest],
                    check=True, text=True, stdout=subprocess.PIPE)
                data = dest.read_bytes()
                dest.unlink()
                assert len(data) == LOGITS * 4
                assert all(isfinite(x) for x in struct.unpack(f"={LOGITS}f", data))
                assert data == expected.setdefault(product, data), (revision, start, product)
                record = json.loads(proc.stdout)
                record.update(sha=revision, start=start,
                              logits_sha256=hashlib.sha256(data).hexdigest())
                print(json.dumps(record, sort_keys=True), file=log, flush=True)


def validate(args):
    rows = [json.loads(line) for line in args.file.read_text().splitlines()]
    grid = list(schedule(args.tip, args.seed, args.smoke))
    assert len(rows) == len(grid) * 2
    ratios = defaultdict(lambda: defaultdict(list))
    outputs, allocations = {}, {}
    for index, (start, product, pair) in enumerate(grid):
        by_revision = {}
        for pos, revision in enumerate(pair):
            row = rows[2*index + pos]
            assert (row["sha"], row["start"], row["product"]) == (revision, start, product)
            assert (row["seed"], row["prefill_threads"], row["decode_threads"]) == (
                args.seed, args.threads, 2)
            digest = row["logits_sha256"]
            assert re.fullmatch("[0-9a-f]{64}", digest)
            assert digest == outputs.setdefault(product, digest)
            n = row["allocations"]
            assert type(n) is int and n > 0 and n == allocations.setdefault(product, n)
            for phase in ("prefill_ns", "decode_ns"):
                times = row[phase]
                assert len(times) == (2 if args.smoke else 6)
                assert all(type(x) is int and x > 0 for x in times)
            by_revision[revision] = row
        for phase in ("prefill_ns", "decode_ns"):
            old, new = (by_revision[rev][phase] for rev in (BASE, args.tip))
            label = phase.removesuffix("_ns")
            ratios[product][f"{label}_cold"].append(old[0]/new[0])
            ratios[product][f"{label}_warm"].append(median(old[1:])/median(new[1:]))
    summary = {}
    for product, phases in ratios.items():
        summary[product] = {
            "logits_sha256": outputs[product], "allocations": allocations[product],
            "speedup_over_70": {k: {"median": median(v), "pairs": v}
                                for k, v in phases.items()}}
    return {"base": BASE, "candidate": args.tip, "seed": args.seed, "smoke": args.smoke,
            "prefill_threads": args.threads, "decode_threads": 2, "processes": len(rows),
            "logits_per_session": LOGITS, "results": summary}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for qualification")
    parser = argparse.ArgumentParser()
    parser.add_argument("threads", type=int, choices=(2, 8))
    parser.add_argument("seed", type=int)
    parser.add_argument("tip")
    parser.add_argument("file", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.run:
        measure(args)
    print(json.dumps(validate(args), indent=2, sort_keys=True))
