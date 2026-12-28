#!/usr/bin/env python3
"""Replay and reject corrupt timings, coverage, votes and warm decisions."""
import copy
import json
import sys
import tempfile
from pathlib import Path
from measure import KERNELS, validate


def test(mode, seed, file, smoke):
    raw = Path(file + ".jsonl")
    inventory = Path(file + "-backends.txt")
    summary = validate(raw, inventory, mode, seed, smoke)
    assert (json.dumps(summary, indent=2) + "\n").encode() == Path(file + "-summary.json").read_bytes()
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    rejected = []
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "changed.jsonl"

        def reject(label, sample):
            path.write_text("".join(json.dumps(row) + "\n" for row in sample))
            try:
                validate(path, inventory, mode, seed, smoke)
            except AssertionError:
                rejected.append(label)
            else:
                raise RuntimeError("accepted " + label)

        def change(label, operation, index=0):
            sample = copy.deepcopy(rows)
            operation(sample[index])
            reject(label, sample)

        reject("missing case", rows[:-1])
        reject("duplicate", [*rows, rows[0]])
        change("seed", lambda r: r.update(seed=seed+1))
        if mode in KERNELS:
            change("kernel", lambda r: r.update(op="invalid"))
            change("width", lambda r: r.update(width=0))
            change("pair", lambda r: r["runs"].pop())
            change("order", lambda r: r["runs"][0].__setitem__(0, 3))
            change("time", lambda r: r["runs"][0].__setitem__(1, 0))
        else:
            change("logits", lambda r: r.update(logits=""))
            change("head", lambda r: r["runs"][1]["projection"].pop())
            change("duration", lambda r: r["runs"][1]["ns"].__setitem__(0, 0))
            change("warm tasks", lambda r: r["runs"][1]["projection"][4].__setitem__(3, 0))
            change("attention", lambda r: r["runs"][1]["chunks"].__setitem__(0, 0))
            change("allocations", lambda r: r["runs"][1].update(allocs=42))
            active = next(i for i, r in enumerate(rows) if r["tasks"][2])
            change("ISA samples", lambda r: r["isa_trials"].pop(), active)
            change("round order", lambda r: r["tasks"][2].reverse(), active)
            change("missing sample", lambda r: r["tasks"][3].pop(), active)
            change("trial duration", lambda r: r["tasks"][2][3].update(ns=0), active)

            def corrupt_vote(r):
                for run in r["runs"]:
                    for j in (4, 10):
                        p = run["projection"][j]
                        p[3] = 3-p[3]
            change("wrong vote", corrupt_vote, active)
    print("PASS replay and rejected", len(rejected), "alterations for", mode)


if __name__ == "__main__":
    test(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4:] == ["--smoke"])
