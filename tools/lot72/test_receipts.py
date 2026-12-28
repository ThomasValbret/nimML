#!/usr/bin/env python3
"""Prove a saved summary replays and that isolated comparisons reject drift."""
import copy
import json
import sys
import tempfile
from pathlib import Path
from measure import PAGES, validate


def test(mode, seed, file, smoke):
    raw = Path(file + ".jsonl")
    inventory = Path(file + "-backends.txt")
    report = validate(raw, inventory, mode, seed, smoke)
    assert (json.dumps(report, indent=2) + "\n").encode() == Path(file + "-summary.json").read_bytes()
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    rejected = []
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "altered.jsonl"

        def reject(label, sample):
            path.write_text("".join(json.dumps(row) + "\n" for row in sample))
            try:
                validate(path, inventory, mode, seed, smoke)
            except AssertionError:
                rejected.append(label)
            else:
                raise RuntimeError("accepted " + label)

        def change(label, operation):
            altered = copy.deepcopy(rows[0])
            operation(altered["runs"][1])
            reject(label, [altered] + rows[1:])

        reject("missing case", rows[:-1])
        reject("duplicate", [*rows, rows[0]])
        reject("seed", [dict(rows[0], seed=seed+1)] + rows[1:])
        change("order", lambda t: t.update(pos=42))
        change("arm", lambda t: t.update(arm="invalid"))
        change("allocation", lambda t: t.update(allocs=t["allocs"]+1))
        for field in ("half", "tail", "vector"):
            change(field, lambda t: t.update({field: t[field]+1}))
        if mode in PAGES:
            change("workers", lambda t: t.update(workers=t["workers"]+1))
            change("work estimate", lambda t: t.update(work=t["work"]+1))
            change("duration", lambda t: t.update(ns=0))
        else:
            reject("missing ISA evidence", [dict(rows[0], isa_trials=[])] + rows[1:])
            reject("vote mode", [dict(rows[0], vote=not rows[0]["vote"])] + rows[1:])
            change("pool", lambda t: t.update(chunks=t["chunks"]+1))
            change("missing token", lambda t: t["ns"].pop())
            change("duration", lambda t: t["ns"].__setitem__(0, 0))
            change("head", lambda t: t["projection"].pop())
            change("ISA", lambda t: t["projection"][1].__setitem__(2, -1))
            change("task count", lambda t: t["projection"][4].__setitem__(3, 3-t["projection"][4][3]))
    print("PASS exact summary and rejected", len(rejected), "alterations for", mode)


if __name__ == "__main__":
    test(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4:] == ["--smoke"])
