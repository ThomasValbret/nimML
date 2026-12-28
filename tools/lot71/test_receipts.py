#!/usr/bin/env python3
"""Replay each isolated result and exercise the fail-closed paths on a copy."""
import copy
import json
import sys
import tempfile
from pathlib import Path

from measure import choice, validate


def test(mode, seed, prefix, smoke):
    raw = Path(prefix + ".jsonl")
    inventory = Path(prefix + "-backends.txt")
    report = Path(prefix + "-summary.json")
    original = validate(raw, inventory, mode, seed, smoke)
    assert report.read_bytes() == (json.dumps(original, indent=2) + "\n").encode()
    assert choice([{"tasks": (1, 2, 2, 1)[i % 4], "ns": 100}
                   for i in range(14)], 1) == 1
    for target in (1, 2):
        votes = [{"tasks": t, "ns": 80 if t == target else 100}
                 for t in (1, 2, 2, 1)*3 + (1, 2)]
        assert choice(votes, 3-target) == target
        votes[2]["ns"] = votes[3]["ns"] = 100
        votes[4]["ns"] = votes[5]["ns"] = 100
        assert choice(votes, 3-target) == 3-target
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    rejected = []
    with tempfile.TemporaryDirectory() as work:
        altered = Path(work) / "tampered.jsonl"

        def reject(label, sample):
            altered.write_text("".join(json.dumps(r) + "\n" for r in sample))
            try:
                validate(altered, inventory, mode, seed, smoke)
            except AssertionError:
                rejected.append(label)
            else:
                raise RuntimeError("accepted " + label)

        def mutate(label, change):
            changed = copy.deepcopy(rows[0])
            change(changed)
            reject(label, [changed] + rows[1:])

        reject("missing case", rows[:-1])
        reject("duplicate", [*rows, rows[0]])
        mutate("seed", lambda r: r.update(seed=seed+1))
        mutate("missing run", lambda r: r["runs"].pop())
        if mode == "pool":
            mutate("future arrival", lambda r: r["runs"][0].update(arrival=[10**15]))
            mutate("order", lambda r: r["runs"][0].update(pos=1))
        elif mode == "tail":
            mutate("wrong order", lambda r: r["runs"][0].update(pos=1))
            mutate("wrong mask coverage", lambda r: r["runs"][0].update(small=999))
        else:
            mutate("arm", lambda r: r["runs"][1].update(arm="train"))
            mutate("missing head", lambda r: r["runs"][1]["projection"].pop())
            mutate("allocations", lambda r: r["runs"][1].update(allocs=[1, 1]))
            mutate("shape", lambda r: r["runs"][1]["projection"][0].__setitem__(1, 7))
            mutate("invalid latency", lambda r: r["runs"][1].update(first=-1))
            if mode != "small" and rows[0]["trials"][0]:
                mutate("missing vote", lambda r: r["trials"][0].pop())
                mutate("reversed vote", lambda r: r["trials"][0][0].update(tasks=2))

                def cross_effect(r):
                    # An unintended change to the up projection in a forced
                    # Q or K/V comparison must fail even within the budget.
                    target = "q2" if mode == "native" else "kv2"
                    forced = next(x for x in r["runs"] if x["arm"] == target)
                    p = forced["projection"][4]
                    p[3] = 3-p[3]
                mutate("second projection changed", cross_effect)
            if mode == "small":
                mutate("unexpected SIMD path", lambda r: r["runs"][1]["projection"][1].__setitem__(5, 1))
    print("PASS exact summary and rejected", len(rejected), "alterations for", mode)


if __name__ == "__main__":
    test(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4:] == ["--smoke"])
