#!/usr/bin/env python3
"""Replay all shapes and all rounds. One vote per (ISA, height, width, ring)."""
import csv
import json
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import median

WIDTHS = (31, 32, 33, 39, 47, 48, 63, 64, 65, 72, 80, 95, 96, 112, 113, 127,
          128, 129, 144, 192, 193, 255, 256, 384, 511, 512, 513, 768, 1023, 1024, 1025)
HEIGHTS = (2, 3, 4, 8, 16, 64, 128, 512)


def validate(mode, samples, guards):
    if not __debug__:
        raise RuntimeError("Enable assertions for qualification")
    assert mode in ("bias", "gradient")
    grad = int(mode == "gradient")
    lines = guards.read_text().splitlines()
    expected = [f"{isa} guard page PASS 2310 calls" for isa in ("avx2", "avx512")]
    assert lines in (expected[:1], expected)
    isas = [line.split()[0] for line in lines]
    elapsed = defaultdict(list)
    with samples.open() as stream:
        reader = csv.reader(stream)
        header = next(reader)
        assert header[:-2] == "isa,grad,rows,cols,ring,round,calls,lot74".split(",")
        assert sorted(header[-2:]) == ["asm", "intrinsics"]
        selected_asm = header[-1] == "asm"
        assert not (grad and selected_asm)
        for isa, *values in reader:
            effect, rows, cols, ring, rnd, calls, old, other, actual = map(int, values)
            key = isa, rows, cols, ring
            assert effect == grad and rnd == len(elapsed[key])
            assert calls == 240000 // (rows * cols + 32) + 16
            assert min(old, other, actual) > 0
            elapsed[key].append((old/actual, other/actual if selected_asm else actual/other))
    assert set(elapsed) == set(product(isas, HEIGHTS, WIDTHS, (1, 16)))
    groups = defaultdict(list)
    for (isa, _, cols, ring), values in elapsed.items():
        assert len(values) == 12
        lanes = 8 if isa == "avx2" else 16
        limit = 1024 if grad else (128 if isa == "avx2" else 512)
        path = "control"
        if 4 * lanes < cols <= limit:
            path = "partial" if cols % lanes else "complete"
        item = tuple(map(median, zip(*values)))
        for key in (path, f"{path}_ring{ring}"):
            groups[f"{isa}_{key}"].append(item)
        if path != "control":
            groups[f"{isa}_eligible"].append(item)
    result = {"mode": mode, "selected": header[-1], "cases": len(elapsed), "rounds": 12, "ratios": {}}
    for key, items in sorted(groups.items()):
        selected, forced = zip(*items)
        result["ratios"][key] = {
            "n": len(items), "production_over_74": median(selected),
            "asm_over_intrinsics": median(forced),
            "production_faster": sum(speed > 1 for speed in selected),
            "below_0.95": sum(speed < .95 for speed in selected),
        }
    return result


if __name__ == "__main__":
    print(json.dumps(validate(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])), indent=2))
