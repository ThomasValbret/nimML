#!/usr/bin/env python3
"""Reject corrupt or partial evidence without repeating a measurement."""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import release
import rows


def reject(fn, *args):
    try:
        fn(*args)
    except (AssertionError, ValueError):
        return
    raise AssertionError("corrupt evidence was accepted")


def check_release(path, folder):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    first = records[0]
    dest = folder / "test.jsonl"
    args = SimpleNamespace(threads=first["prefill_threads"], seed=first["seed"],
                           tip=next(r["sha"] for r in records if r["sha"] != release.BASE),
                           file=dest, smoke=len(first["decode_ns"]) == 2)

    def save(values):
        dest.write_text("".join(json.dumps(r) + "\n" for r in values))
    save(records)
    release.validate(args)
    save(records[:-1])
    reject(release.validate, args)
    save([records[1], records[0], *records[2:]])
    reject(release.validate, args)
    for key, value in [("allocations", first["allocations"]+1),
                       ("logits_sha256", "0"*64), ("start", -1), ("decode_threads", 1),
                       ("prefill_ns", []), ("decode_ns", [0]*len(first["decode_ns"]))]:
        save([dict(first, **{key: value}), *records[1:]])
        reject(release.validate, args)


def check_rows(mode, path, guards, folder):
    lines = path.read_text().splitlines()
    dest = folder / "test.csv"
    rows.validate(mode, path, guards)
    reject(rows.validate, "bias" if mode == "gradient" else "gradient", path, guards)
    for values in (lines[:-1], lines + lines[-1:], [*lines[:1], *lines[2:]]):
        dest.write_text("\n".join(values) + "\n")
        reject(rows.validate, mode, dest, guards)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        if sys.argv[1] == "release":
            check_release(Path(sys.argv[2]), Path(work))
        else:
            check_rows(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(work))
    print("PASS replay and corrupted receipt checks", sys.argv[1])
