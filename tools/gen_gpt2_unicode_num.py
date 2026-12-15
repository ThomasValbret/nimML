#!/usr/bin/env python3
"""Regenerate src/nimml/nlp/gpt2_unicode_num.nim (Unicode \\p{N} ranges). Requires: regex."""
from __future__ import annotations

from pathlib import Path

import regex as re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "src/nimml/nlp/gpt2_unicode_num.nim"


def main() -> None:
    nums = [cp for cp in range(0x110000) if re.match(r"\p{N}", chr(cp))]
    ranges: list[tuple[int, int]] = []
    start = prev = nums[0]
    for c in nums[1:]:
        if c == prev + 1:
            prev = c
        else:
            ranges.append((start, prev))
            start = prev = c
    ranges.append((start, prev))
    lines = [
        "## Auto-generated Unicode \\p{N} ranges for GPT-2 pre-tokenizer.",
        "## Do not edit by hand; regenerate via tools/gen_gpt2_unicode_num.py.",
        f"const Gpt2NumberRanges*: array[{len(ranges)}, tuple[lo, hi: int]] = [",
    ]
    for i, (a, b) in enumerate(ranges):
        comma = "," if i + 1 < len(ranges) else ""
        lines.append(f"  (lo: {a}, hi: {b}){comma}")
    lines.append("]")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(ranges)} ranges → {OUT}")


if __name__ == "__main__":
    main()
