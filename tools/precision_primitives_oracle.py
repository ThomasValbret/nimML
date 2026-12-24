#!/usr/bin/env python3
"""Independent exact-rational / high-precision reference, no ML dependencies."""
import argparse
import json
import math
import random
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/precision_primitives.json"


def reference(x, y):
    fractions = list(map(Fraction.from_float, x))
    mean = sum(fractions) / len(x)
    variance = sum((v - mean) ** 2 for v in fractions) / len(x)
    # A separate binary64 product followed by exact summation, not FMA.
    dot = sum(Fraction.from_float(a * b) for a, b in zip(x, y, strict=True))
    with localcontext() as ctx:
        ctx.prec = 100
        d = list(map(Decimal.from_float, x))
        peak = max(d)
        lse = peak + sum((a - peak).exp() for a in d).ln()
    return dict(sum=float(sum(fractions)), dot=float(dot), mean=float(mean),
                variance=float(variance), logsumexp=float(lse))


def make():
    rng = random.Random(4501)
    pairs = [
        ([1e16, 1., -1e16], [1., 1., 1.]),
        ([1e12 + i * .125 for i in range(-16, 17)], [1.] * 33),
        ([1000., 999., 998., -1000.], [1., -2., 3., 4.]),
        ([-1000., -1001., -1002.], [1., 2., 3.]),
        ([0.] * 7, [1.] * 7),
        ([1.25], [-3.]),
        ([1e-100, -1e-100, 1e-110], [1., 1., 2.]),
    ]
    for n in (3, 5, 17, 127, 521):
        for power in (-15, 0, 15):
            x = [math.ldexp(rng.uniform(-1, 1), power + rng.randrange(-8, 8)) for _ in range(n)]
            y = [rng.uniform(-1, 1) for _ in x]
            pairs.append((x, y))
    return {"schema": 1, "oracle": "Fraction exact sum and rounded product; Decimal 100-digit logsumexp", "cases": [
        {"x": x, "y": y, "reference": reference(x, y)} for x, y in pairs
    ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true")
    args = parser.parse_args()
    expected = json.dumps(make(), allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
    if args.generate:
        FIXTURE.write_text(expected)
    else:
        if FIXTURE.read_text() != expected:
            raise SystemExit("precision primitive fixture drift")
        print("PASS independent reference, 22 cases")


if __name__ == "__main__":
    main()
