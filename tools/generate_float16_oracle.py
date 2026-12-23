#!/usr/bin/env python3
"""Independent bit oracle: Python struct binary16 and numeric BF16 nearest neighbor."""
from bisect import bisect_left
import csv
import math
from pathlib import Path
import random
import struct

out = Path(__file__).resolve().parents[1] / "tests/fixtures/float16_oracle.csv"
def f32(bits):
    return struct.unpack(">f", struct.pack(">I", bits))[0]

def bits32(value):
    return int.from_bytes(struct.pack(">f", value), "big")

bvals = [f32(i << 16) for i in range(0x7f80)] + [math.ldexp(1.0, 128)]

def expected(bits):
    x = f32(bits)
    sign = (bits >> 16) & 0x8000
    if math.isnan(x):
        return sign | 0x7e00, sign | 0x7fc0
    try:
        h = int.from_bytes(struct.pack(">e", x), "big")
    except OverflowError:
        h = sign | 0x7c00
    if math.isinf(x):
        return h, sign | 0x7f80
    mag = abs(x)
    idx = bisect_left(bvals, mag)
    if idx and bvals[idx] != mag:
        lower = mag - bvals[idx-1]
        upper = bvals[idx] - mag
        if lower < upper or (lower == upper and idx % 2):
            idx -= 1
    return h, sign | idx

# Midpoints, immediate neighbors, exponent boundaries and random FP32 payloads.
rng = random.Random(3901526)
cases = {0, 0x80000000, 0x7f800000, 0xff800000, 0x7f800001,
         0xff800001, 0x7fc00000, 0xffc00000, 0x7f7fffff, 0xff7fffff}
for exp in range(-25, 16):
    for mant in (0,1,13,511,1022,1023):
        midpoint = math.ldexp(1.0 + (mant+0.5)/1024, exp) if exp >= -14 else math.ldexp(0.5, -24)
        bits = bits32(midpoint)
        for delta in (-1,0,1):
            cases.update((bits+delta,(bits+delta)|0x80000000))
for hi in range(0,0x7f80,29):
    for low in (0,0x7fff,0x8000,0x8001,0xffff):
        bits=(hi<<16)|low
        cases.update((bits,bits|0x80000000))
cases.update(rng.getrandbits(32) for _ in range(1024))
with out.open("w", newline="") as file:
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(("f32_bits", "f16_bits", "bf16_bits"))
    for bits in sorted(cases):
        half,bf = expected(bits)
        writer.writerow((f"{bits:08x}", f"{half:04x}", f"{bf:04x}"))
print(f"{len(cases)} independent FP32 inputs")
