#!/usr/bin/env python3
"""Compare FP32 observations against an independent fixture; no ML dependencies.

Pair exact case/tensor/index keys. Count repeated Nim variants separately from
unique PyTorch observations. ULP means distance from the correctly rounded
FP32 oracle, not the number of bits lost relative to a double.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import struct
from collections import defaultdict
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/neural_reference.json"
ATOL = RTOL = 3e-5
# Reporting floor only, not a correctness tolerance. Tiny residuals from the
# FP64 analytical oracle (e.g. softmax shift invariance) inflate ratios.
NEAR_ZERO = 1e-12


def fp32_bits(value):
    return struct.unpack(">I", struct.pack(">f", value))[0]


def fp32(value):
    return struct.unpack(">f", struct.pack(">f", value))[0]


def ordered_bits(value):
    bits = fp32_bits(value)
    magnitude = bits & 0x7fffffff
    return 0x80000000 - magnitude if bits & 0x80000000 else 0x80000000 + magnitude


def ulp_distance(actual, expected):
    return abs(ordered_bits(actual) - ordered_bits(expected))


def fixture_keys(data):
    reference, expanded, variant_base = {}, {}, {}
    for case in data["cases"]:
        base = case["name"]
        for field, values in case["expected"].items():
            if field in ("grads", "updated"):
                tensors = [(("param_grad" if field == "grads" else "updated_param") + str(i), t)
                           for i, t in enumerate(values)]
            elif field in ("y", "dx"):
                tensors = [("output" if field == "y" else "input_grad", values)]
            else:
                raise ValueError(f"unexpected tensor {field}")
            for tensor, obj in tensors:
                if math.prod(obj["shape"]) != len(obj["data"]):
                    raise ValueError(f"invalid reference shape {base}/{tensor}")
                for index, value in enumerate(obj["data"]):
                    key = (base, tensor, index)
                    if key in reference or not math.isfinite(value):
                        raise ValueError(f"invalid reference {key}")
                    reference[key] = float(value)
        if case["kind"] == "dense":
            variants = [f"{base}-{mode}-span{span}" for mode in ("dmManual", "dmAutograd")
                        for span in (-1, 0, 1, 2)]
        elif case["kind"] == "layernorm":
            variants = [f"{base}-{mode}" for mode in ("dmManual", "dmAutograd")]
        elif case["kind"] == "attention":
            variants = [f"{base}-akDense-tile0", f"{base}-akOnline-tile1", f"{base}-akOnline-tile3"]
        else:
            raise ValueError(f"unknown reference kind {case['kind']}")
        for variant in variants:
            if variant in variant_base:
                raise ValueError(f"duplicate variant {variant}")
            variant_base[variant] = base
            expanded.update({(variant, tensor, i): v for (b, tensor, i), v in reference.items() if b == base})
    if len(reference) != 960 or len(expanded) != 5340 or len(variant_base) != 50:
        raise ValueError("fixture coverage changed: update the precision contract deliberately")
    return reference, expanded, variant_base


def load_observations(path, expected, nim=False):
    actual = {}
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"case", "tensor", "index", "actual", "expected"}
        if nim:
            required |= {"passed"}
        if not required <= set(reader.fieldnames or ()):
            raise ValueError(f"missing columns in {path}")
        for row in reader:
            key = row["case"], row["tensor"], int(row["index"])
            if key not in expected or key in actual:
                raise ValueError(f"unknown or duplicate observation {key}")
            v, ref = float(row["actual"]), expected[key]
            if not math.isfinite(v) or not math.isfinite(float(row["expected"])):
                raise ValueError(f"nonfinite observation {key}")
            # Nim's decimal rendering of its binary64 values may differ by
            # one final decimal digit; the immutable fixture is authoritative.
            if not math.isclose(float(row["expected"]), ref, rel_tol=2e-15, abs_tol=0.0):
                raise ValueError(f"reference drift {key}")
            # Validate that the observed value really represents binary32.
            # Allow round-trip decimal rendering only, not hidden FP64 input.
            rounded = fp32(v)
            if not math.isclose(v, rounded, rel_tol=2e-15, abs_tol=0.0):
                raise ValueError(f"non-FP32 observation {key}: {v}")
            if abs(rounded-ref) > ATOL + RTOL*abs(ref) or (nim and row["passed"] != "1"):
                raise ValueError(f"failed numerical contract {key}")
            actual[key] = rounded
    if actual.keys() != expected.keys():
        raise ValueError(f"incomplete coverage: {len(actual)}/{len(expected)}")
    return actual


def metrics(values):
    # values: (actual, mathematical oracle) pairs, nonempty.
    abs_errors = [abs(a-e) for a, e in values]
    relative = [abs(a-e)/abs(e) for a, e in values if e != 0.0]
    ulps = sorted(ulp_distance(a, e) for a, e in values)
    near = [(a,e) for a,e in values if abs(e) <= NEAR_ZERO]
    regular = [(a,e) for a,e in values if abs(e) > NEAR_ZERO]
    regular_ulps = sorted(ulp_distance(a,e) for a,e in regular)
    return {
        "values": len(values),
        "max_abs": max(abs_errors),
        "mean_abs": math.fsum(abs_errors)/len(values),
        "rmse": math.sqrt(math.fsum(e*e for e in abs_errors)/len(values)),
        "max_relative_nonzero": max(relative, default=None),
        "relative_zero_excluded": len(values)-len(relative),
        "max_ulp": ulps[-1],
        "p95_ulp": ulps[math.ceil(0.95*len(ulps))-1],
        "mean_ulp": math.fsum(ulps)/len(ulps),
        "correctly_rounded": ulps.count(0),
        "near_zero": {
            "reference_abs_threshold": NEAR_ZERO,
            "values": len(near),
            "max_abs": max((abs(a-e) for a,e in near), default=None),
        },
        "non_near_zero": {
            "values": len(regular),
            "max_relative": max((abs(a-e)/abs(e) for a,e in regular), default=None),
            "max_ulp": max(regular_ulps, default=None),
            "p95_ulp": regular_ulps[math.ceil(0.95*len(regular_ulps))-1] if regular_ulps else None,
            "correctly_rounded": regular_ulps.count(0),
        },
    }


def compare(fixture, nim_path, torch_path=None, detail_path=None):
    raw = Path(fixture).read_bytes()
    refs, expanded, mappings = fixture_keys(json.loads(raw))
    nim = load_observations(nim_path, expanded, nim=True)
    torch = load_observations(torch_path, refs) if torch_path else None
    groups = defaultdict(list)
    for key in sorted(nim):
        groups[key[0]].append(key)
    out = {
        "schema": 1, "fixture_sha256": hashlib.sha256(raw).hexdigest(),
        "reference": "independent NumPy FP64 analytic fixture",
        "comparison": "FP32 compute and output; mixed operands rounded with STE, not native autocast",
        "ulp_definition": "integer distance to the binary32 rounding of the FP64 fixture; signed zeros unified",
        "near_zero_note": "relative/ULP distances near zero can be huge due to cancellation and FP64 oracle residuals; report abs errors too",
        "nim": metrics([(nim[k], expanded[k]) for k in sorted(nim)]),
        "variants": {},
    }
    if torch is not None:
        out["torch_unique"] = metrics([(torch[k], refs[k]) for k in sorted(torch)])
    rows = []
    aggregate = {"nim_closer": 0, "torch_closer": 0, "tie": 0}
    for variant, keys in groups.items():
        stats = {"case": mappings[variant], "nim": metrics([(nim[k], expanded[k]) for k in keys])}
        if torch is not None:
            paired = [(torch[(mappings[variant], k[1], k[2])], expanded[k]) for k in keys]
            stats["torch"] = metrics(paired)
            counts = {k: 0 for k in aggregate}
            for k, (t, ref) in zip(keys, paired, strict=True):
                a = nim[k]
                ne, te = abs(a-ref), abs(t-ref)
                outcome = "nim_closer" if ne < te else "torch_closer" if te < ne else "tie"
                counts[outcome] += 1
                aggregate[outcome] += 1
                rows.append([*k, mappings[variant], ref, a, t, ne, te,
                             ulp_distance(a, ref), ulp_distance(t, ref), outcome])
            stats["paired_absolute_error"] = counts
        out["variants"][variant] = stats
    if torch is not None:
        out["paired_absolute_error"] = aggregate
        out["torch_repeated_for_matching_variants"] = metrics([
            (torch[(mappings[k[0]], k[1], k[2])], expanded[k]) for k in sorted(nim)])
        if detail_path:
            path = Path(detail_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["variant","tensor","index","case","reference_fp64","nim_fp32",
                                 "torch_fp32","nim_abs_error","torch_abs_error","nim_ulp","torch_ulp","closer"])
                writer.writerows(rows)
    elif detail_path:
        raise ValueError("paired detail requires actual FP32 PyTorch observations")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("--nim", type=Path, required=True)
    parser.add_argument("--torch", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--detail", type=Path)
    args = parser.parse_args()
    report = compare(args.fixture, args.nim, args.torch, args.detail)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False, sort_keys=True)+"\n")
    print("Nim FP32:", json.dumps(report["nim"], sort_keys=True))
    if args.torch:
        print("PyTorch FP32 (unique):", json.dumps(report["torch_unique"], sort_keys=True))
        print("Paired absolute errors:", report["paired_absolute_error"])


if __name__ == "__main__":
    main()
