#!/usr/bin/env python3
"""Fast, offline contract tests; no PyTorch, NumPy or Nim needed."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from neural_precision import FIXTURE, compare, fixture_keys, fp32, load_observations, ulp_distance


class PrecisionContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.refs, cls.expanded, cls.variants = fixture_keys(json.loads(FIXTURE.read_text()))

    def write(self, path, values, *, nim=False, mutate=None):
        with path.open("w", newline="") as out:
            w = csv.writer(out)
            w.writerow(["case", "tensor", "index", "actual", "expected"] + (["passed"] if nim else []))
            for i, (k, ref) in enumerate(values.items()):
                row = [*k, fp32(ref), ref] + (["1"] if nim else [])
                if mutate and i == 0:
                    row = mutate(row)
                    if row is None:
                        continue
                w.writerow(row)

    def test_exact_coverage(self):
        self.assertEqual((len(self.refs), len(self.expanded), len(self.variants)), (960, 5340, 50))

    def test_ulp_known_and_signed_zero(self):
        self.assertEqual(ulp_distance(-30.415040969848633, -30.4150390625), 1)
        self.assertEqual(ulp_distance(-0.0, 0.0), 0)
        self.assertEqual(ulp_distance(1.0, 1.0 + 2**-23), 1)
        self.assertEqual(ulp_distance(-1.0, -1.0 - 2**-23), 1)
        self.assertEqual(ulp_distance(-2**-149, 2**-149), 2)

    def test_tied_ideal_observations(self):
        with tempfile.TemporaryDirectory() as d:
            n, t, detail = (Path(d)/x for x in ("nim.csv", "torch.csv", "paired.csv"))
            self.write(n, self.expanded, nim=True)
            self.write(t, self.refs)
            result = compare(FIXTURE, n, t, detail)
            self.assertEqual(result["nim"]["correctly_rounded"], 5340)
            self.assertEqual(result["torch_unique"]["correctly_rounded"], 960)
            self.assertEqual(result["paired_absolute_error"], {"nim_closer":0,"torch_closer":0,"tie":5340})
            with detail.open() as f:
                self.assertEqual(sum(1 for _ in f), 5341)
            self.assertNotIn("torch_unique", compare(FIXTURE, n))

    def test_missing_and_invalid_records(self):
        with tempfile.TemporaryDirectory() as d:
            t = Path(d)/"torch.csv"
            for bad in (
                lambda row: None,
                lambda row: [*row[:3], float("nan"), row[4]],
                lambda row: [*row[:3], row[3], 123.0],
                lambda row: ["unknown", *row[1:]],
                lambda row: [*row[:3], row[3]+1e-12, row[4]],
            ):
                self.write(t, self.refs, mutate=bad)
                with self.assertRaises(ValueError):
                    load_observations(t, self.refs)
            self.write(t, self.refs)
            with t.open("a") as out:
                row = next(iter(self.refs.items()))
                csv.writer(out).writerow([*row[0], fp32(row[1]), row[1]])
            with self.assertRaises(ValueError):
                load_observations(t, self.refs)

    def test_one_side_better_is_measured_not_gated(self):
        with tempfile.TemporaryDirectory() as d:
            n, t = (Path(d)/x for x in ("nim.csv", "torch.csv"))
            # A perturbation to a representable nonzero FP32 output.
            self.write(n, self.expanded, nim=True)
            self.write(t, self.refs, mutate=lambda r: [*r[:3], fp32(r[3]+1e-6), r[4]])
            result = compare(FIXTURE, n, t)
            self.assertGreater(result["paired_absolute_error"]["nim_closer"], 0)
            self.assertEqual(sum(result["paired_absolute_error"].values()), 5340)


if __name__ == "__main__":
    unittest.main()
