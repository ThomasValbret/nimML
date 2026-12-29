"""Regression tests for the interoperability reference, without a Nim binary."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

import interop_reference as interop


class ReferenceContractTests(unittest.TestCase):
    def test_diabetes_single_target_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            interop.diabetes_fixture(directory)
            inputs = load_file(directory / "inputs.safetensors")
            reference = load_file(directory / "reference.safetensors")["ridge"]
            self.assertEqual(inputs["test_y"].shape, (133, 1))
            self.assertEqual(reference.shape, inputs["test_y"].shape)
            self.assertTrue(np.isfinite(reference).all())
            # Exercise quality/roundtrip bookkeeping using the independent
            # reference itself; the native worker is separately required in CI.
            save_file({"ridge": reference, "restored": reference.copy()},
                      directory / "observations.safetensors")
            result = interop.qualify(directory)
            self.assertGreater(result["checks"]["heldout"]["r2"], 0.25)

    def test_comparison_rejects_broadcast(self):
        column = np.array([[1.0], [2.0]], dtype=np.float32)
        with self.assertRaises(AssertionError):
            interop.compare_array(column, column[:, 0], 0.02, 1e-4)
        interop.compare_array(column, column.copy(), 0.02, 1e-4)
        with self.assertRaises(AssertionError):
            interop.compare_array(column + 1, column, 0.02, 1e-4)


if __name__ == "__main__":
    unittest.main()
