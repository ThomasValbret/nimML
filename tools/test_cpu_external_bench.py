"""Small independent checks for fixtures, oracle and result acceptance."""
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from threadpoolctl import threadpool_limits
import cpu_external_bench as b


class HarnessTests(unittest.TestCase):
    def config(self, task, dims):
        return dict(task=task, dims=dims, seed=7, warmup=1, repeats=3)

    def test_reference_workers(self):
        for task, dims, backends in (
            ("gemm", [4, 8, 3], ["numpy", "torch"]),
            ("knn", [24, 4, 3, 3], ["sklearn"]),
            ("mlp", [4, 3, 5, 2], ["torch"]),
        ):
            for backend in backends:
                with self.subTest(task=task, backend=backend), tempfile.TemporaryDirectory() as d:
                    fixture = Path(d) / "fixture"
                    out = Path(d) / "out"
                    out.mkdir()
                    cfg = self.config(task, dims)
                    b.generate(fixture, cfg)
                    with threadpool_limits(limits=1):
                        expected = b.oracle(fixture, cfg)
                    # Workers configure Torch interop only once per process.
                    import subprocess
                    import sys
                    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                               MKL_NUM_THREADS="1")
                    subprocess.run([sys.executable, str(Path(b.__file__)), "worker", backend,
                                    str(fixture), str(out), "1"], env=env, check=True)
                    m = b.checked_measurement(out, backend, 1, cfg, expected)
                    self.assertTrue(m["oracle_pass"])
                    self.assertEqual(len(m["samples_ns"]), 3)

    def test_fail_closed(self):
        cfg = self.config("gemm", [1, 1, 1])
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            b.write_json(out / "measurement.json", dict(backend="nimml", threads=1,
                samples_ns=[1, 2, 3], peak_rss_kib=1))
            for bad in ([2.0], [float("nan")], [1.0, 1.0]):
                np.asarray(bad, dtype="<f4").tofile(out / "values.f32")
                with self.assertRaises(AssertionError):
                    b.checked_measurement(out, "nimml", 1, cfg, np.asarray([1.0]))
            np.asarray([1.0], dtype="<f4").tofile(out / "values.f32")
            self.assertTrue(b.checked_measurement(
                out, "nimml", 1, cfg, np.asarray([1.0]))["oracle_pass"])


if __name__ == "__main__":
    unittest.main()
