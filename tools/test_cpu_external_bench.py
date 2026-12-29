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
            ("cnn", [2, 2, 3, 2, 5, 7], ["torch"]),
            ("lm-prefill", [16, 3, 8, 2, 1, 12, 16, 1], ["torch"]),
            ("lm-decode", [16, 3, 8, 2, 1, 12, 16, 2], ["torch"]),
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

    def test_cnn_gradient(self):
        # Finite differences against the independent analytic CNN VJP.
        rng = np.random.default_rng(42)
        x = rng.normal(size=(1, 2, 4, 5))
        w = rng.normal(size=(3, 2, 3, 3))
        bias = rng.normal(size=(3,))
        g = rng.normal(size=(1, 3, 4, 5))
        from cpu_external_neural import conv_forward, conv_backward
        dx, dw, db = conv_backward(x, w, g)
        for value, grad in ((x, dx), (w, dw), (bias, db)):
            for idx in (tuple(0 for _ in value.shape),
                        tuple(n-1 for n in value.shape)):
                old = value[idx]
                value[idx] = old + 1e-5
                hi = np.sum(conv_forward(x, w, bias) * g)
                value[idx] = old - 1e-5
                lo = np.sum(conv_forward(x, w, bias) * g)
                value[idx] = old
                self.assertAlmostEqual((hi-lo)/2e-5, grad[idx], places=7)

    def test_lm_causality(self):
        from cpu_external_neural import lm_oracle
        cfg = self.config("lm-decode", [16, 3, 8, 2, 1, 12, 16, 2])
        with tempfile.TemporaryDirectory() as d:
            fixture = Path(d) / "fixture"
            b.generate(fixture, cfg)
            a = {k: v.astype(np.float64) for k, v in b.inputs(fixture, cfg).items()}
            original = lm_oracle(a, cfg).reshape(cfg["repeats"], 3, 16)
            a["ids"][-1] = (int(a["ids"][-1]) + 1) % 16
            changed = lm_oracle(a, cfg).reshape(cfg["repeats"], 3, 16)
            np.testing.assert_array_equal(original[:, :2], changed[:, :2])
            self.assertGreater(np.max(np.abs(original[:, -1] - changed[:, -1])), 1e-6)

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
