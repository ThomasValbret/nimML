#!/usr/bin/env python3
"""Fast contract tests run before any Nim compiler job."""
import unittest
from unittest.mock import patch
from collections import Counter
import plan

class Planner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalogue = plan.load_catalog()

    def test_exact_full_coverage(self):
        chosen, mode = plan.scope([], self.catalogue, True)
        self.assertEqual(mode, "full")
        self.assertEqual(chosen, self.catalogue)
        jobs = plan.matrix_for(chosen)["include"]
        expected = Counter((p,c["case"]) for p, cases in chosen.items() for c in cases)
        actual = Counter((j["profile"], c) for j in jobs for c in j["cases"].split(","))
        self.assertEqual(actual, expected)
        self.assertGreater(len(jobs), len(plan.TASKS))
        for j in jobs:
            self.assertLessEqual(len(j["cases"].split(",")), plan.TASKS[j["profile"]][2])
            self.assertEqual(j["runner"], plan.TASKS[j["profile"]][1])

    def test_platform_split_preserves_all_shards(self):
        for chosen in (self.catalogue, plan.scope(["docs/README.md"], self.catalogue)[0]):
            matrix = plan.matrix_for(chosen)
            x86, arm = plan.platform_matrices(matrix)
            self.assertTrue(all(j["profile"] == "arm" for j in arm["include"]))
            self.assertTrue(all(j["profile"] != "arm" for j in x86["include"]))
            key = lambda j: (j["profile"], j["shard"], j["cases"])
            self.assertEqual(sorted(map(key, matrix["include"])),
                             sorted(map(key, x86["include"] + arm["include"])))

    def test_documentation_and_test_changes(self):
        docs, mode = plan.scope(["docs/README.md"], self.catalogue)
        self.assertEqual(mode, "targeted")
        self.assertLess(len(docs["portable"]), len(self.catalogue["portable"]))
        self.assertTrue(all(docs.values()))
        selected, mode = plan.scope(["tests/test_classic_numerics.nim"], self.catalogue)
        self.assertEqual(mode, "targeted")
        self.assertIn("test_classic_numerics", {c["case"] for c in selected["portable"]})
        for profile in selected:
            self.assertTrue(selected[profile])
        self.assertEqual(docs["stress"], self.catalogue["stress"])

    def test_narrow_scope_and_unknown_cases(self):
        scoped, mode = plan.scope(["src/nimml/classic/tree.nim"], self.catalogue)
        self.assertEqual(mode, "targeted")
        self.assertIn("test_classic_numerics", {c["case"] for c in scoped["portable"]})
        self.assertNotIn("test_gpt2_tokenizer", {c["case"] for c in scoped["portable"]})
        # A newly registered but not yet classified test is shared, not omitted.
        expanded = {p: list(v) for p,v in self.catalogue.items()}
        new = {"case":"test_future", "argv":["nim","c","-r","-o:build/test_future","tests/test_future.nim"], "path":"tests/test_future.nim"}
        expanded["portable"].append(new)
        scoped, _ = plan.scope(["src/nimml/classic/tree.nim"], expanded)
        self.assertIn(new, scoped["portable"])

    def test_precision_leaf_scope(self):
        for path in plan.PRECISION_LEAVES:
            chosen, mode = plan.scope([path], self.catalogue)
            self.assertEqual(mode, "targeted")
            for profile in ("portable", "avx2", "arm", "bounds", "sanitize"):
                available = {c["case"] for c in self.catalogue[profile]}
                selected = {c["case"] for c in chosen[profile]}
                self.assertIn("test_precision_policy", available)
                self.assertIn("test_precision_policy", selected)
                self.assertTrue((plan.PRECISION_CASES & available) <= selected)
                self.assertTrue(({"test_"+x for x in plan.SENTINELS} & available) <= selected)
            self.assertNotIn("test_classic_numerics",
                             {c["case"] for c in chosen["portable"]})
        with patch.object(plan, "precision_leaves_isolated", return_value=False):
            self.assertEqual(plan.scope(list(plan.PRECISION_LEAVES), self.catalogue),
                             (self.catalogue, "full"))
        for shared in ("src/nimml/backend/cpu_features.nim",
                       "src/nimml/ops/gemm.nim", "src/nimml/init.nim"):
            chosen, mode = plan.scope(list(plan.PRECISION_LEAVES)+[shared], self.catalogue)
            self.assertEqual((chosen, mode), (self.catalogue, "full"))

    def test_norm_logits_registered(self):
        for profile in ("portable", "avx2", "arm", "bounds", "sanitize"):
            self.assertIn("test_typed_norm_logits", {c["case"] for c in self.catalogue[profile]})
        selected, mode = plan.scope(["src/nimml/ops/typed_logits.nim"], self.catalogue)
        self.assertEqual(mode, "targeted")
        self.assertIn("test_typed_norm_logits", {c["case"] for c in selected["portable"]})

    def test_typed_attention_registered(self):
        for profile in ("portable", "avx2", "arm", "bounds", "sanitize"):
            self.assertIn("test_typed_attention", {c["case"] for c in self.catalogue[profile]})
        selected, mode = plan.scope(["src/nimml/ops/typed_attention.nim"], self.catalogue)
        self.assertEqual(mode, "targeted")
        self.assertIn("test_typed_attention", {c["case"] for c in selected["portable"]})

    def test_typed_transformer_registered(self):
        for profile in ("portable", "avx2", "arm", "bounds", "sanitize"):
            self.assertIn("test_typed_transformer", {c["case"] for c in self.catalogue[profile]})
        selected, mode = plan.scope(["src/nimml/nn/typed_transformer.nim"], self.catalogue)
        self.assertEqual(mode, "targeted")
        self.assertIn("test_typed_transformer", {c["case"] for c in selected["portable"]})

    def test_precision_consumer_detection(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = root / "src/nimml"
            src.mkdir(parents=True)
            file = src / "some_layer.nim"
            file.write_text("import std/math\n")
            with patch.object(plan, "ROOT", root):
                self.assertTrue(plan.precision_leaves_isolated())
                file.write_text("import nimml\n")
                self.assertFalse(plan.precision_leaves_isolated())
                file.write_text("import std/math\nlet p: Precision_Policy\n")
                self.assertFalse(plan.precision_leaves_isolated())
                for name in ("matmul_As", "matvecPrecisionAs", "matmulPrecisionInto", "matvecIntoAs", "ordered_dispatch", "lastTypedContractionStats", "precisionTypedCpu", "autograd_64", "typed_optimizer", "TypedParameter", "typedAdamWConfig", "parameterPrecision", "accumulateTracked", "typed_mlp", "newTypedMlp", "trainMseStep", "withTypedReads", "readParameterMatmul", "strict_optimizer", "strictTileDispatch", "lastTypedStepStats", "typed_normalization", "typed_logits", "typedLayerNorm", "crossEntropyLogitsRaw", "typedBatchNormForward", "typedDenseNorm", "trainCrossEntropyStep", "typed_attention", "typedAttentionCached", "newTypedKvCache", "appendKv", "truncateKv", "typed_transformer", "newTypedTransformer", "newTypedLanguageModel", "appendTypedTokens", "restoreTypedLanguageCheckpoint", "parameterGeneration", "readParameterRows", "ordered_attention", "orderedAttentionDispatch", "lastTypedAttentionStats", "TypedAttentionKernel"):
                    file.write_text("import std/math\nlet f = " + name + "\n")
                    self.assertFalse(plan.precision_leaves_isolated(), name)

    def test_fail_closed_scope(self):
        for path in ["src/nimml/core/alloc.nim", "src/nimml/nn/model.nim",
                     ".github/workflows/ci.yml", "nimml.nimble", "tests/fixtures/x",
                     "tools/ci/plan.py", "src/nimml/new/unknown.nim"]:
            chosen, mode = plan.scope([path], self.catalogue)
            self.assertEqual(mode, "full", path)
            self.assertEqual(chosen, self.catalogue, path)

    def test_reject_catalogue_drift(self):
        original = (plan.ROOT / "nimml.nimble").read_text()
        with self.assertRaises(ValueError):
            plan.parse_catalog(original.replace("task test,", "task missing,",1))
        with self.assertRaises(ValueError):
            plan.parse_catalog(original.replace('  exec "nim c -r', '  if false: exec "nim c -r', 1))

    def test_retry_selection(self):
        # Simulate one passed, one failed and one interrupted command. Use the
        # exact main CLI path and intercept execution, not actual Nim compilation.
        import json, tempfile, sys
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            old = Path(d)/"old.json"
            cases = self.catalogue["portable"][:3]
            names = [c["case"] for c in cases]
            old.write_text(json.dumps({"sha":"test-sha","profile":"portable","expected":names,
                "commands":{c["case"]:plan.fingerprint(c["argv"]) for c in cases},
                "results":{names[0]:{"exit":0},names[1]:{"exit":1}}}))
            with patch.object(sys, "argv", ["plan.py","retry",str(old),"--receipt",str(Path(d)/"new.json")]), patch.object(plan, "git", return_value="test-sha"), patch.object(plan, "execute", return_value=0) as execute:
                self.assertEqual(plan.main(), 0)
                self.assertEqual(execute.call_args.args[1], names[1:])
            with patch.object(sys, "argv", ["plan.py","retry",str(old),"--receipt",str(Path(d)/"new.json")]), patch.object(plan, "git", return_value="different"):
                with self.assertRaises(ValueError):
                    plan.main()

    def test_receipt_records_failures_and_continues(self):
        import json, tempfile
        from pathlib import Path
        from types import SimpleNamespace
        cases = self.catalogue["portable"][:2]
        names = [c["case"] for c in cases]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for c in cases:
                p = root / c["path"]
                p.parent.mkdir(parents=True, exist_ok=True)
                p.touch()
            receipt = root / "receipt.json"
            with patch.object(plan,"ROOT",root), patch.object(plan,"load_catalog",return_value=self.catalogue), patch.object(plan,"git",return_value="test-sha"), patch.object(plan.subprocess,"run",side_effect=[SimpleNamespace(returncode=1),SimpleNamespace(returncode=0)]) as run:
                self.assertEqual(plan.execute("portable",names,receipt),1)
                self.assertEqual(run.call_count,2)
            result = json.loads(receipt.read_text())
            self.assertEqual(result["expected"],names)
            self.assertEqual(result["results"][names[0]]["exit"],1)
            self.assertEqual(result["results"][names[1]]["exit"],0)

if __name__ == "__main__":
    unittest.main()
