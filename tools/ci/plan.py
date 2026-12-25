#!/usr/bin/env python3
"""Build a fail-closed CI matrix from the existing Nimble test catalogue."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TASKS = {
    "portable": ("test", "ubuntu-latest", 16),
    "avx2": ("testSimd", "ubuntu-latest", 16),
    "arm": ("test", "ubuntu-24.04-arm", 24),
    "sanitize": ("testSanitize", "ubuntu-latest", 7),
    "bounds": ("testBounds", "ubuntu-latest", 12),
    "stress": ("testPoolStress", "ubuntu-latest", 3),
    "demos": ("demos", "ubuntu-latest", 7),
}
# Only the narrow, explicitly classified domains can prune tests. Unclassified
# cases stay in the shared bucket and are never omitted for source changes.
CLASSIC = frozenset("""
classic_numerics classic_workflows supervised_ensembles classic_persistence
model_evaluation_selection sparse_workflows weighted_ensembles weighted_nb_svm
weighted_incremental weighted_neighbors unsupervised_clustering
anomaly_feature_selection nonlinear_projections multivariate_selection
scalable_projections online_learning weighted_online_learning
incremental_pipeline regularized_regression incremental_statistics regularized_logistic
""".split())
NLP = frozenset("""
generation_profiles generation_batching generation_scheduler chunked_prefill_quant
sampling sentencepiece lm_inference generation_session lm_extensions lm_fit
gpt2_tokenizer gpt2_import llama_import transformer transformer_io rope objectives
attention_online attention_recompute paged_attention
""".split())
# No heuristic matching by filename: unknown source paths, shared code, CI or
# build changes, test fixtures and uncatalogued tests fail open to FULL coverage.
NEURAL = frozenset("""
layer_autograd layer_ctx model_graph m5_f2_f4 moe_router moe moe_balance
general_training_cpu recurrent cnn_kernels cnn_fusions cnn_arch ssm_scan
ssm_parallel mlp_fused train_fused vae_latent vae_train vae_conv qlora
grad_checkpoint parameter_accum graph_composition ssm_block moe_block
activation_checkpoint
""".split())
DOMAIN_PREFIX = {
    "src/nimml/classic/": CLASSIC,
    "src/nimml/nlp/": NLP,
    "src/nimml/nn/layers/": NEURAL | NLP,
    "src/nimml/nn/architectures/": NEURAL | NLP,
}
# Additive raw forward policy has no consumers in legacy kernels. Only these
# exact leaf modules use the focused policy/reference/sentinel path. Shared
# CPU feature detection, alloc, facade, kernel implementations and catalogue
# edits still force full coverage.
PRECISION_LEAVES = frozenset({
    "src/nimml/runtime/precision_policy.nim",
    "src/nimml/ops/precision_ops.nim",
    "src/nimml/ops/typed_reduce.nim",
    "src/nimml/ops/typed_normalization.nim",
    "src/nimml/ops/typed_logits.nim",
    "src/nimml/ops/typed_attention.nim",
    "src/nimml/ops/autograd64.nim",
    "src/nimml/optim/typed_optimizer.nim",
    "src/nimml/nn/typed_mlp.nim",
    "src/nimml/nn/typed_transformer.nim",
    "src/nimml/backend/precision/ordered_contract.nim",
    "src/nimml/backend/precision/ordered_contract.c",
    "src/nimml/backend/precision/ordered_attention.nim",
    "src/nimml/backend/precision/ordered_attention.c",
    "tests/fixtures/typed_attention_wide.json",
    "tools/typed_attention_wide_oracle.py",
    "tools/run_typed_attention.sh",
    "tools/bench_ordered_attention.nim",
    "tools/bench_ordered_attention.sh",
    "tools/ordered_attention_bench_report.py",
    "src/nimml/backend/precision/strict_optimizer.nim",
    "src/nimml/backend/precision/strict_optimizer.c",
    "tools/bench_precision_matmul.nim",
})
PRECISION_CASES = frozenset({"test_precision_policy", "test_precision_primitives", "test_neural_reference", "test_cpu_profile", "test_autograd64", "test_typed_optimizer", "test_typed_mlp", "test_typed_norm_logits", "test_typed_attention", "test_typed_transformer"})
SENTINELS = frozenset({"tensor_safety", "ci_robustesse", "mixed_precision", "layer_ctx", "isa_dispatch", "parameter_accum", "checkpoint_resume"})
STR = r'"(?:[^"\\]|\\.)*"'
EXPR = re.compile(rf"(?:{STR}|san)(?:\s*&\s*(?:{STR}|san))*\Z")


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True)


def parse_catalog(text: str) -> dict[str, list[dict]]:
    tasks = {}
    sections = re.split(r"^task (\w+),[^\n]*:\s*$", text, flags=re.M)
    for name, body in zip(sections[1::2], sections[2::2], strict=True):
        if name not in {v[0] for v in TASKS.values()}:
            continue
        variables = {}
        commands = []
        pending = ""
        for line in body.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("let san = ") and name == "testSanitize" and not pending:
                variables["san"] = ast.literal_eval(line.removeprefix("let san = "))
                continue
            if not pending:
                if not line.startswith("exec "):
                    raise ValueError(f"{name}: unsupported catalogue statement: {line}")
                pending = line.removeprefix("exec ")
            else:
                pending += " " + line
            if pending.endswith("&"):
                continue
            if not EXPR.fullmatch(pending):
                raise ValueError(f"{name}: unsupported exec expression: {pending}")
            command = "".join(variables[x] if x == "san" else ast.literal_eval(x)
                              for x in re.findall(rf"{STR}|san", pending))
            argv = shlex.split(command)
            if (argv[:3] != ["nim", "c", "-r"] or
                    not re.fullmatch(r"tests/(?:test_|demo_)\w+\.nim", argv[-1]) or
                    sum(x.startswith("-o:build/") for x in argv) != 1):
                raise ValueError(f"{name}: unsupported command: {argv}")
            case = Path(argv[-1]).stem
            commands.append({"case": case, "argv": argv, "path": argv[-1]})
            pending = ""
        if pending or not commands or len({c["case"] for c in commands}) != len(commands):
            raise ValueError(f"{name}: incomplete or duplicate catalogue")
        if name in tasks:
            raise ValueError(f"duplicate task {name}")
        tasks[name] = commands
    if set(tasks) != {v[0] for v in TASKS.values()}:
        raise ValueError("catalogue tasks missing")
    return {p: tasks[task] for p, (task, _, _) in TASKS.items()}


def load_catalog() -> dict[str, list[dict]]:
    return parse_catalog((ROOT / "nimml.nimble").read_text())


def precision_leaves_isolated():
    # Keep the fast path only while the registry is an opt-in leaf. A future
    # integration in a layer/context (including through the facade) must switch
    # back to full until that consumer's dependency coverage is classified.
    names = re.compile(r"\b(?:precisionpolicy|precisionops|PrecisionPolicy|PrecisionSpec|"
                       r"resolvePrecision|precisionCapability|matmulPrecision|"
                       r"sumPrecision|dotPrecision|sumPrecisionAs|dotPrecisionAs|momentsPrecisionAs|logSumExpPrecisionAs|"
                       r"typedreduce|sumAs|dotAs|momentsAs|logSumExpAs|matmulAs|matvecAs|matmulIntoAs|matvecIntoAs|"
                       r"typedtransformer|typedtransformerconfig|typedtransformerblockspec|typedtransformergradresult|typedlanguagemodel|typedlanguagebatch|typedlanguagetrainresult|typedlanguagesampling|typedgenerationsession|typedgenerationstats|newtypedtransformer|newtypedlanguagemodel|newtypedgenerationsession|accumulatetransformergradient|accumulatelanguageloss|traintypedlanguagestep|appendtypedtokens|generatetypednext|typedlanguagecheckpoint|restoretypedlanguagecheckpoint|typedaffine|typednorm|typedffnactivation|sessionlogits|sessiontokens|sessionstats|readparameterrows|parametergeneration|typedattention|typedattentionconfig|typedattentionkernel|typedattentionstats|lasttypedattentionstats|orderedattention|orderedattentiondispatch|takauto|takscalar|takscoreonly|takvaluesonly|typedattentionforward|typedattentionbackward|typedattentioncached|typedattentioncache|typedattentiongradients|typedkvcache|typedkvstats|newtypedkvcache|appendkv|truncatekv|kvstats|typednormalization|typedlogits|typedlayernorm|typedlayernormforward|typedbatchnorm|typedbatchnormforward|newtypedbatchnorm1d|typednormbackward|typedsoftmax|softmaxlogitsraw|typedcrossentropy|crossentropylogitsraw|typednormcache|typednormforward|typednormgradients|typedlogitsloss|typedbatchnorm1d|typednumericalerror|typeddensenorm|accumulatecrossentropy|traincrossentropystep|typedclassificationbatchresult|typedclassificationtrainresult|autograd64|typedmlp|newtypedmlp|typeddense|accumulatemse|trainmsestep|withtypedreads|readparametermatmul|commitreadgradients|typedoptimizer|typedparameter|parameterprecision|typedsgdconfig|typedadamwconfig|trackedvalue|accumulatetracked|matmulPrecisionAs|matvecPrecisionAs|matmulPrecisionInto|matvecPrecisionInto|orderedcontract|strictoptimizer|strictOptDispatch|strictTileDispatch|lastTypedStepStats|typedStepStats|orderedDispatch|lastTypedContractionStats|TypedContractionStats|precisionTypedCpu)\b", re.I)
    sources = list((ROOT / "src/nimml").rglob("*.nim"))
    if not sources:
        return False
    for source in sources:
        path = source.relative_to(ROOT).as_posix()
        if path in PRECISION_LEAVES or path == "src/nimml/init.nim":
            continue
        content = source.read_text(encoding="utf-8")
        # A facade import can resolve an overloaded mm/add/etc. to FP64
        # without naming the new module. Conservatively forbid pruning.
        if (names.search(content.replace("_", "")) or
                re.search(r"^\s*(?:import|from)\s+(?:\[\s*)?nimml(?=\s|,|\]|$)", content, re.M)):
            return False
    return True


def scope(paths: list[str], catalogue: dict[str, list[dict]], full: bool = False):
    known = {c["path"] for group in catalogue.values() for c in group}
    changed, selected_domains = set(), set()
    isolated = None
    for path in paths:
        if path in known:
            changed.add(Path(path).stem)
        elif path in PRECISION_LEAVES:
            if isolated is None:
                isolated = precision_leaves_isolated()
            if isolated:
                changed.update(PRECISION_CASES)
            else:
                full = True
        elif ((path.startswith("docs/") and path.endswith(".md")) or
              re.fullmatch(r"docs/benchmarks/precision-lot[0-9]+-local\.csv", path) or
              path in {"README.md", "LICENSE"}):
            continue
        else:
            domain = next((v for prefix, v in DOMAIN_PREFIX.items() if path.startswith(prefix)), None)
            if domain is None:
                full = True
            else:
                selected_domains.update(domain)
    chosen = {}
    for profile, cases in catalogue.items():
        if full or profile == "stress":
            subset = cases
        elif profile == "demos":
            subset = [c for c in cases if c["case"] in changed or c["case"] == "demo_api_train"]
            if selected_domains:
                subset = cases
        else:
            subset = []
            for c in cases:
                name = c["case"].removeprefix("test_")
                shared = name not in CLASSIC | NLP | NEURAL
                if (name in SENTINELS or c["case"] in changed or
                        (selected_domains and (shared or name in selected_domains))):
                    subset.append(c)
        if not subset:
            raise ValueError(f"empty {profile} selection; check catalogue/sentinels")
        chosen[profile] = subset
    return chosen, "full" if full else "targeted"


def matrix_for(chosen):
    jobs = []
    for profile, cmds in chosen.items():
        _, runner, batch = TASKS[profile]
        # ASan compiles substantially slower than release/bounds. Split into
        # small independent jobs; alternate cases to spread heavy first tests.
        n = (len(cmds) + batch - 1) // batch
        for i in range(n):
            chunk = cmds[i::n]
            jobs.append({"profile": profile, "runner": runner, "shard": i + 1,
                         "cases": ",".join(c["case"] for c in chunk)})
        actual = [x for j in jobs if j["profile"] == profile for x in j["cases"].split(",")]
        if sorted(actual) != sorted(c["case"] for c in cmds):
            raise ValueError(f"shard coverage drift: {profile}")
    if not jobs:
        raise ValueError("empty matrix")
    return {"include": jobs}


def platform_matrices(matrix):
    jobs = matrix["include"]
    x86 = [j for j in jobs if j["profile"] != "arm"]
    arm = [j for j in jobs if j["profile"] == "arm"]
    if not x86 or not arm or len(x86) + len(arm) != len(jobs):
        raise ValueError("missing platform qualification")
    return {"include": x86}, {"include": arm}


def diff_paths(base: str):
    if not re.fullmatch(r"[a-f0-9]{40}", base):
        raise ValueError("invalid base SHA; refusing incomplete diff")
    if subprocess.run(["git", "merge-base", "--is-ancestor", base, "HEAD"], cwd=ROOT).returncode:
        raise ValueError("base not ancestor of tested merge commit")
    raw = subprocess.check_output(["git", "diff", "--name-only", "--no-renames", "-z", base, "HEAD"], cwd=ROOT)
    return [p.decode("utf-8", errors="strict") for p in raw.split(b"\0") if p]


def fingerprint(argv):
    return hashlib.sha256(json.dumps(argv, separators=(",", ":")).encode()).hexdigest()


def execute(profile, names, receipt, prior=None):
    catalogue = {c["case"]: c for c in load_catalog()[profile]}
    if not names or len(set(names)) != len(names) or not set(names) <= catalogue.keys():
        raise ValueError(f"empty, duplicate or unknown cases for {profile}: {names}")
    sha = git("rev-parse", "HEAD").strip()
    if prior and (prior["sha"] != sha or prior["profile"] != profile or
                  any(fingerprint(catalogue[name]["argv"]) != prior["commands"][name] for name in names)):
        raise ValueError("retry requires the original SHA, profile and commands")
    data = {"sha": sha, "profile": profile, "expected": names,
            "commands": {name: fingerprint(catalogue[name]["argv"]) for name in names},
            "results": {}}
    receipt = Path(receipt)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    def save():
        tmp = receipt.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        tmp.replace(receipt)
    save()
    for name in names:
        argv = catalogue[name]["argv"]
        if not (ROOT / argv[-1]).is_file():
            raise ValueError(f"catalogued source missing: {argv[-1]}")
        start = time.monotonic()
        print(f"::group::{profile}/{name}", flush=True)
        status = subprocess.run(argv, cwd=ROOT).returncode
        print("::endgroup::", flush=True)
        data["results"][name] = {"exit": status, "seconds": round(time.monotonic()-start, 3)}
        save()
    return int(any(r["exit"] != 0 for r in data["results"].values()))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--full", action="store_true")
    plan.add_argument("--base")
    plan.add_argument("--output")
    run = sub.add_parser("run")
    run.add_argument("--profile", choices=TASKS, required=True)
    run.add_argument("--cases", required=True)
    run.add_argument("--receipt", required=True)
    retry = sub.add_parser("retry")
    retry.add_argument("prior")
    retry.add_argument("--receipt", required=True)
    args = parser.parse_args()
    if args.action == "plan":
        full = args.full or not args.base
        try:
            paths = [] if full else diff_paths(args.base)
        except (ValueError, subprocess.CalledProcessError, UnicodeError) as err:
            print(f"Uncertain diff: full qualification ({err})", file=sys.stderr)
            full, paths = True, []
        chosen, mode = scope(paths, load_catalog(), full)
        matrix = matrix_for(chosen)
        result = json.dumps(matrix, separators=(",", ":"))
        print(f"{mode}: {sum(map(len, chosen.values()))} units, {len(matrix['include'])} shards", file=sys.stderr)
        if args.output:
            with open(args.output, "a") as out:
                out.write(f"matrix={result}\nmode={mode}\n")
                x86, arm = platform_matrices(matrix)
                out.write("matrix_x86=" + json.dumps(x86, separators=(",", ":")) + "\n")
                out.write("matrix_arm=" + json.dumps(arm, separators=(",", ":")) + "\n")
        else:
            print(result)
        return 0
    if args.action == "run":
        return execute(args.profile, args.cases.split(","), args.receipt)
    prior = json.loads(Path(args.prior).read_text())
    if prior["profile"] not in TASKS or not prior["expected"] or len(set(prior["expected"])) != len(prior["expected"]):
        raise ValueError("invalid original receipt")
    catalogue = {c["case"]: c for c in load_catalog()[prior["profile"]]}
    if (prior["sha"] != git("rev-parse", "HEAD").strip() or
            not set(prior["expected"]) <= catalogue.keys() or
            set(prior["commands"]) != set(prior["expected"]) or
            not set(prior["results"]) <= set(prior["expected"]) or
            any(fingerprint(catalogue[name]["argv"]) != prior["commands"][name] for name in prior["expected"])):
        raise ValueError("retry requires the original SHA, profile and commands")
    names = [name for name in prior["expected"] if prior["results"].get(name, {}).get("exit") != 0]
    if not names:
        print("All recorded units passed; nothing to retry.")
        return 0
    return execute(prior["profile"], names, args.receipt, prior)


if __name__ == "__main__":
    sys.exit(main())
