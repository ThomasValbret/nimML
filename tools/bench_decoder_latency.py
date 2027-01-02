"""Paired latency campaign for the exact merged lots 106, 107 and 108.

Models are deterministic untrained Transformers checkpoints. Ordinary-context
host timings and separately instrumented diagnostics are never pooled.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import time

COMMITS = {
    "106": "68efa07772243fab48b4f11820b214e7454b1f3a",
    "107": "c6662bf0dd8d0e6bc7451dc2835848d35f7e3786",
    "108": "7c3d8eee29f9bef5881a869f6b5c1d7b51ae3424",
}
LOT110_COMMIT = "6a0a6a6ceb50c0b765f7bd44ecf1eba30781558f"
LOT111_COMMIT = "b31f0e506408ae9f69e8612366c0258328e5f90e"
LOT112_COMMIT = "0f39904d1f78e0bf920a8553f74ebf320cf829b4"
LOT113_COMMIT = "38205acd2c2bc09b96118afda46ff09f5a0fda3d"
LOT114_COMMIT = "f7afde3eb31c557783c62090ac540990c25788a3"
LOT115_COMMIT = "80a8a3871c2dc5ce4d77402a8b51254763ef04e9"
LOT116_COMMIT = "2547625c07437d2db83051984aa723604dbf0dd8"
LOT117_COMMIT = "7178411a5d14b24b673c72f09502dde914201662"
LOT118_COMMIT = "101dbec251e7e5f84597c679b760b30eeb69e460"
LOT119_COMMIT = "c851c96b1e6439786d40fc4cb4f8996cf0f9e292"
MODELS = {
    "small": dict(hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, vocab_size=512),
    "medium": dict(hidden_size=256, intermediate_size=512, num_hidden_layers=4,
                   num_attention_heads=8, num_key_value_heads=2, vocab_size=1024),
}
CASES = (
    ("small-b1-t16", "small", 1, 16),
    ("small-b1-t128", "small", 1, 128),
    ("medium-b1-t64", "medium", 1, 64),
    ("medium-b2-t64", "medium", 2, 64),
)
LONG_PREFILL_CASES = (
    ("small-b1-t512", "small", 1, 512),
    ("medium-b1-t256", "medium", 1, 256),
)
STEPS, WARMUP, REPEATS, ROUNDS = 4, 2, 3, 3
ATOL, RTOL = 5e-5, 5e-4
LABELS = ["106-off", "107-off", "108-off", "torch", "108-on", "107-on", "106-on"]


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def setup_torch():
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    return torch


def benchmark_cases(long_prefill=False):
    return (CASES+LONG_PREFILL_CASES, 1024) if long_prefill else (CASES, 256)


def create_fixtures(root, max_positions=256):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    from safetensors.torch import load_file
    models = {}
    for i, (name, geometry) in enumerate(MODELS.items()):
        directory = root / name
        directory.mkdir()
        torch.manual_seed(260109 + i)
        config = LlamaConfig(**geometry, max_position_embeddings=max_positions,
                             attention_bias=False, mlp_bias=False, attention_dropout=0.0,
                             rope_theta=10000.0, tie_word_embeddings=False)
        config._attn_implementation = "eager"
        model = LlamaForCausalLM(config).float().eval()
        count = sum(p.numel() for p in model.parameters())
        model.save_pretrained(directory, safe_serialization=True)
        weights = directory / "model.safetensors"
        stored = load_file(weights)
        assert all(t.dtype == torch.float32 for t in stored.values())
        assert sum(t.numel() for t in stored.values()) == count
        models[name] = dict(geometry, parameters=count, seed=260109 + i,
                            weights_sha256=digest(weights),
                            config_sha256=digest(directory / "config.json"))
        del stored, model
    return models


def torch_worker(directory, output):
    torch = setup_torch()
    from transformers import LlamaForCausalLM
    from safetensors.torch import save_file
    req = read(directory / "request.json")
    ids = torch.tensor(req["prompt"], dtype=torch.long)
    batch, tokens = ids.shape
    steps = req["steps"]
    started = time.perf_counter_ns()
    model = LlamaForCausalLM.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        attn_implementation="eager", torch_dtype=torch.float32).eval()
    model_ns = time.perf_counter_ns() - started
    rows, data = [], {}

    def observe(key, value):
        value = value.detach().float().contiguous().clone()
        assert torch.isfinite(value).all()
        if key in data:
            assert torch.equal(value.view(torch.int32), data[key].view(torch.int32)), key
        else:
            data[key] = value

    with torch.inference_mode():
        for trial in range(WARMUP + REPEATS):
            # HF uses a dynamic cache. Fresh prefill allocates that cache inside
            # the measured call; NimML's fixed cache was allocated separately.
            started = time.perf_counter_ns()
            response = model(input_ids=ids, use_cache=True)
            ns = time.perf_counter_ns() - started
            cache, logits = response.past_key_values, response.logits
            del response
            if trial >= WARMUP:
                rows.append(dict(phase="prefill", trial=trial-WARMUP, step=-1,
                                 prefix_tokens=tokens, wall_ns=ns))
                observe("prefill", logits)
            for step in range(steps):
                started = time.perf_counter_ns()
                token = logits[:, -1].argmax(dim=-1, keepdim=True)
                del logits
                response = model(input_ids=token, past_key_values=cache, use_cache=True)
                ns = time.perf_counter_ns() - started
                cache, logits = response.past_key_values, response.logits
                del response
                if trial >= WARMUP:
                    rows.append(dict(phase="greedy_decode", trial=trial-WARMUP, step=step,
                                     prefix_tokens=tokens+step, wall_ns=ns))
                    observe(f"token_{step}", token)
                    observe(f"logits_{step}", logits)
            del cache, logits, token
    save_file(data, output.with_suffix(".safetensors"))
    dump(output.with_suffix(".json"), {
        "schema": "nimml-decoder-latency-worker/v1", "success": True,
        "batch": batch, "prompt_tokens": tokens, "steps": steps,
        "plain": {"profiled": False, "cache_on": None, "warmup": WARMUP,
                  "repeats": REPEATS, "device": "PyTorch CPU eager",
                  "is_gpu": False, "threads": torch.get_num_threads(),
                  "model_load_ns": model_ns, "samples": rows},
        "diagnostic": None,
    })


def distribution(samples):
    assert samples and all(type(x) is int and x > 0 for x in samples)
    s = sorted(samples)
    return dict(n=len(s), median_ns=statistics.median(s),
                p90_ns=s[math.ceil(0.9*len(s))-1], min_ns=s[0], max_ns=s[-1])


def paired_ratios(samples, before, after):
    """Within each sequentially interleaved round, ratio of medians."""
    result = {}
    for phase in ("prefill", "greedy_decode"):
        ratios = []
        for r in range(ROUNDS):
            medians = []
            for label in (before, after):
                values = [x["wall_ns"] for x in samples[label]
                          if x["round"] == r and x["phase"] == phase]
                assert len(values) == REPEATS * (1 if phase == "prefill" else STEPS)
                medians.append(statistics.median(values))
            ratios.append(medians[0]/medians[1])
        result[phase] = {"round_speedup_ratios": ratios,
                         "median_speedup": statistics.median(ratios),
                         "min_speedup": min(ratios), "max_speedup": max(ratios)}
    return result


def validate_phase(phase, tokens, repeats, profiled):
    assert phase["profiled"] is profiled
    assert phase["warmup"] == WARMUP and phase["repeats"] == repeats
    expected = {(i, -1) for i in range(repeats)} | {
        (i, j) for i in range(repeats) for j in range(STEPS)}
    seen = set()
    for row in phase["samples"]:
        k = (row["trial"], row["step"])
        assert k in expected and k not in seen
        seen.add(k)
        assert row["phase"] == ("prefill" if k[1] == -1 else "greedy_decode")
        assert row["prefix_tokens"] == tokens+max(0,k[1])
        assert type(row["wall_ns"]) is int and row["wall_ns"] > 0
        assert ("profile" in row) is profiled
        if profiled:
            p = row["profile"]
            assert p["uploads"]["commands"] == 0
            assert p["downloads"]["bytes"] == 4*p["downloads"]["commands"]
            assert p["kernels"]["commands"] > 0
            assert p["allocations"] == row["native_creates"]+row["reuses"]
    assert seen == expected


def compare(reference, actual, *, exact=False):
    import torch
    assert set(reference) == set(actual)
    maximum = 0.0
    for key in sorted(reference):
        a,b = actual[key],reference[key]
        assert a.dtype == b.dtype == torch.float32 and a.shape == b.shape, key
        assert torch.isfinite(a).all() and torch.isfinite(b).all(), key
        if exact:
            assert torch.equal(a.view(torch.int32), b.view(torch.int32)), key
        elif key.startswith("token_"):
            assert torch.equal(a, b), key
        else:
            torch.testing.assert_close(a,b,atol=ATOL,rtol=RTOL,msg=key)
            maximum = max(maximum,float((a-b).abs().max()))
    return maximum


def order(round_index, case_index, participants=LABELS):
    # Rotate and reverse order across blocks. One worker active at a time.
    shift = (2*round_index + case_index) % len(participants)
    labels = participants[shift:] + participants[:shift]
    return labels[::-1] if round_index % 2 else labels


def engine_selection(args, current_commit):
    """Preserve historical campaigns; compare exact 108, 110–119 to HEAD."""
    lot110 = getattr(args,"lot110",None)
    lot111 = getattr(args,"lot111",None)
    lot112 = getattr(args,"lot112",None)
    lot113 = getattr(args,"lot113",None)
    lot114 = getattr(args,"lot114",None)
    lot115 = getattr(args,"lot115",None)
    lot116 = getattr(args,"lot116",None)
    lot117 = getattr(args,"lot117",None)
    lot118 = getattr(args,"lot118",None)
    lot119 = getattr(args,"lot119",None)
    if args.candidate is not None:
        assert args.lot106 is None and args.lot107 is None
        selected = [(lot, commit, worker) for lot,commit,worker in (
            ("108",COMMITS["108"],args.lot108),("110",LOT110_COMMIT,lot110),
            ("111",LOT111_COMMIT,lot111),("112",LOT112_COMMIT,lot112),
            ("113",LOT113_COMMIT,lot113),("114",LOT114_COMMIT,lot114),
            ("115",LOT115_COMMIT,lot115),("116",LOT116_COMMIT,lot116),
            ("117",LOT117_COMMIT,lot117),("118",LOT118_COMMIT,lot118),
            ("119",LOT119_COMMIT,lot119))
            if worker is not None]
        assert len(selected)==1, "select exactly one baseline"
        lot,baseline_commit,baseline_worker=selected[0]
        assert re.fullmatch(r"[0-9a-f]{40}", current_commit)
        assert current_commit != baseline_commit
        commits = {lot:baseline_commit, "candidate":current_commit}
        workers = {lot:baseline_worker.resolve(), "candidate":args.candidate.resolve()}
        participants = [f"{lot}-off","candidate-off","torch","candidate-on",f"{lot}-on"]
        pairs = [(lot,"candidate")]
    else:
        assert lot110 is None and lot111 is None and lot112 is None and lot113 is None and lot114 is None and lot115 is None and lot116 is None and lot117 is None and lot118 is None and lot119 is None
        assert all(getattr(args,"lot"+lot) is not None for lot in COMMITS)
        commits = dict(COMMITS)
        workers = {key:getattr(args,"lot"+key).resolve() for key in commits}
        participants = LABELS
        pairs = [("106","107"),("107","108"),("106","108")]
    return commits,workers,participants,pairs


def validate_prefill_score_profiles(diagnostics, geometry, batch, tokens):
    """Lot 118 CPU fixture gate: exactly one stats buffer/dispatch removed
    per layer during eligible prefill; all decode and transfer counts stable."""
    layers = geometry["num_hidden_layers"]
    heads = geometry["num_attention_heads"]
    assert 8 <= batch*tokens and 8 <= tokens <= 512
    assert geometry["hidden_size"] // heads <= 256
    result = []
    for mode in ("off","on"):
        old = diagnostics[f"117-{mode}"]
        new = diagnostics[f"candidate-{mode}"]
        assert len(old) == len(new) == STEPS+1
        for before, after in zip(old,new,strict=True):
            assert (before["phase"],before["trial"],before["step"],before["prefix_tokens"]) == (
                after["phase"],after["trial"],after["step"],after["prefix_tokens"])
            a,b = before["profile"],after["profile"]
            count = layers if before["phase"]=="prefill" else 0
            saved_bytes = 8*batch*heads*tokens*count
            assert a["kernels"]["commands"]-b["kernels"]["commands"] == count
            assert a["allocations"]-b["allocations"] == count
            assert a["allocatedBytes"]-b["allocatedBytes"] == saved_bytes
            assert a["downloads"]["commands"] == b["downloads"]["commands"]
            assert a["downloads"]["bytes"] == b["downloads"]["bytes"]
            assert a["uploads"]["commands"] == b["uploads"]["commands"] == 0
            result.append({"buffer_cache":mode,"phase":before["phase"],"step":before["step"],
                           "kernels_saved":count,"allocations_saved":count,
                           "allocated_bytes_saved":saved_bytes})
    return result


def validate_gemm8_profiles(diagnostics, baseline="118"):
    """Lots 119/120: only arithmetic changes, never tensor traffic."""
    result = []
    for mode in ("off","on"):
        old = diagnostics[f"{baseline}-{mode}"]
        new = diagnostics[f"candidate-{mode}"]
        assert len(old) == len(new) == STEPS+1
        for before, after in zip(old,new,strict=True):
            for key in ("phase","trial","step","prefix_tokens"):
                assert before[key] == after[key], key
            a,b = before["profile"],after["profile"]
            for key in ("allocations","allocatedBytes"):
                assert a[key] == b[key], key
            for key in ("kernels","downloads","uploads"):
                assert a[key]["commands"] == b[key]["commands"], key
            assert a["downloads"]["bytes"] == b["downloads"]["bytes"]
            assert a["uploads"]["commands"] == b["uploads"]["commands"] == 0
            result.append({"buffer_cache":mode,"phase":before["phase"],
                           "step":before["step"],"kernel_commands":a["kernels"]["commands"],
                           "logical_allocations":a["allocations"],
                           "allocated_bytes":a["allocatedBytes"],
                           "read_bytes":a["downloads"]["bytes"]})
    return result


def run_campaign(args):
    # Inherit the same two allowed logical CPUs in every sequential worker.
    # This is not an exclusive reservation of physical cores.
    allowed = sorted(os.sched_getaffinity(0))
    assert len(allowed) >= 2, "benchmark requires two available logical CPUs"
    os.sched_setaffinity(0, set(allowed[:2]))
    os.environ["POCL_MAX_PTHREAD_COUNT"] = "2"
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    torch = setup_torch()
    import transformers, safetensors, numpy
    from safetensors.torch import load_file
    out, fixtures = args.output, args.fixtures
    out.mkdir(parents=True,exist_ok=False)
    fixtures.mkdir(parents=True,exist_ok=False)
    current_commit = os.environ.get("GITHUB_SHA") or subprocess.check_output(
        ["git","rev-parse","HEAD"],text=True).strip()
    if args.candidate is not None:
        assert current_commit == subprocess.check_output(
            ["git","rev-parse","HEAD"],text=True).strip()
    commits,workers,participants,pairs = engine_selection(args,current_commit)
    hashes = {key: digest(path) for key,path in workers.items()}
    assert len(set(hashes.values())) == len(commits)
    cases, max_positions = benchmark_cases(args.long_prefill)
    models = create_fixtures(fixtures, max_positions)
    dump(out / "models.json", models)
    all_cases = []
    for case_index,(case_name,model_name,batch,tokens) in enumerate(cases):
        directory = fixtures / model_name
        prompt = [[1+((b*37+t*13+case_index*7)% (MODELS[model_name]["vocab_size"]-1))
                   for t in range(tokens)] for b in range(batch)]
        req = {"prompt":prompt,"steps":STEPS}
        dump(directory / "request.json", req)
        case_dir = out / case_name
        case_dir.mkdir()
        dump(case_dir / "request.json", req)
        samples = {label: [] for label in participants}
        diagnostics, canonical, observations, schedule, setup = {}, {}, {}, [], {}
        devices = set()
        for round_index in range(ROUNDS):
            run_order = order(round_index,case_index,participants)
            schedule.append(run_order)
            for label in run_order:
                output = case_dir / f"{label}-r{round_index}"
                env = dict(os.environ)
                if label == "torch":
                    cmd = [sys.executable,str(Path(__file__).resolve()),"torch-worker",
                           str(directory),str(output)]
                else:
                    lot,mode = label.split("-")
                    env["GITHUB_SHA"] = commits[lot]
                    cmd = [str(workers[lot]),str(directory),str(output),mode,
                           "diagnostic" if round_index == 0 else "plain"]
                run = subprocess.run(cmd,env=env,capture_output=True,text=True,timeout=240)
                output.with_suffix(".log").write_text(run.stdout+run.stderr)
                run.check_returncode()
                receipt = read(output.with_suffix(".json"))
                assert receipt["success"] is True
                assert (receipt["batch"],receipt["prompt_tokens"],receipt["steps"]) == (batch,tokens,STEPS)
                p = receipt["plain"]
                validate_phase(p,tokens,REPEATS,False)
                if label != "torch":
                    assert receipt["commit"] == commits[lot]
                    assert p["cache_on"] == (mode=="on")
                    assert p["is_gpu"] == (os.environ["NIMML_OPENCL_TEST_DEVICE"]=="gpu")
                    devices.add((p["device"],p["platform"],p["version"],p["is_gpu"]))
                    assert p["outstanding_device_bytes"] == p["reserved_bytes_after_trim"] == 0
                    if round_index == 0:
                        diag = receipt["diagnostic"]
                        validate_phase(diag,tokens,1,True)
                        assert diag["device"]==p["device"] and diag["cache_on"]==p["cache_on"]
                        assert diag["outstanding_device_bytes"]==diag["reserved_bytes_after_trim"]==0
                        diagnostics[label]=diag["samples"]
                    else:
                        assert receipt["diagnostic"] is None
                else:
                    assert p["threads"]==2 and p["is_gpu"] is False
                sample_file=output.with_suffix(".safetensors")
                values=load_file(sample_file)
                assert set(values) == {"prefill"} | {
                    key for j in range(STEPS) for key in (f"token_{j}",f"logits_{j}")}
                if label in canonical:
                    compare(canonical[label],values,exact=True)
                else:
                    canonical[label]=values
                # Preserve raw JSON, logs and observation hash for every run;
                # retain full observations once for CPU reference, lot108 and candidate.
                observations[output.name]=digest(sample_file)
                if round_index!=0 or label not in ("torch","108-on","110-on","111-on","112-on","113-on","114-on","115-on","116-on","117-on","118-on","119-on","candidate-on"):
                    sample_file.unlink()
                samples[label].extend(dict(row, round=round_index) for row in p["samples"])
                setup.setdefault(label,[]).append({key:p[key] for key in
                    ("context_ns","model_load_ns","session_setup_ns","model_bytes","kv_capacity_bytes")
                    if key in p})
                print("PASS",case_name,label,"round",round_index,flush=True)
        assert len(devices)==1
        ref=canonical["torch"]
        first=canonical[f"{pairs[0][0]}-off"]
        errors={}
        for label in participants:
            if label!="torch":
                compare(first,canonical[label],exact=True)
                errors[label]=compare(ref,canonical[label])
        rows={}
        for label,series in samples.items():
            pre=[s["wall_ns"] for s in series if s["phase"]=="prefill"]
            dec=[s["wall_ns"] for s in series if s["phase"]=="greedy_decode"]
            assert len(pre)==ROUNDS*REPEATS and len(dec)==ROUNDS*REPEATS*STEPS
            # Aggregate time includes actual batch token count, not just calls.
            rows[label]={"prefill":distribution(pre),"greedy_decode":distribution(dec),
                         "prefill_tokens_per_second":batch*tokens*1e9/statistics.median(pre),
                         "decode_tokens_per_second":batch*1e9/statistics.median(dec),
                         "decode_by_prefix":{str(tokens+j):distribution(
                             [s["wall_ns"] for s in series if s["step"]==j])
                             for j in range(STEPS)}}
            if label!="torch":
                rows[label]["prefill_native_creates"]=[s["native_creates"] for s in series if s["phase"]=="prefill"]
                rows[label]["decode_native_creates"]=[s["native_creates"] for s in series if s["phase"]=="greedy_decode"]
                rows[label]["max_abs_logit_error_vs_torch"]=errors[label]
        paired={}
        for mode in ("off","on"):
            for old,new in pairs:
                before,after=f"{old}-{mode}",f"{new}-{mode}"
                paired[f"{before}_to_{after}"]=paired_ratios(samples,before,after)
        for lot in commits:
            paired[f"{lot}-off_to_{lot}-on"]=paired_ratios(samples,f"{lot}-off",f"{lot}-on")
        result={"case":case_name,"model":model_name,"batch":batch,"prompt_tokens":tokens,
                "decode_steps":STEPS,"order":schedule,"device":list(devices)[0],
                "rows":rows,"setup":setup,"diagnostics":diagnostics,
                "paired_round_speedups":paired,
                "observation_hashes":observations,"native_versions_bitwise":True,
                "torch_parity":True}
        if args.long_prefill and pairs == [("117","candidate")] and not result["device"][3]:
            result["prefill_score_profile_deltas"] = validate_prefill_score_profiles(
                diagnostics, MODELS[model_name], batch, tokens)
        if pairs == [("118","candidate")] and not result["device"][3]:
            result["gemm8_profile_parity"] = validate_gemm8_profiles(diagnostics)
        if pairs == [("119","candidate")] and not result["device"][3]:
            result["vector_attention_profile_parity"] = validate_gemm8_profiles(diagnostics,"119")
        dump(case_dir / "comparison.json",result)
        all_cases.append(result)
    for name in models:
        assert digest(fixtures / name / "model.safetensors")==models[name]["weights_sha256"]
        assert digest(fixtures / name / "config.json")==models[name]["config_sha256"]
    dump(out / "summary.json",{
        "schema":"nimml-decoder-latency-campaign/v1","success":True,
        "source_commit":current_commit,
        "long_prefill":args.long_prefill,"max_position_embeddings":max_positions,
        "engine_commits":commits,"worker_sha256":hashes,"models":models,
        "rounds":ROUNDS,"repeats_per_round":REPEATS,"warmups_per_round":WARMUP,
        "atol":ATOL,"rtol":RTOL,"pocl_threads":os.environ.get("POCL_MAX_PTHREAD_COUNT"),
        "python":sys.version,"torch":torch.__version__,"transformers":transformers.__version__,
        "safetensors":safetensors.__version__,"numpy":numpy.__version__,
        "platform":platform.platform(),"cpu_affinity":sorted(os.sched_getaffinity(0)),
        "original_allowed_cpus":allowed,"cases":all_cases,
        "notes":"Wall timings on ordinary contexts; diagnostic event durations separate. Fixed native KV allocation excluded from prefill; HF dynamic cache allocation included. No latency threshold; small untrained fixtures, not production throughput."})
    dump(out / "sha256.json",{p.relative_to(out).as_posix():digest(p)
                             for p in sorted(out.rglob("*")) if p.is_file()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    worker=sub.add_parser("torch-worker")
    worker.add_argument("directory",type=Path)
    worker.add_argument("output",type=Path)
    campaign=sub.add_parser("campaign")
    campaign.add_argument("--output",type=Path,required=True)
    campaign.add_argument("--fixtures",type=Path,required=True)
    for lot in COMMITS:
        campaign.add_argument("--lot"+lot,type=Path)
    campaign.add_argument("--lot110",type=Path,
                          help="exact merged lot 110 baseline for candidate mode")
    campaign.add_argument("--lot111",type=Path,
                          help="exact merged lot 111 baseline for candidate mode")
    campaign.add_argument("--lot112",type=Path,
                          help="exact merged lot 112 baseline for candidate mode")
    campaign.add_argument("--lot113",type=Path,
                          help="exact merged lot 113 baseline for candidate mode")
    campaign.add_argument("--lot114",type=Path,
                          help="exact merged lot 114 baseline for candidate mode")
    campaign.add_argument("--lot115",type=Path,
                          help="exact merged lot 115 baseline for candidate mode")
    campaign.add_argument("--lot116",type=Path,
                          help="exact merged lot 116 baseline for candidate mode")
    campaign.add_argument("--lot117",type=Path,
                          help="exact merged lot 117 baseline for candidate mode")
    campaign.add_argument("--lot118",type=Path,
                          help="exact merged lot 118 baseline for candidate mode")
    campaign.add_argument("--lot119",type=Path,
                          help="exact merged lot 119 baseline for candidate mode")
    campaign.add_argument("--long-prefill",action="store_true",
                          help="add 256/512-token workloads; use 1024-position fixtures")
    campaign.add_argument("--candidate",type=Path,
                          help="compare exact merged 108 or 110–119 against current HEAD")
    args=parser.parse_args()
    if args.command=="torch-worker":
        torch_worker(args.directory,args.output)
    else:
        run_campaign(args)


if __name__=="__main__":
    main()
