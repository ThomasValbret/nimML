"""Qualify local Llama checkpoints actually serialized/reloaded by Transformers.

Seeded small untrained models, no downloads or remote model code. Reference
uses CPU float32 compute over the stored F32/F16/BF16 weights. Fixed-step
greedy decoding is compared at every step, not just generated token IDs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
import transformers
import safetensors
from safetensors.torch import load_file, save_file
from transformers import LlamaConfig, LlamaForCausalLM

ATOL, RTOL = 5e-5, 5e-4
SEED = 260106
CASES = (
    ("gqa-f32-untied", torch.float32, 2, False),
    ("mqa-f16-tied", torch.float16, 1, True),
    ("mha-bf16-untied", torch.bfloat16, 4, False),
)
PROMPT = [[1, 7, 3, 11, 1], [2, 9, 4, 9, 6]]
CHUNKS = [2, 1, 2]
STEPS = 6
# Exact previous lot, not a moving branch. Counts are structural, not timing.
BASELINE_COMMIT = "80a8a3871c2dc5ce4d77402a8b51254763ef04e9"
BASELINE_COUNTS = {"kernel_commands": 43, "scalar_bytes": 72,
                   "logical_allocations": 45}
GPU_COUNTS = {"kernel_commands": 67, "scalar_bytes": 72,
              "logical_allocations": 74}
# Two fused residual projections per layer in the two-layer CPU fixture.
OPTIMIZED_CEILINGS = {"kernel_commands": 39, "scalar_bytes": 72,
                      "logical_allocations": 41}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def create_checkpoint(directory, dtype, kv_heads, tied):
    torch.manual_seed(SEED + kv_heads)
    config = LlamaConfig(
        vocab_size=97, hidden_size=24, intermediate_size=40,
        num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=kv_heads, max_position_embeddings=32,
        tie_word_embeddings=tied, attention_bias=False, mlp_bias=False,
        attention_dropout=0.0, rope_theta=10000.0,
    )
    config._attn_implementation = "eager"
    model = LlamaForCausalLM(config).eval().to(dtype=dtype)
    model.save_pretrained(directory, safe_serialization=True)
    del model
    checkpoint = directory / "model.safetensors"
    assert checkpoint.is_file()
    stored = load_file(checkpoint)
    assert all(t.dtype == dtype for t in stored.values())
    if tied:
        assert "lm_head.weight" not in stored
    else:
        assert "lm_head.weight" in stored
    return LlamaForCausalLM.from_pretrained(
        directory, local_files_only=True, use_safetensors=True,
        trust_remote_code=False, attn_implementation="eager",
        torch_dtype=torch.float32,
    ).eval()


@torch.inference_mode()
def reference(model):
    prompt = torch.tensor(PROMPT, dtype=torch.long)
    result = {}
    full = model(input_ids=prompt, use_cache=False).logits
    result["full_prompt"] = full.contiguous().clone()
    cache = None
    offset = 0
    for i, length in enumerate(CHUNKS):
        response = model(input_ids=prompt[:, offset:offset + length],
                         past_key_values=cache, use_cache=True)
        cache = response.past_key_values
        logits = response.logits
        torch.testing.assert_close(logits, full[:, offset:offset + length],
                                   atol=ATOL, rtol=RTOL)
        result[f"chunk_{i}"] = logits.contiguous().clone()
        offset += length
    generated = prompt.clone()
    margins = []
    for i in range(STEPS):
        last = logits[:, -1]
        top = last.topk(2).values
        margins.extend((top[:, 0] - top[:, 1]).tolist())
        token = last.argmax(dim=-1, keepdim=True)
        result[f"token_{i}"] = token.float().contiguous().clone()
        generated = torch.cat((generated, token), dim=1)
        response = model(input_ids=token, past_key_values=cache, use_cache=True)
        cache = response.past_key_values
        logits = response.logits
        # Independently compare HF cache with full causal recomputation.
        recomputed = model(input_ids=generated, use_cache=False).logits[:, -1:]
        torch.testing.assert_close(logits, recomputed, atol=ATOL, rtol=RTOL)
        result[f"logits_{i}"] = logits.contiguous().clone()
    return result, generated.tolist(), min(margins)


def compare(expected, actual):
    assert set(expected) == set(actual), "missing or extra observations"
    maximum = 0.0
    for key in sorted(expected):
        a = actual[key]
        b = expected[key]
        assert a.dtype == b.dtype == torch.float32 and a.shape == b.shape, key
        assert torch.isfinite(a).all() and torch.isfinite(b).all(), key
        if key.startswith("token_"):
            assert torch.equal(a, b), f"greedy token mismatch: {key}"
        else:
            torch.testing.assert_close(a, b, atol=ATOL, rtol=RTOL, msg=key)
            maximum = max(maximum, float((a - b).abs().max()))
    return maximum


def run_case(root, worker, case, source_commit, baseline_worker=None):
    name, dtype, kv, tied = case
    directory = root / name
    directory.mkdir()
    model = create_checkpoint(directory, dtype, kv, tied)
    expected, generated, margin = reference(model)
    write_json(directory / "request.json",
               {"prompt": PROMPT, "chunks": CHUNKS, "steps": STEPS})
    save_file(expected, directory / "reference.safetensors")
    observations = []
    rows = []
    paired = []
    for mode in ("off", "on"):
        output = directory / f"native-{mode}"
        completed = subprocess.run(
            [str(worker), str(directory), str(output), mode],
            check=True, capture_output=True, text=True, timeout=180,
        )
        (directory / f"native-{mode}.log").write_text(completed.stdout + completed.stderr)
        receipt = json.loads(output.with_suffix(".json").read_text())
        assert receipt["success"] is True and receipt["cache_on"] == (mode == "on")
        assert receipt["commit"] == source_commit
        assert receipt["outstanding_device_bytes"] == 0
        assert len(receipt["profiles"]) == STEPS
        assert all(p["uploads"] == 0 and p["scalar_bytes"] > 0
                   for p in receipt["profiles"])
        expected_counts = GPU_COUNTS if receipt["is_gpu"] else OPTIMIZED_CEILINGS
        for p in receipt["profiles"]:
            # Private residual fusion removes one dispatch and one
            # projected tensor per residual, with every validation read retained.
            for key, count in expected_counts.items():
                assert p[key] == count, (key, p[key], count)
        actual = load_file(output.with_suffix(".safetensors"))
        err = compare(expected, actual)
        if baseline_worker is not None:
            baseline_output = directory / f"baseline-{mode}"
            baseline_env = dict(os.environ, GITHUB_SHA=BASELINE_COMMIT)
            old_run = subprocess.run(
                [str(baseline_worker), str(directory), str(baseline_output), mode],
                env=baseline_env, check=True, capture_output=True, text=True, timeout=180,
            )
            (directory / f"baseline-{mode}.log").write_text(old_run.stdout + old_run.stderr)
            old = json.loads(baseline_output.with_suffix(".json").read_text())
            assert old["success"] is True and old["commit"] == BASELINE_COMMIT
            assert old["cache_on"] == receipt["cache_on"]
            assert old["device"] == receipt["device"] and old["is_gpu"] == receipt["is_gpu"]
            assert old["outstanding_device_bytes"] == 0
            assert len(old["profiles"]) == STEPS
            old_actual = load_file(baseline_output.with_suffix(".safetensors"))
            compare(expected, old_actual)
            for key in expected:
                assert torch.equal(actual[key].view(torch.int32),
                                   old_actual[key].view(torch.int32)), key
            for before, after in zip(old["profiles"], receipt["profiles"], strict=True):
                assert before["step"] == after["step"]
                assert before["uploads"] == after["uploads"] == 0
                old_counts = GPU_COUNTS if receipt["is_gpu"] else BASELINE_COUNTS
                for key, count in old_counts.items():
                    assert before[key] == count, (key, before[key], count)
                    assert after[key] == expected_counts[key], key
                if receipt["is_gpu"]:
                    assert after["allocated_bytes"] == before["allocated_bytes"]
                else:
                    # Two residual projections per layer, two layers,
                    # B=2, modelDim=24, four bytes per coefficient.
                    assert before["allocated_bytes"]-after["allocated_bytes"] == 2*2*2*24*4
                paired.append({"cache": mode, "step": after["step"],
                               "before": before, "after": after})
        observations.append(actual)
        rows.append({"cache": mode, "max_abs_logit_error": err,
                     "device": receipt["device"], "is_gpu": receipt["is_gpu"]})
    for key in expected:
        # Exact bits, including signed zeros.
        assert torch.equal(observations[0][key].view(torch.int32),
                           observations[1][key].view(torch.int32)), key
    result = {"case": name, "stored_dtype": str(dtype), "tied_embeddings": tied,
              "kv_heads": kv, "prompt_tokens": len(PROMPT[0]),
              "greedy_steps": STEPS, "generated_ids": generated,
              "minimum_reference_argmax_margin": margin,
              "weights_sha256": digest(directory / "model.safetensors"),
              "config_sha256": digest(directory / "config.json"), "results": rows,
              "paired_lot115_profiles": paired,
              "baseline_bitwise": baseline_worker is not None}
    write_json(directory / "comparison.json", result)
    print("PASS", name, "greedy tokens and logits", rows, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline-worker", type=Path)
    args = parser.parse_args()
    if args.baseline_worker is not None:
        assert digest(args.baseline_worker) != digest(args.worker), "same executable"
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    commit = os.environ.get("GITHUB_SHA") or subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip()
    os.environ["GITHUB_SHA"] = commit
    baseline = args.baseline_worker.resolve() if args.baseline_worker else None
    results = [run_case(args.output, args.worker.resolve(), case, commit, baseline)
               for case in CASES]
    write_json(args.output / "summary.json", {
        "schema": "nimml-opencl-llama-external/v1", "success": True,
        "source_commit": commit, "seed": SEED, "atol": ATOL, "rtol": RTOL,
        "python": sys.version, "torch": torch.__version__, "numpy": np.__version__,
        "transformers": transformers.__version__, "safetensors": safetensors.__version__,
        "worker_sha256": digest(args.worker), "cases": results,
        "baseline_commit": BASELINE_COMMIT if baseline else None,
        "baseline_worker_sha256": digest(baseline) if baseline else None,
        "baseline_counts": BASELINE_COUNTS,
        "gpu_counts": GPU_COUNTS,
        "optimized_count_ceilings": OPTIMIZED_CEILINGS,
        "origin": "seeded untrained Transformers models, serialized then reloaded",
    })
    write_json(args.output / "sha256.json", {
        p.relative_to(args.output).as_posix(): digest(p)
        for p in sorted(args.output.rglob("*")) if p.is_file()
    })


if __name__ == "__main__":
    main()
