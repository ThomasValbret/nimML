"""Lot 87: real-data holdout and independent artifact interoperability checks.

No Hub downloads, pickle loading, or remote custom model code. Python creates
the actual ONNX and SafeTensors artifacts; NimML only consumes those files.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from safetensors.numpy import load_file, save_file

SEED = 42
MAX_HF_BYTES = 256 * 1024 * 1024


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def f32(x):
    return np.ascontiguousarray(x, dtype=np.float32)


def split_data(data, target, stratify):
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    train, test = train_test_split(
        np.arange(len(target)), test_size=0.3, random_state=SEED,
        stratify=target if stratify else None)
    if len(set(train) & set(test)) or len(train) + len(test) != len(target):
        raise AssertionError("invalid holdout")
    scaler = StandardScaler().fit(data[train])
    tensors = {
        "train_x": f32(scaler.transform(data[train])),
        "train_y": f32(target[train].reshape(-1, 1)),
        "test_x": f32(scaler.transform(data[test])),
        "test_y": f32(target[test].reshape(-1, 1)),
    }
    meta = {"train_rows": train.tolist(), "test_rows": test.tolist(),
            "train_mean": scaler.mean_.tolist(), "train_scale": scaler.scale_.tolist()}
    return tensors, meta


def iris_fixture(dir):
    from sklearn.datasets import load_iris
    from sklearn.neighbors import KNeighborsClassifier
    import torch
    import onnx
    import onnxruntime as ort

    x, y = load_iris(return_X_y=True)
    data, split = split_data(x, y, True)
    save_file(data, dir / "inputs.safetensors")
    knn = KNeighborsClassifier(n_neighbors=5, algorithm="brute", n_jobs=1)
    knn.fit(data["train_x"], data["train_y"].reshape(-1).astype(int))
    predicted = knn.predict(data["test_x"]).reshape(-1, 1)

    # Real Iris data has ties. Require exact agreement on queries with a
    # well-separated kth-neighbour boundary, and score ALL held-out rows.
    distance = np.sum((data["test_x"].astype(np.float64)[:, None, :] -
                       data["train_x"].astype(np.float64)[None, :, :]) ** 2, axis=-1)
    nearest = np.partition(distance, (4, 5), axis=1)
    safe = nearest[:, 5] - nearest[:, 4] > 1e-4
    if safe.sum() < len(safe) * 0.8:
        raise AssertionError("insufficient unambiguous KNN queries")

    torch.manual_seed(SEED)
    classifier = torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.ReLU(),
                                     torch.nn.Linear(16, 3))
    opt = torch.optim.Adam(classifier.parameters(), lr=0.025)
    features = torch.from_numpy(data["train_x"])
    labels = torch.from_numpy(data["train_y"].reshape(-1).astype(np.int64))
    for _ in range(250):
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(classifier(features), labels)
        loss.backward()
        opt.step()
    classifier.eval()
    test_x = torch.from_numpy(data["test_x"])
    with torch.inference_mode():
        expected = classifier(test_x).numpy()
    if np.mean(expected.argmax(axis=1) == data["test_y"].reshape(-1)) < 0.85:
        raise AssertionError("Iris external classifier failed holdout quality floor")
    # Standard PyTorch exporter, not a graph serialized by NimML.
    torch.onnx.export(classifier, test_x, str(dir / "model.onnx"),
                      input_names=["features"], output_names=["logits"],
                      opset_version=17, dynamo=False, export_params=True)
    onnx.checker.check_model(str(dir / "model.onnx"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    ort_model = ort.InferenceSession(str(dir / "model.onnx"),
                                     sess_options=options,
                                     providers=["CPUExecutionProvider"])
    reference = ort_model.run(["logits"], {"features": data["test_x"]})[0]
    np.testing.assert_allclose(reference, expected, atol=1e-5, rtol=1e-5)
    save_file({"knn": f32(predicted), "knn_unambiguous": f32(safe[:, None]),
               "onnx": f32(reference), "torch": f32(expected)},
              dir / "reference.safetensors")
    write_json(dir / "case.json", {"task": "iris", "dataset": "sklearn.datasets.load_iris",
                                  "split": split, "seed": SEED,
                                  "train_samples": len(data["train_y"]),
                                  "test_samples": len(data["test_y"])})


def diabetes_fixture(dir):
    from sklearn.datasets import load_diabetes
    from sklearn.linear_model import Ridge

    x, y = load_diabetes(return_X_y=True, scaled=False)
    data, split = split_data(x, y, False)
    save_file(data, dir / "inputs.safetensors")
    reference = Ridge(alpha=1.0, solver="svd").fit(
        data["train_x"].astype(np.float64), data["train_y"].astype(np.float64))
    # sklearn Ridge may squeeze a single target to [N] even when trained
    # with a column target. The native regression API uses [N,1].
    pred = np.asarray(reference.predict(data["test_x"].astype(np.float64)))
    expected_rows = data["test_y"].shape[0]
    if pred.shape not in ((expected_rows,), (expected_rows, 1)):
        raise AssertionError(f"unexpected sklearn single-target shape: {pred.shape}")
    pred = pred.reshape(expected_rows, 1)
    save_file({"ridge": f32(pred)}, dir / "reference.safetensors")
    write_json(dir / "case.json", {"task": "diabetes",
                                  "dataset": "sklearn.datasets.load_diabetes(scaled=False)",
                                  "split": split, "seed": SEED, "ridge_alpha": 1.0,
                                  "train_samples": len(data["train_y"]),
                                  "test_samples": len(data["test_y"])})


def hf_fixture(dir, task, tied, local=None):
    import torch
    from transformers import (GPT2Config, GPT2LMHeadModel,
                              LlamaConfig, LlamaForCausalLM)

    torch.manual_seed(SEED)
    model_type = GPT2LMHeadModel if task == "gpt2" else LlamaForCausalLM
    if local is not None:
        # Only the explicitly supplied, local single-file SafeTensors subset.
        # Reject .bin/pickle, shards, custom model code and network fetches.
        config_path, weight_path = local / "config.json", local / "model.safetensors"
        if not config_path.is_file() or not weight_path.is_file():
            raise ValueError("local checkpoint needs config.json and model.safetensors")
        if weight_path.stat().st_size > MAX_HF_BYTES:
            raise ValueError("checkpoint exceeds the 256 MiB native import budget")
        shutil.copyfile(config_path, dir / "config.json")
        shutil.copyfile(weight_path, dir / "model.safetensors")
        model = model_type.from_pretrained(
            str(dir), local_files_only=True, use_safetensors=True,
            attn_implementation="eager", torch_dtype=torch.float32)
        origin = "local SafeTensors checkpoint supplied by caller"
    else:
        if task == "gpt2":
            config = GPT2Config(vocab_size=97, n_positions=32, n_embd=24,
                                n_layer=2, n_head=4, tie_word_embeddings=tied,
                                resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
        else:
            config = LlamaConfig(vocab_size=97, hidden_size=24,
                                 intermediate_size=48, num_hidden_layers=2,
                                 num_attention_heads=4, num_key_value_heads=2,
                                 max_position_embeddings=32, tie_word_embeddings=tied,
                                 attention_dropout=0.0)
        # Explicit eager mode, so the reference semantics are independent
        # of the version's default SDPA dispatch.
        config._attn_implementation = "eager"
        model = model_type(config).float()
        model.save_pretrained(str(dir), safe_serialization=True)
        # Re-read the actual artifact for the reference as well.
        model = model_type.from_pretrained(
            str(dir), local_files_only=True, use_safetensors=True,
            attn_implementation="eager", torch_dtype=torch.float32)
        origin = "seeded Transformers-created SafeTensors; untrained"
    model.eval()
    vocab = int(model.config.vocab_size)
    # Force tokens, including repeats, across both sides of page boundaries.
    ids = [i % vocab for i in (1, 7, 3, 11, 1, 17, 7, 23, 3, 2, 47, 2)]
    if int(model.config.max_position_embeddings) < len(ids):
        raise ValueError("checkpoint context is too short for the reference sequence")
    with torch.inference_mode():
        logits = model(input_ids=torch.tensor([ids]), use_cache=False).logits.cpu().numpy()
    save_file({"logits": f32(logits)}, dir / "reference.safetensors")
    write_json(dir / "case.json", {"task": task, "vocab": vocab, "ids": ids,
                                  "prefix": 5, "origin": origin,
                                  "tied_embeddings": bool(model.config.tie_word_embeddings),
                                  "seed": SEED})


def compare_array(actual, reference, atol, rtol):
    if actual.shape != reference.shape or actual.size == 0:
        raise AssertionError(f"shape mismatch: {actual.shape} != {reference.shape}")
    if not np.isfinite(actual).all() or not np.isfinite(reference).all():
        raise AssertionError("nonfinite reference or observation")
    error = np.abs(actual.astype(np.float64) - reference.astype(np.float64))
    ratio = error / (atol + rtol * np.abs(reference.astype(np.float64)))
    worst = np.unravel_index(int(ratio.argmax()), ratio.shape)
    if ratio[worst] > 1:
        raise AssertionError(f"oracle mismatch at {worst}: {actual[worst]} vs "
                             f"{reference[worst]}; tolerance ratio {ratio[worst]}")
    return {"shape": list(actual.shape), "max_abs_error": float(error.max()),
            "max_tolerance_ratio": float(ratio.max()), "atol": atol, "rtol": rtol}


def qualify(dir):
    cfg = json.loads((dir / "case.json").read_text())
    actual = load_file(dir / "observations.safetensors")
    expected = load_file(dir / "reference.safetensors")
    result = {"case": dir.name, "task": cfg["task"], "checks": {}}
    checks = result["checks"]
    if cfg["task"] == "iris":
        if set(actual) != {"knn", "onnx"}:
            raise AssertionError("unexpected Iris observation names")
        test_y = load_file(dir / "inputs.safetensors")["test_y"]
        pred = actual["knn"]
        safe = expected["knn_unambiguous"].reshape(-1).astype(bool)
        if pred.shape != test_y.shape or not np.isfinite(pred).all():
            raise AssertionError("invalid KNN output")
        if not np.isin(pred, [0, 1, 2]).all():
            raise AssertionError("invalid KNN class")
        np.testing.assert_array_equal(pred[safe], expected["knn"][safe])
        accuracy = float(np.mean(pred == test_y))
        ref_accuracy = float(np.mean(expected["knn"] == test_y))
        if accuracy < 0.85 or accuracy + (1 - safe.mean()) + 1e-12 < ref_accuracy:
            raise AssertionError("KNN held-out accuracy regression")
        checks["knn"] = {"accuracy": accuracy, "sklearn_accuracy": ref_accuracy,
                         "exact_unambiguous_rows": int(safe.sum()), "rows": len(safe),
                         "ambiguous_rows": int((~safe).sum())}
        # Same actual model, independent exporter/runtime.
        checks["onnx_runtime"] = compare_array(actual["onnx"], expected["onnx"], 3e-5, 3e-5)
        checks["torch"] = compare_array(actual["onnx"], expected["torch"], 3e-5, 3e-5)
        labels = actual["onnx"].argmax(axis=1)
        np.testing.assert_array_equal(labels, expected["onnx"].argmax(axis=1))
        checks["onnx_accuracy"] = float(np.mean(labels == test_y.reshape(-1)))
    elif cfg["task"] == "diabetes":
        if set(actual) != {"ridge", "restored"}:
            raise AssertionError("unexpected regression observation names")
        checks["ridge"] = compare_array(actual["ridge"], expected["ridge"], 0.02, 1e-4)
        np.testing.assert_array_equal(actual["ridge"], actual["restored"])
        checks["roundtrip"] = "exact prediction equality"
        y = load_file(dir / "inputs.safetensors")["test_y"].astype(np.float64)
        mse = float(np.mean((actual["ridge"].astype(np.float64) - y) ** 2))
        ref_mse = float(np.mean((expected["ridge"].astype(np.float64) - y) ** 2))
        r2 = 1 - mse / float(np.mean((y - y.mean()) ** 2))
        if r2 < 0.25:
            raise AssertionError("Ridge failed holdout quality floor")
        checks["heldout"] = {"rmse": mse**0.5, "sklearn_rmse": ref_mse**0.5, "r2": r2}
    else:
        if set(actual) != {"full", "contiguous", "paged"}:
            raise AssertionError("missing full/cached LM observations")
        for key in ("full", "contiguous", "paged"):
            checks[key] = compare_array(actual[key], expected["logits"], 1e-4, 3e-4)
        for key in ("contiguous", "paged"):
            checks[key + "_vs_full"] = compare_array(actual[key], actual["full"],
                                                      1e-4, 3e-4)
        # No greedy claim where the reference's first two logits are tied.
        ref = expected["logits"]
        top = np.partition(ref, -2, axis=-1)[..., -2:]
        stable = top[..., 1] - top[..., 0] > 2 * (1e-4 + 3e-4 * np.max(np.abs(ref), axis=-1))
        for key in actual:
            np.testing.assert_array_equal(actual[key].argmax(axis=-1)[stable],
                                          ref.argmax(axis=-1)[stable])
        checks["stable_argmax_rows"] = int(stable.sum())
        result["origin"] = cfg["origin"]
        result["tied_embeddings"] = cfg["tied_embeddings"]
    result["files_sha256"] = {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(dir.iterdir()) if f.is_file() and f.name != "qualification.json"}
    write_json(dir / "qualification.json", result)
    print("PASS", dir.name, json.dumps(checks, allow_nan=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpt2-dir", type=Path)
    parser.add_argument("--llama-dir", type=Path)
    args = parser.parse_args()
    import torch
    import sklearn
    import transformers
    import onnx
    import onnxruntime
    import safetensors

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    cases = [
        ("iris", iris_fixture), ("diabetes", diabetes_fixture),
        ("gpt2-tied", lambda d: hf_fixture(d, "gpt2", True)),
        ("gpt2-untied", lambda d: hf_fixture(d, "gpt2", False)),
        ("llama-gqa", lambda d: hf_fixture(d, "llama", False)),
    ]
    if args.gpt2_dir is not None:
        cases.append(("gpt2-local", lambda d: hf_fixture(d, "gpt2", True, args.gpt2_dir)))
    if args.llama_dir is not None:
        cases.append(("llama-local", lambda d: hf_fixture(d, "llama", False, args.llama_dir)))
    write_json(output / "environment.json", {
        "python": sys.version, "numpy": np.__version__, "torch": torch.__version__,
        "sklearn": sklearn.__version__, "transformers": transformers.__version__,
        "onnx": onnx.__version__, "onnxruntime": onnxruntime.__version__,
        "safetensors": safetensors.__version__, "seed": SEED,
        "worker_sha256": hashlib.sha256(args.worker.resolve().read_bytes()).hexdigest(),
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    })
    results = []
    for name, make in cases:
        dir = output / name
        dir.mkdir()
        make(dir)
        subprocess.run([str(args.worker.resolve()), str(dir)], check=True, timeout=180)
        results.append(qualify(dir))
    write_json(output / "report.json", {"schema": "nimml-interop-reference/v1",
                                        "cases": results})
    print(f"PASS: {len(results)} independent interoperability cases", flush=True)


if __name__ == "__main__":
    main()
