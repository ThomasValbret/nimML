"""Independent, fail-closed real-image qualification for the optional OpenCL API.

No speed comparison. PyTorch CPU is an external numerical/quality reference;
PoCL CPU is explicitly not a physical GPU. All reference inputs are local.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from safetensors.numpy import load_file, save_file

SHAPES = {"w0": (8, 1, 3, 3), "b0": (8,), "w1": (16, 8, 3, 3),
          "b1": (16,), "w2": (64, 10), "b2": (10,)}
SEED, EPOCHS, BATCH, PAUSE = 42, 8, 64, 5
AUDIT_STEPS = 12


def require(ok: bool, message: str) -> None:
    if not ok:
        raise AssertionError(message)


def dump(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def f32(value: object) -> np.ndarray:
    return np.ascontiguousarray(value, dtype=np.float32)


def fixture(root: Path) -> dict:
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    data = load_digits()
    require(data.images.shape == (1797, 8, 8), "unexpected Digits source geometry")
    all_rows = np.arange(len(data.target))
    train, test = train_test_split(all_rows, test_size=0.25, stratify=data.target,
                                  random_state=SEED)
    require(not set(train) & set(test), "holdout overlap")
    require(sorted(np.concatenate((train, test))) == list(all_rows), "split coverage")
    # Fixed physical pixel range, NOT statistics learned on train+test.
    images = f32(data.images[:, None] / 16.0)
    labels = f32(data.target[:, None])
    tensors = {"train_x": images[train], "train_y": labels[train],
               "test_x": images[test], "test_y": labels[test]}
    rng = np.random.default_rng(SEED)
    for key, shape in SHAPES.items():
        fan = math.prod(shape[1:]) if len(shape) == 4 else shape[0]
        if key.startswith("b"):
            value = np.full(shape, 0.01, dtype=np.float32)
        else:
            bound = math.sqrt((6 if len(shape) == 4 else 3) / fan)
            value = f32(rng.uniform(-bound, bound, shape))
        tensors[key] = value
    save_file(tensors, root / "fixture.safetensors")
    hyper = {"beta1": float(np.float32(0.9)), "beta2": float(np.float32(0.999)),
             "epsilon": float(np.float32(1e-8)), "weight_decay": float(np.float32(0.001))}
    config = {"schema": "nimml-opencl-digits/v1", "seed": SEED, "epochs": EPOCHS,
              "batch_size": BATCH, "pause": PAUSE, "optimizer": hyper,
              "rates": [float(np.float32(0.01))] * 4 + [float(np.float32(0.003))] * 4,
              "audit_steps": AUDIT_STEPS,
              "audit_batches": [[19*i, (1, 7, 17, 31)[i % 4]] for i in range(AUDIT_STEPS)],
              "audit_epsilon": float(np.float32(1e-4)),
              "train_rows": train.tolist(), "test_rows": test.tolist(),
              "normalization": "fixed pixel value / 16; no fitted preprocessing",
              "dataset_sha256": hashlib.sha256(data.images.astype('<f8').tobytes() +
                    data.target.astype('<i8').tobytes()).hexdigest(),
              "fixture_sha256": digest(root / "fixture.safetensors")}
    dump(root / "case.json", config)
    return config


def compare(actual: np.ndarray, expected: np.ndarray, atol=3e-5, rtol=3e-4) -> dict:
    require(actual.dtype == np.float32, "native observation must be FP32")
    require(actual.shape == expected.shape and actual.size > 0, "shape/empty mismatch")
    require(np.isfinite(actual).all() and np.isfinite(expected).all(), "nonfinite tensor")
    error = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    ratio = error / (atol + rtol * np.abs(expected.astype(np.float64)))
    require(np.all(ratio <= 1), f"numeric mismatch; tolerance ratio={ratio.max():.6g}")
    return {"max_abs_error": float(error.max()), "max_tolerance_ratio": float(ratio.max()),
            "atol": atol, "rtol": rtol}


def state_keys(kind: str, step: int) -> set[str]:
    keys = set(SHAPES)
    if kind != "sgd" and step:
        keys |= {prefix + key for key in SHAPES for prefix in ("m_", "v_")}
    return keys


def check_state(state: dict, kind: str, step: int) -> None:
    require(set(state) == state_keys(kind, step), "missing/extra parameter or moment")
    for key, value in state.items():
        base = key[2:] if key.startswith(("m_", "v_")) else key
        require(value.shape == SHAPES[base] and value.dtype == np.float32,
                "invalid state shape/dtype: " + key)
        require(np.isfinite(value).all(), "nonfinite state: " + key)
        if key.startswith("v_"):
            require(np.all(value >= 0), "negative variance")


def torch_model(state: dict, dtype):
    import torch
    import torch.nn.functional as F

    class Reference(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.ParameterDict({k: torch.nn.Parameter(
                torch.tensor(state[k].copy(), dtype=dtype)) for k in SHAPES})

        def forward(self, x):
            h = F.max_pool2d(F.relu(F.conv2d(x, self.p['w0'], self.p['b0'], padding=1)), 2)
            h = F.avg_pool2d(F.relu(F.conv2d(h, self.p['w1'], self.p['b1'], padding=1)), 2)
            return h.flatten(1) @ self.p['w2'] + self.p['b2']

    return Reference()


def optimizer(model, kind: str, cfg: dict, rate: float, state=None, step=0, audit=False):
    import torch

    h = cfg["optimizer"]
    if kind == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=rate, foreach=False)
    else:
        cls = torch.optim.Adam if kind == "adam" else torch.optim.AdamW
        opt = cls(model.parameters(), lr=rate, betas=(h['beta1'], h['beta2']),
                  eps=cfg['audit_epsilon'] if audit else h['epsilon'],
                  weight_decay=h['weight_decay'], foreach=False, fused=False)
        if step:
            for key, param in model.p.items():
                opt.state[param] = {"step": torch.tensor(float(step)),
                    "exp_avg": torch.tensor(state['m_' + key], dtype=param.dtype),
                    "exp_avg_sq": torch.tensor(state['v_' + key], dtype=param.dtype)}
    return opt


def torch_step(state: dict, x, y, kind: str, cfg: dict, step: int, rate: float, dtype):
    import torch
    import torch.nn.functional as F

    model = torch_model(state, dtype)
    opt = optimizer(model, kind, cfg, rate, state, step, audit=True)
    logits = model(torch.tensor(x, dtype=dtype))
    loss = F.cross_entropy(logits, torch.tensor(y.reshape(-1), dtype=torch.int64))
    loss.backward()
    opt.step()
    after = {key: p.detach().numpy().copy() for key, p in model.p.items()}
    if kind != "sgd":
        for key, param in model.p.items():
            after['m_' + key] = opt.state[param]['exp_avg'].numpy().copy()
            after['v_' + key] = opt.state[param]['exp_avg_sq'].numpy().copy()
    return logits.detach().numpy(), float(loss.detach()), after


def audit_rate(kind: str, step: int) -> float:
    return float(np.float32((0.03 if kind == 'sgd' else 0.003) if step < 6 else
                           (0.007 if kind == 'sgd' else 0.001)))


def verify_audits(root: Path, cfg: dict, data: dict) -> list:
    import torch

    reports = []
    for kind in ('sgd', 'adam', 'adamw'):
        previous = {k: data[k] for k in SHAPES}
        directory = root / ('audit-' + kind)
        require(len(list(directory.glob('step-*.safetensors'))) == AUDIT_STEPS,
                "incomplete audit file set")
        worst = 0.0
        for i, (start, count) in enumerate(cfg['audit_batches']):
            raw = load_file(directory / f'step-{i+1}.safetensors')
            require(set(raw) == state_keys(kind, i+1) | {'logits', 'loss'}, "audit key set")
            actual = {k: v for k, v in raw.items() if k not in ('logits', 'loss')}
            check_state(previous, kind, i)
            check_state(actual, kind, i+1)
            # Independent conditional step, not a drift-prone FP64 replay:
            # use the observed PRE-step parameters and moments, never gradients.
            logits, loss, expected = torch_step(previous,
                data['train_x'][start:start+count], data['train_y'][start:start+count],
                kind, cfg, i, audit_rate(kind, i), torch.float64)
            checks = [compare(raw['logits'], logits),
                      compare(raw['loss'], np.array([loss]))]
            for key in actual:
                checks.append(compare(actual[key], expected[key]))
            worst = max(worst, *(c['max_tolerance_ratio'] for c in checks))
            previous = actual
        reports.append({'optimizer': kind, 'steps': AUDIT_STEPS,
                        'oracle': 'PyTorch FP64 independent step from observed pre-state',
                        'max_tolerance_ratio': worst})
    return reports


def validate_history(history: list, cfg: dict, rows: int) -> None:
    batches = (rows - 1) // cfg['batch_size'] + 1
    require(len(history) == batches * cfg['epochs'], "missing training steps")
    for epoch in range(cfg['epochs']):
        seen = []
        for batch in range(batches):
            s = epoch * batches + batch
            item = history[s]
            indices = item['indices']
            expected_size = min(cfg['batch_size'], rows - batch*cfg['batch_size'])
            require(item['step'] == s+1 and item['epoch'] == epoch+1 and item['batch'] == batch,
                    "invalid training progress")
            require(len(indices) == expected_size and
                    all(type(i) is int and 0 <= i < rows for i in indices), "invalid batch rows")
            require(item['rate'] == cfg['rates'][epoch] and
                    math.isfinite(item['loss']) and item['loss'] >= 0, "invalid loss/rate")
            seen.extend(indices)
        require(sorted(seen) == list(range(rows)), "epoch duplicates, missing rows or leakage")


def check_predictions(raw: dict, expected: np.ndarray, labels: np.ndarray) -> dict:
    require(set(raw) == {'logits', 'probabilities', 'cpu_logits'}, "prediction key set")
    logits = raw['logits']
    checks = {'torch_same_weights': compare(logits, expected, 2e-4, 5e-4),
              'cpu_export': compare(raw['cpu_logits'], logits, 2e-4, 5e-4)}
    shifted = logits.astype(np.float64) - logits.max(axis=1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    checks['softmax'] = compare(raw['probabilities'], probabilities, 2e-6, 2e-5)
    require(np.all(raw['probabilities'] >= 0) and np.all(raw['probabilities'] <= 1),
            "invalid probabilities")
    target = labels.reshape(-1).astype(int)
    predicted = logits.argmax(axis=1)
    ce = float(np.mean(np.log(np.exp(shifted).sum(axis=1)) -
                       shifted[np.arange(len(target)), target]))
    confusion = np.zeros((10, 10), dtype=int)
    np.add.at(confusion, (target, predicted), 1)
    return {'accuracy': float(np.mean(predicted == target)), 'cross_entropy': ce,
            'confusion_matrix': confusion.tolist(), 'checks': checks}


def verify_quality(root: Path, cfg: dict, data: dict) -> dict:
    import torch
    import torch.nn.functional as F

    history = json.loads((root / 'continuous' / 'history.json').read_text())
    rows = len(data['train_y'])
    validate_history(history, cfg, rows)
    raw_state = load_file(root / 'continuous' / 'state.safetensors')
    check_state(raw_state, 'adamw', len(history))
    reference = torch_model(raw_state, torch.float64)
    with torch.inference_mode():
        expected = reference(torch.tensor(data['test_x'], dtype=torch.float64)).numpy()
    score = check_predictions(load_file(root / 'continuous' / 'predictions.safetensors'),
                              expected, data['test_y'])
    native = json.loads((root / 'continuous' / 'metrics.json').read_text())
    require(abs(score['accuracy'] - native['accuracy']) < 2e-6, 'native weighted accuracy')
    require(abs(score['cross_entropy'] - native['loss']) < 2e-4, 'native weighted loss')
    require(native['steps'] == len(history), 'native step count')
    # Independent end-to-end FP32 training with identical initial bytes, exact
    # recorded batches, and rate schedule. No claim of identical FP32 trajectory.
    model = torch_model(data, torch.float32)
    opt = optimizer(model, 'adamw', cfg, cfg['rates'][0])
    for item in history:
        opt.param_groups[0]['lr'] = item['rate']
        idx = item['indices']
        opt.zero_grad(set_to_none=True)
        logits = model(torch.from_numpy(data['train_x'][idx]))
        loss = F.cross_entropy(logits, torch.tensor(data['train_y'][idx].reshape(-1), dtype=torch.int64))
        loss.backward()
        opt.step()
    with torch.inference_mode():
        logits = model(torch.from_numpy(data['test_x']))
        ref_accuracy = float(np.mean(logits.argmax(dim=1).numpy() == data['test_y'].reshape(-1)))
        ref_loss = float(F.cross_entropy(logits, torch.tensor(data['test_y'].reshape(-1), dtype=torch.int64)))
    require(score['accuracy'] >= 0.85 and ref_accuracy >= 0.85, 'held-out quality floor')
    require(score['accuracy'] + 0.03 >= ref_accuracy, 'held-out accuracy differs by >3 percentage points')
    score.update(torch_replay_accuracy=ref_accuracy, torch_replay_cross_entropy=ref_loss,
                 steps=len(history), train_rows=rows, test_rows=len(data['test_y']),
                 accuracy_floor=0.85, allowed_accuracy_gap=0.03)
    return score


def verify_resume(root: Path, cfg: dict) -> dict:
    continuous = root / 'continuous'
    resumed = root / 'resumed'
    files = ['checkpoint/session.json', 'checkpoint/manifest.json',
             'checkpoint/model/state.json', 'checkpoint/model/manifest.json',
             'checkpoint/model/tensors.safetensors', 'state.safetensors',
             'predictions.safetensors']
    for name in files:
        require(digest(continuous / name) == digest(resumed / name), 'restart differs: ' + name)
    history = json.loads((continuous / 'history.json').read_text())
    tail = json.loads((resumed / 'history.json').read_text())
    require(tail == history[cfg['pause']:], 'resumed loss/order/rate trajectory differs')
    return {'separate_process': True, 'resume_after': cfg['pause'], 'steps': len(history),
            'bitwise_state_and_predictions': True}


def run_worker(binary: Path, root: Path, mode: str, device: str) -> dict:
    path = root / (mode + '.log')
    with path.open('w') as stream:
        try:
            subprocess.run([str(binary.resolve()), mode, str(root), device], check=True,
                           stdout=stream, stderr=subprocess.STDOUT, timeout=900)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            stream.flush()
            print(path.read_text(errors='replace')[-12000:], file=sys.stderr)
            raise
    report = json.loads((root / ('device-' + mode + '.json')).read_text())
    require(report['success'] is True and report['is_gpu'] == (device == 'gpu') and
            report['hardware_qualified'] == report['is_gpu'] and report['mode'] == mode,
            'missing/incorrect device qualification receipt')
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'gpu'], default='gpu')
    args = parser.parse_args()
    import sklearn
    import torch
    import safetensors

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    dump(root / 'environment.json', {'python': sys.version, 'numpy': np.__version__,
        'sklearn': sklearn.__version__, 'torch': torch.__version__, 'safetensors': safetensors.__version__,
        'commit': os.environ.get('GITHUB_SHA', 'local'), 'device_requested': args.device,
        'worker_sha256': digest(args.worker.resolve())})
    cfg = fixture(root)
    data = load_file(root / 'fixture.safetensors')
    receipts = [run_worker(args.worker, root, 'audit', args.device)]
    audits = verify_audits(root, cfg, data)
    dump(root / 'audit-report.json', audits)
    print('PASS external optimizer audits:', audits, flush=True)
    receipts.append(run_worker(args.worker, root, 'train', args.device))
    quality = verify_quality(root, cfg, data)
    dump(root / 'quality-report.json', quality)
    print('PASS real-image holdout:', quality, flush=True)
    receipts.append(run_worker(args.worker, root, 'resume', args.device))
    resume = verify_resume(root, cfg)
    require(digest(root / 'fixture.safetensors') == cfg['fixture_sha256'], 'fixture changed')
    require(all(r['device'] == receipts[0]['device'] and r['version'] == receipts[0]['version']
                for r in receipts), 'device changed across processes')
    dump(root / 'report.json', {'schema': cfg['schema'], 'success': True,
        'hardware_qualified': args.device == 'gpu', 'audits': audits, 'quality': quality,
        'resume': resume, 'devices': receipts})
    dump(root / 'sha256.json', {str(p.relative_to(root)): digest(p) for p in sorted(root.rglob('*'))
                               if p.is_file() and p.name != 'sha256.json'})
    print('PASS Digits OpenCL qualification; physical GPU:', args.device == 'gpu', flush=True)


if __name__ == '__main__':
    main()
