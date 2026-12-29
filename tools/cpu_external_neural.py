"""Independent FP64 CNN/causal LM oracles and a cached Torch CPU LM worker.

No Nim implementation is imported. The LM oracle recomputes all tokens
using dense NumPy attention, whereas the timed Torch path appends to KV.
"""
import math
import time


def cnn_shapes(dims):
    batch, ci, hidden, co, h, w = dims
    return {"x": (batch, ci, h, w), "y": (batch, co, h, w),
            "p0": (hidden, ci, 3, 3), "p1": (hidden,),
            "p2": (co, hidden, 3, 3), "p3": (co,)}


def lm_shapes(dims):
    prompt, steps, width, heads, groups, hidden, vocab, depth = dims
    kv_width = groups * (width // heads)
    result = {"ids": (prompt + steps,), "emb": (vocab, width)}
    for i in range(depth):
        b = f"b{i}"
        for norm in ("n1", "n2"):
            result[f"{b}.{norm}.gamma"] = (width,)
            result[f"{b}.{norm}.beta"] = (width,)
        for key, shape in (("q", (width, width)), ("k", (width, kv_width)),
                           ("v", (width, kv_width)), ("o", (width, width)),
                           ("up", (width, hidden)), ("down", (hidden, width))):
            result[f"{b}.{key}"] = shape
    result.update({"final.gamma": (width,), "final.beta": (width,)})
    return result


def neural_fixture_value(rng, task, dims, key, shape):
    import numpy as np
    if task.startswith("lm-") and key == "ids":
        return rng.integers(0, dims[6], size=shape).astype("<f4")
    a = rng.uniform(-0.5, 0.5, size=shape).astype("<f4")
    if task == "cnn":
        if key in ("p0", "p2"):
            a *= np.float32(1 / math.sqrt(math.prod(shape[1:])))
        elif key in ("p1", "p3"):
            a *= np.float32(0.1)
    else:
        if key.endswith(".gamma"):
            a = np.float32(1) + a * np.float32(0.1)
        elif key.endswith(".beta"):
            a *= np.float32(0.1)
        elif key != "emb":
            a *= np.float32(1 / math.sqrt(shape[0]))
    return a


def conv_forward(x, w, bias):
    """NCHW, cross-correlation, stride 1, same zero padding, FP64."""
    import numpy as np
    h, width = x.shape[2:]
    padded = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    out = np.broadcast_to(bias[None, :, None, None],
                          (x.shape[0], w.shape[0], h, width)).copy()
    for i in range(3):
        for j in range(3):
            out += np.einsum("bihw,oi->bohw", padded[:, :, i:i+h, j:j+width],
                             w[:, :, i, j], optimize=True)
    return out


def conv_backward(x, w, grad):
    import numpy as np
    h, width = x.shape[2:]
    padded = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    dx = np.zeros_like(padded)
    dw = np.empty_like(w)
    for i in range(3):
        for j in range(3):
            dw[:, :, i, j] = np.einsum("bohw,bihw->oi", grad,
                                      padded[:, :, i:i+h, j:j+width], optimize=True)
            dx[:, :, i:i+h, j:j+width] += np.einsum(
                "bohw,oi->bihw", grad, w[:, :, i, j], optimize=True)
    return dx[:, :, 1:h+1, 1:width+1], dw, grad.sum(axis=(0, 2, 3))


def cnn_oracle(a, cfg):
    import numpy as np
    x, y = a["x"], a["y"]
    w1, b1, w2, b2 = [a[f"p{i}"].copy() for i in range(4)]
    losses = []
    for _ in range(cfg["warmup"] + cfg["repeats"]):
        h = np.tanh(conv_forward(x, w1, b1))
        residual = conv_forward(h, w2, b2) - y
        losses.append(np.mean(residual ** 2))
        dh, dw2, db2 = conv_backward(h, w2, 2 * residual / residual.size)
        _, dw1, db1 = conv_backward(x, w1, dh * (1 - h ** 2))
        w1 -= 0.01 * dw1
        b1 -= 0.01 * db1
        w2 -= 0.01 * dw2
        b2 -= 0.01 * db2
    final = conv_forward(np.tanh(conv_forward(x, w1, b1)), w2, b2)
    return [losses, w1, b1, w2, b2, final]


def lm_oracle(a, cfg):
    """Dense FP64 last-logit reference, no KV cache and no Torch."""
    import numpy as np
    prompt, steps, width, heads, groups, hidden, vocab, depth = cfg["dims"]
    size = prompt if cfg["task"] == "lm-prefill" else prompt + steps
    dh = width // heads
    ids = a["ids"][:size].astype(np.int64)
    x = a["emb"][ids]
    angles = np.arange(size)[:, None] * 10000.0 ** (-np.arange(0, dh, 2) / dh)
    cos, sin = np.cos(angles)[None], np.sin(angles)[None]

    def norm(v, key):
        centered = v - v.mean(axis=-1, keepdims=True)
        return (centered / np.sqrt(np.mean(centered**2, axis=-1, keepdims=True)
                                   + 1e-5) * a[key + ".gamma"] + a[key + ".beta"])

    def split(v, nheads):
        return v.reshape(size, nheads, dh).transpose(1, 0, 2)

    def rope(v):
        out = np.empty_like(v)
        out[..., 0::2] = cos * v[..., 0::2] - sin * v[..., 1::2]
        out[..., 1::2] = sin * v[..., 0::2] + cos * v[..., 1::2]
        return out

    mask = np.arange(size)[None, :] <= np.arange(size)[:, None]
    for i in range(depth):
        b = f"b{i}"
        z = norm(x, b + ".n1")
        q = rope(split(z @ a[b + ".q"], heads))
        k = np.repeat(rope(split(z @ a[b + ".k"], groups)), heads // groups, axis=0)
        v = np.repeat(split(z @ a[b + ".v"], groups), heads // groups, axis=0)
        scores = q @ k.transpose(0, 2, 1) / math.sqrt(dh)
        scores = np.where(mask[None], scores, -np.inf)
        probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        attended = (probs @ v).transpose(1, 0, 2).reshape(size, width)
        x = x + attended @ a[b + ".o"]
        z = norm(x, b + ".n2") @ a[b + ".up"]
        x = x + np.maximum(z, 0) @ a[b + ".down"]
    selected = x[-1:] if cfg["task"] == "lm-prefill" else x[prompt:]
    logits = norm(selected, "final") @ a["emb"].T
    # All measured iterations, all appended tokens, every vocabulary logit.
    return np.tile(logits.reshape(-1), cfg["repeats"])


def measure_torch_lm(a, cfg, threads):
    """Full eager causal LM; fixed tokens; contiguous pre-sized Torch KV."""
    import torch
    import torch.nn.functional as F
    from threadpoolctl import threadpool_info, threadpool_limits

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    prompt, steps, width, heads, groups, hidden, vocab, depth = cfg["dims"]
    dh, capacity = width // heads, prompt + steps
    weights = {k: torch.from_numpy(v) for k, v in a.items() if k != "ids"}
    ids = torch.from_numpy(a["ids"]).to(torch.int64)
    inv = 10000.0 ** (-torch.arange(0, dh, 2, dtype=torch.float32) / dh)

    def new_session():
        # Include allocation in prefill; excluded from resident decode.
        return [(torch.empty((1, groups, capacity, dh)),
                 torch.empty((1, groups, capacity, dh))) for _ in range(depth)]

    def norm(x, key):
        return F.layer_norm(x, (width,), weights[key + ".gamma"],
                            weights[key + ".beta"], 1e-5)

    def append(cache, start, chunk):
        count = chunk.numel()
        end = start + count
        x = weights["emb"][chunk].unsqueeze(0)
        pos = torch.arange(start, end)
        angles = pos.to(torch.float32)[:, None] * inv[None]
        co, si = angles.cos()[None, None], angles.sin()[None, None]
        mask = torch.arange(end)[None, :] <= pos[:, None]

        def split(v, nheads):
            return v.reshape(1, count, nheads, dh).transpose(1, 2)

        def rope(v):
            u, z = v[..., 0::2], v[..., 1::2]
            return torch.stack((co*u-si*z, si*u+co*z), dim=-1).flatten(-2)

        for i, (kc, vc) in enumerate(cache):
            b = f"b{i}"
            z = norm(x, b + ".n1")
            q = rope(split(z @ weights[b + ".q"], heads))
            kc[:, :, start:end, :].copy_(rope(split(z @ weights[b + ".k"], groups)))
            vc[:, :, start:end, :].copy_(split(z @ weights[b + ".v"], groups))
            att = F.scaled_dot_product_attention(
                q, kc[:, :, :end, :], vc[:, :, :end, :],
                attn_mask=mask, dropout_p=0.0, enable_gqa=(heads != groups))
            x = x + att.transpose(1, 2).reshape(1, count, width) @ weights[b + ".o"]
            z = norm(x, b + ".n2") @ weights[b + ".up"]
            x = x + F.relu(z) @ weights[b + ".down"]
        return norm(x[:, -1:, :], "final") @ weights["emb"].T

    samples, outputs = [], []
    with threadpool_limits(limits=threads), torch.inference_mode(), \
            torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        pools = threadpool_info()
        for i in range(cfg["warmup"] + cfg["repeats"]):
            observed = []
            if cfg["task"] == "lm-decode":
                cache = new_session()
                append(cache, 0, ids[:prompt])
            start = time.perf_counter_ns()
            if cfg["task"] == "lm-prefill":
                cache = new_session()
                observed.append(append(cache, 0, ids[:prompt]))
            else:
                for j in range(steps):
                    observed.append(append(cache, prompt+j, ids[prompt+j:prompt+j+1]))
            ns = time.perf_counter_ns() - start
            if i >= cfg["warmup"]:
                samples.append(ns)
                outputs.extend(v.numpy() for v in observed)
            del cache
    payload = 2 * depth * groups * capacity * dh * 4
    return outputs, samples, torch.__version__, pools, {
        "kv_allocated_bytes": payload, "kv_reserved_bytes": payload,
        "kv_layout": "contiguous", "attention_backend": "torch SDPA math CPU",
    }
