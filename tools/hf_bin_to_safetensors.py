#!/usr/bin/env python3
"""Dev helper: convert a Hugging Face pytorch_model.bin (or state dict) to SafeTensors.

Not used by the Nim runtime. Requires: torch, safetensors.

Example:
  python tools/hf_bin_to_safetensors.py \\
    --bin /path/to/pytorch_model.bin \\
    --out /path/to/model.safetensors
"""
from __future__ import annotations

import argparse
import sys


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bin", required=True, help="Path to pytorch_model.bin")
    p.add_argument("--out", required=True, help="Output .safetensors path")
    args = p.parse_args()
    try:
        import torch
        from safetensors.torch import save_file
    except ImportError as e:
        print("need torch + safetensors:", e, file=sys.stderr)
        return 2
    obj = torch.load(args.bin, map_location="cpu", weights_only=True)
    if isinstance(obj, dict) and "state_dict" in obj:
        obj = obj["state_dict"]
    if not isinstance(obj, dict):
        print("unexpected checkpoint type", type(obj), file=sys.stderr)
        return 1
    tensors = {}
    for k, v in obj.items():
        if hasattr(v, "detach"):
            t = v.detach().cpu().contiguous()
            if t.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                t = t.float()
            tensors[k] = t
    save_file(tensors, args.out)
    print(f"wrote {len(tensors)} tensors → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
