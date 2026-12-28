#!/usr/bin/env python3
"""Check the critical instruction sequence in the compiled ELF object."""
import re
import subprocess
import sys
from pathlib import Path


def check(path, objdump):
    listing = subprocess.check_output([objdump, "-d", "--no-show-raw-insn", path], text=True)
    symbols = {}
    body = []
    for line in listing.splitlines():
        label = re.match(r"^\s*\w+ <([^>]+)>:", line)
        if label:
            body = symbols.setdefault(label[1], [])
        insn = re.match(r"^\s*[a-f0-9]+:\s+(\w+)\s*(.*)", line)
        if insn:
            body.append(insn.groups())
    arm = "nml_gemv_neon_f32" in symbols
    families = {"gemv": ["f32", "f64", "wide", "residual"], "strict": ["f32", "f64"],
                "ordered": ["f32", "f64", "wide"], "accurate": ["f32", "f64"],
                "kv": ["wide", "residual"], "small": ["wide", "residual"]}
    count = 0
    for family, modes in families.items():
        for mode in modes:
            name = f"nml_{family}_{'neon' if arm else 'avx512'}_{mode}"
            body = symbols[name]
            single = family in ("strict", "gemv") and mode == "f32"
            op = "facge" if arm else ("vrangeps" if single else "vrangepd")
            indices = [i for i, (code, _) in enumerate(body) if code == op]
            assert indices, name
            for i in indices:
                if arm:
                    assert (".4s" if single else ".2d") in body[i][1], name
                    assert [code for code, _ in body[i+1:i+4]] == ["eor", "bsl", "eor"], name
                else:
                    assert "$0x7," in body[i][1] and body[i+1][0] == "vpternlogd", name
                    assert "$0x96," in body[i+1][1], name
            if not arm:
                narrow = symbols[name.replace("avx512", "avx2")]
                assert not any(code.startswith("vrange") or "zmm" in args for code, args in narrow), name
            count += 1
    print("PASS", Path(path).name, count, "NEON kernels" if arm else "AVX-512 kernels and AVX2 controls")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for qualification")
    check(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "objdump")
