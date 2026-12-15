#!/usr/bin/env python3
"""Regenerate tests/fixtures/gpt2/{encode,decode,pretok}_fixtures.json via transformers."""
from __future__ import annotations

import json
from pathlib import Path

import regex as re
from transformers import GPT2Tokenizer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests/fixtures/gpt2"
PAT = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)

CASES = [
    "",
    " ",
    "Hello",
    "Hello world",
    " Hello",
    "Hello  world",
    "\n",
    "a\nb",
    "café",
    "🐈",
    "I'm",
    "don't",
    "we'll",
    "123",
    "  42",
    "Hello, world!",
    "\tTab",
    "Unicode — dash",
    "mix café 🐈 and 123",
    "A" * 20,
    "\u00a0nbsp",
    "你好",
]


def main() -> None:
    tok = GPT2Tokenizer.from_pretrained("sshleifer/tiny-gpt2")
    tok.save_pretrained(OUT)
    encode = {
        "model": "sshleifer/tiny-gpt2",
        "add_special_tokens": False,
        "cases": [
            {"text": t, "ids": tok.encode(t, add_special_tokens=False)} for t in CASES
        ],
    }
    (OUT / "encode_fixtures.json").write_text(
        json.dumps(encode, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    pretok = {
        "cases": [
            {"text": t, "parts": [m.group() for m in PAT.finditer(t)]} for t in CASES
        ]
    }
    (OUT / "pretok_fixtures.json").write_text(
        json.dumps(pretok, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    dec_cases = []
    for t in ["Hello world", "café 🐈", "I'm 123"]:
        ids = tok.encode(t, add_special_tokens=False)
        dec_cases.append({"ids": ids, "text": tok.decode(ids)})
    (OUT / "decode_fixtures.json").write_text(
        json.dumps({"cases": dec_cases}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote fixtures under {OUT}")


if __name__ == "__main__":
    main()
