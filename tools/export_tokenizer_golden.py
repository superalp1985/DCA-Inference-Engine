#!/usr/bin/env python3
r"""Export tokenizer golden ids for the C++ parity harness.

Output format:
    utf8_hex<TAB>comma_separated_token_ids

Example:
    python tools/export_tokenizer_golden.py Qwen/Qwen3-Next-80B-A3B-Instruct \
        --corpus-hex-tsv tests/data/tokenizer_parity_prompts.tsv > tokenizer.tsv
    set DCA_TOKENIZER_GOLDEN=tokenizer.tsv
    set DCA_TEST_MODEL=E:\DCA\qwen3.5-2b-q4km\Qwen3.5-2B-Q4_K_M.gguf
    ctest --test-dir build_codex --output-on-failure
"""

from __future__ import annotations

import argparse
from pathlib import Path


DEFAULT_CORPUS = [
    "DCA: finite arithmetic",
    "cafe\u0301 and naive",
    "\u4e2d\u6587\u6d4b\u8bd5 123!",
    "\u65e5\u672c\u8a9e\u3068\ud55c\uad6d\uc5b4",
    "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645",
    "<|im_start|>user\nDCA?\n<|im_end|>\n<|im_start|>assistant\n",
    "<think>DCA</think><tool_call>{}</tool_call>",
    "spaces\tnewlines\n\npunctuation...",
]


def load_corpus(path: str | None) -> list[str]:
    if path is None:
        return DEFAULT_CORPUS
    return Path(path).read_text(encoding="utf-8").splitlines()


def load_hex_tsv_corpus(path: str) -> list[str]:
    prompts: list[str] = []
    for line_number, raw_line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) == 1:
            hex_text = parts[0]
        elif len(parts) >= 2:
            hex_text = parts[1]
        else:
            raise ValueError(f"invalid corpus line {line_number}: {raw_line!r}")
        try:
            prompts.append(bytes.fromhex(hex_text).decode("utf-8"))
        except ValueError as exc:
            raise ValueError(f"invalid UTF-8 hex on corpus line {line_number}") from exc
    if not prompts:
        raise ValueError(f"corpus file has no prompts: {path}")
    return prompts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="Hugging Face model id or tokenizer directory")
    parser.add_argument("--corpus", help="Optional UTF-8 file with one prompt per line")
    parser.add_argument(
        "--corpus-hex-tsv",
        help="Optional TSV corpus with id<TAB>utf8_hex or utf8_hex per line",
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()
    if args.corpus and args.corpus_hex_tsv:
        parser.error("--corpus and --corpus-hex-tsv are mutually exclusive")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=args.trust_remote_code,
    )

    prompts = (
        load_hex_tsv_corpus(args.corpus_hex_tsv)
        if args.corpus_hex_tsv
        else load_corpus(args.corpus)
    )
    for prompt in prompts:
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        print(f"{prompt.encode('utf-8').hex()}\t{','.join(str(i) for i in ids)}")


if __name__ == "__main__":
    main()
