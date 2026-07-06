# Tokenizer Parity Harness

The tokenizer tests now have two layers.

## Always-On Fixture Parity

The synthetic GGUF fixture includes a fixed byte-level vocabulary, ranked BPE
merges and special tokens. `src/test_e2e.cpp` checks a small multilingual
corpus against exact token ids:

- `DCA` merges to one token.
- `hello` follows a multi-step ranked BPE merge chain.
- `<think>DCA</think>` preserves special tokens.
- CJK UTF-8 bytes and combining marks round-trip through byte-level encoding.

This catches regressions in special-token matching, Qwen3.5 regex scanning,
byte-unicode mapping, merge ranking and decode inversion without requiring an
external model.

## External Reference Parity

For target-model parity against Hugging Face or another reference tokenizer,
the repository provides a fixed multilingual corpus at:

`tests/data/tokenizer_parity_prompts.tsv`

The corpus stores each prompt as UTF-8 hex, so cases with newlines, combining
marks, CJK, Arabic, emoji and chat special-token text are stable across shells
and editors.

Generate a TSV golden file from a Hugging Face tokenizer:

```powershell
python tools/export_tokenizer_golden.py <hf-model-or-tokenizer-dir> `
  --corpus-hex-tsv tests/data/tokenizer_parity_prompts.tsv `
  --trust-remote-code > tokenizer_golden.tsv
```

Then run:

```powershell
$env:DCA_TEST_MODEL = 'E:\DCA\qwen3.5-2b-q4km\Qwen3.5-2B-Q4_K_M.gguf'
$env:DCA_TOKENIZER_GOLDEN = '.\tokenizer_golden.tsv'
ctest --test-dir build_codex --output-on-failure
```

The TSV format is:

```text
utf8_prompt_hex<TAB>comma_separated_token_ids
```

Keeping the golden data outside the repository avoids adding a large model
dependency to CI while still giving a reproducible comparison path for release
checks. The checked-in corpus fixes the prompts; the generated TSV fixes the
reference token ids for the exact tokenizer revision being released.
