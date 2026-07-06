# CI Synthetic GGUF Fixture

`src/test_e2e.cpp` now creates a small GGUF v3 file at test runtime. This lets
fresh clones run `ctest` without the local Qwen model file.

The fixture covers:

- GGUF header, metadata, tensor-info parsing and 32-byte tensor-data alignment.
- Qwen-style metadata keys under the `qwen35` architecture prefix.
- A full 256-entry byte vocabulary, ranked BPE merges, Qwen3.5 pre-tokenizer
  metadata and special token metadata.
- Three tensors: `token_embd.weight` as I8, `output_norm.weight` as F32, and
  `blk.0.attn_gate.weight` as one Q4_K block.
- Weight loading, shape-derived byte sizes, F32-to-Q16 conversion, direct
  Q4_K matvec, and deterministic stream callback behavior.
- Reusable session behavior in the deterministic smoke path, including prefix
  reuse counters and cold-replay output equality.

The fixture is not a model-quality test. It is a distribution test: parser,
tokenizer, tensor layout and DCA arithmetic invariants must remain executable
on CI with no private assets.

## Commands

```powershell
cmake -S . -B build_codex -G Ninja -DCMAKE_BUILD_TYPE=Release -DCA_BUILD_TESTS=ON
cmake --build build_codex --config Release
ctest --test-dir build_codex --output-on-failure
```

Without `DCA_TEST_MODEL`, the expected e2e output includes:

```text
Synthetic GGUF fixture validated: parser, tokenizer, weights, streaming, session reuse
DCA_TEST_MODEL not set; skipping GGUF smoke test
DCA_TEST_MODEL not set; skipping model smoke test
```

With `DCA_TEST_MODEL`, the same test also runs the target tensor-layout,
tokenizer and real layered smoke checks.
