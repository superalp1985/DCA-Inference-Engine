# Changelog

All notable changes to DCA Inference Engine are documented here.

## [Unreleased]

### Added

- C++17 DCA inference path for a Qwen3.5/Qwen3-Next style GGUF target.
- GGUF v3 reader covering metadata, tensor infos, aligned tensor data and
  shape-derived tensor byte sizes.
- Weight loading and direct integer/fixed-point projection support for F32,
  F16, I8, Q4_K, Q5_K, Q6_K and Q8_0 inspection/inference paths.
- Qwen3.5 tokenizer path with GGUF vocabulary loading, token types, ranked
  byte-level BPE merges, greedy special-token handling and Qwen3.5 regex
  pre-tokenization.
- Default 24-layer DCA decode path with integer/fixed-point RMSNorm,
  projections, FFN, linear attention state, full-attention K/V state, integer
  RoPE, finite softmax and tied embedding-head logits.
- Bounded DCA sampler using Q16 temperature/top-p, integer top-k/top-p,
  finite exp table and explicit `uint64_t` xorshift RNG state.
- CLI support for `--prompt`, `--prompt-file`, `--stdin`, `--temperature`,
  `--top-k`, `--top-p`, `--seed`, `--echo`, `--head-only`,
  `--deterministic-smoke` and token-level `--stream`.
- Reusable multi-turn session state with `Qwen3_5::Session`,
  `GenerateWithSession`, `GetSessionStats`, CLI `--chat`, `--chat-script`,
  and `--compare-session`.
- Always-on synthetic GGUF fixture generated during `ctest`, so public tests
  run without a private model file.
- Fixed multilingual tokenizer parity corpus at
  `tests/data/tokenizer_parity_prompts.tsv` plus
  `tools/export_tokenizer_golden.py` for Hugging Face golden-id export.
- Optional `DCA_TEST_MODEL` target-layout smoke tests and optional
  `DCA_TOKENIZER_GOLDEN` exact tokenizer-id parity checks.
- Windows GitHub Actions workflow for configure, build and `ctest`.
- Public GitHub project materials: beginner-friendly README, NOTICE,
  CONTRIBUTING, SECURITY, CODE_OF_CONDUCT, issue templates, pull request
  template and accelerator roadmap.

### Changed

- Active CMake target now excludes the earlier exploratory float-based
  transformer prototypes.
- Runtime output no longer reports placeholder perplexity or parameter counts
  as measured values.
- `.gitignore` keeps build artifacts and model files out of source control
  while allowing source headers, CMake files and test data to be added.

### Known Limitations

- The engine is still a scalar correctness-first prototype, not a performance
  peer of llama.cpp.
- Code optimization and hardware optimization are not implemented yet. The
  current milestone is validating that the DCA inference path can run through
  and be tested reproducibly.
- The default path emits real tokens, but output quality remains experimental
  until tokenizer and layer math are compared more broadly against external
  references.
- Public CI uses a compact synthetic fixture. Full target-model checks require
  setting `DCA_TEST_MODEL` locally.
