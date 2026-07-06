# DCA Transformer Test Results

Date: 2026-07-06

This report records the current distributable test state. The checked tests do
not require the private local model file; optional target-model checks are
enabled by environment variables.

## Always-On Tests

Command:

```powershell
cmake -S . -B build_codex -G Ninja -DCMAKE_BUILD_TYPE=Release -DCA_BUILD_TESTS=ON
cmake --build build_codex --config Release
ctest --test-dir build_codex --output-on-failure
```

Result:

```text
100% tests passed, 0 tests failed out of 2
```

Covered by the always-on tests:

- DCA core integer matmul smoke coverage.
- K-quant synthetic Q4_K/Q5_K/Q6_K dot-product invariants.
- Q8.8 activation quantization and Q16 projection rescaling.
- Integer RMSNorm and DCA norm-projection chain invariants.
- Bounded integer sampler behavior for greedy and sampled paths.
- Runtime synthetic GGUF v3 fixture creation and parsing.
- GGUF tensor-data alignment and shape-derived byte-size checks.
- Synthetic tokenizer exact-id checks for byte vocabulary, BPE merges,
  special tokens, CJK UTF-8 bytes and combining marks.
- Streaming callback coverage at one callback per selected token piece.
- Reusable session coverage in the deterministic smoke path: second turn reuses
  prior prefix tokens and matches cold replay output.

Expected no-model e2e output:

```text
Synthetic GGUF fixture validated: parser, tokenizer, weights, streaming, session reuse
DCA_TEST_MODEL not set; skipping GGUF smoke test
DCA_TEST_MODEL not set; skipping model smoke test
```

## Optional Target-Model Checks

Set:

```powershell
$env:DCA_TEST_MODEL='E:\DCA\qwen3.5-2b-q4km\Qwen3.5-2B-Q4_K_M.gguf'
.\build_codex\dca_test_e2e.exe
```

The target-model path validates:

- Qwen3.5 metadata constants.
- All 320 target tensor names.
- Exact tensor shapes and accepted dtypes.
- Shape-derived tensor byte sizes.
- 32-byte tensor-data alignment.
- Selected real tensor load sizes.
- Qwen3.5 tokenizer special-token preservation and UTF-8 round trip.
- A real layered DCA decode smoke run.

Observed key output:

```text
Target GGUF tensor layout validated: 320 tensors
Target Qwen35 tokenizer validated: specials and regex path
DCA_TOKENIZER_GOLDEN not set; skipping external tokenizer parity
Smoke text: DCA：：
Smoke tokens: 2
```

## Optional Tokenizer Golden Parity

The fixed prompt corpus lives at:

```text
tests/data/tokenizer_parity_prompts.tsv
```

Generate reference ids from Hugging Face:

```powershell
python tools/export_tokenizer_golden.py <hf-model-or-tokenizer-dir> `
  --corpus-hex-tsv tests/data/tokenizer_parity_prompts.tsv `
  --trust-remote-code > tokenizer_golden.tsv
```

Then run:

```powershell
$env:DCA_TEST_MODEL='E:\DCA\qwen3.5-2b-q4km\Qwen3.5-2B-Q4_K_M.gguf'
$env:DCA_TOKENIZER_GOLDEN='.\tokenizer_golden.tsv'
ctest --test-dir build_codex --output-on-failure
```

`DCA_TOKENIZER_GOLDEN` is optional so public CI remains distributable without a
large model or external tokenizer dependency.

## Streaming Smoke

With the generated synthetic fixture:

```powershell
.\build_codex\dca_transformer.exe --model .\dca_synthetic_fixture.gguf `
  --prompt stream --max-tokens 3 --deterministic-smoke --stream
```

Expected behavior:

```text
Mode: deterministic smoke generator
=== Generation Result ===
,lw
--- Statistics ---
Tokens generated: 3
Perplexity: n/a
```

## Session Reuse Comparison

Synthetic fixture, deterministic smoke path:

```text
turn 1: reused prefix tokens 0, output match yes
turn 2: reused prefix tokens 29, new prompt tokens evaluated 21, output match yes
```

Local target model, layered DCA path, two scripted Chinese turns, one generated
token per turn:

```text
turn 1: reused prefix tokens 0,  new prompt tokens evaluated 12,
        reuse time 25.0864s, cold replay time 23.7718s, output match yes
turn 2: reused prefix tokens 16, new prompt tokens evaluated 10,
        reuse time 20.2476s, cold replay time 48.9397s, output match yes
```

## DCA Constraints Checked

- Inference arithmetic uses explicit integer or fixed-point representations.
- K-quant scales are converted to Q16 before arithmetic.
- Activations use Q8.8 or recorded int8 quantization shifts.
- Q16 nonlinearities use finite lookup tables and integer interpolation.
- Sampling uses Q16 controls, integer candidate arrays and explicit `uint64_t`
  RNG state.
- Chat state reuse keeps prior turns as explicit finite state and evaluates
  only the new prompt delta before generation.
- Unsupported tensor shapes or dtypes fail fast instead of silently falling
  back to an approximate path.
