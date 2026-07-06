# DCA Arithmetic Contract

This document records the arithmetic contract used by the current inference
prototype. It is intentionally narrow: the goal is to keep every implemented
operation inspectable as finite computer arithmetic, not to claim a complete
mathematical model of transformer inference.

## Representation Rules

- Weight bytes are read from GGUF without changing their finite representation.
- GGUF K-quant scales stored as binary16 are converted once into signed Q16
  integers by `HalfToQ16`.
- GGUF dense F32/F16 scalar weights are converted at the model-loading boundary
  into Q16 integers by bit-level IEEE-754 conversion. Inference-side code does
  not consume `float`.
- Q8.8 activations are quantized to int8 by an explicit signed right shift.
  The right shift is recorded in `QuantizedActivation::right_shift`.
- `ProjectKQuantQ8_8ToQ16` rescales direct dot products by the recorded
  activation shift and the 8 Q8.8 fractional bits, returning Q16 results.
- RMSNorm consumes Q8.8 activations and Q16 weights, uses `int64` square sums,
  integer division by vector length, integer square root, and returns Q16
  results.
- Intermediate products in the current scalar kernels are accumulated as
  `int64`. Q16 multiply-shift operations in the layered path use a saturating
  unsigned 64x64 -> 128 helper before converting back to signed `int64`.
- Inspection dequantization may clamp to `int8`, but that path is for tests and
  diagnostics. It is not the preferred inference path.

## Implemented Direct Kernels

K-quant kernels live in:

`src/gguf_reader/k_quant.hpp`

`src/gguf_reader/k_quant.cpp`

Implemented functions:

- `DotQ4KInt8Q16`
- `DotQ5KInt8Q16`
- `DotQ6KInt8Q16`
- `DecodeQ4KBlockQ16`
- `DecodeQ5KBlockQ16`
- `DecodeQ6KBlockQ16`

Projection and dense conversion helpers live in:

`src/gguf_reader/weight_loader.hpp`

`src/gguf_reader/weight_loader.cpp`

Implemented functions:

- `MatVecKQuantInt8Q16`
- `QuantizeQ8_8ToInt8`
- `ProjectKQuantQ8_8ToQ16`
- `WeightToQ16`
- `DecodeKQuantRowQ16`

Integer RMSNorm lives in:

`src/transformer/dca_norm.hpp`

`src/transformer/dca_norm.cpp`

Implemented functions:

- `RMSNormQ8_8ToQ16`
- `SaturateQ16ToQ8_8`

The complete norm-projection sub-chain lives in:

`src/transformer/dca_layer.hpp`

`src/transformer/dca_layer.cpp`

Implemented function:

- `RunDcaNormProjection`

## Layered Single-Token Path

The default CLI path is now:

```text
token embedding row
-> 24 decoder layers
-> output RMSNorm
-> tied embedding head
-> full-vocabulary Q16 argmax or bounded integer sampler
-> generated-token decode with reused state
```

The path is selected by `GenerationConfig::dca_layered_single_token` and by the
CLI default mode `DCA layered argmax decode`. Setting `temperature_q16 > 0`
selects `DCA layered integer sampled decode`.

Finite representations used in this path:

- Embedding row: decoded from Q6_K into Q16, then saturated to Q8.8.
- Layer norms: Q8.8 input, Q16 weights, integer square root, Q16 output.
- Projections: Q8.8 activations -> int8 with recorded right shift -> direct
  K-quant or Q8_0/dense Q16 projection -> Q16 output.
- FFN gate: Q16 SiLU using a finite sigmoid lookup table on `[-8, 8]` with
  Q16 interpolation, followed by saturating Q16 multiply.
- Linear attention: each linear layer carries a finite 3-token Q8.8 convolution
  history and a Q16 recurrent state of shape `16 x 128 x 128`. The recurrent
  update uses Q16 sigmoid, exp and softplus lookup tables with integer
  interpolation.
- Residual addition: projection output is rounded from Q16 to Q8.8, added to
  the Q8.8 residual, and saturated to `int16`.
- Final logits: tied `token_embd.weight` projection over the full vocabulary,
  followed by deterministic integer argmax or the bounded integer sampler.
- Tokenization: GGUF vocabulary strings, token types and
  `tokenizer.ggml.merges` are loaded as finite tables. Special tokens are
  matched greedily before ordinary text. Ordinary text is split by the
  Qwen3.5 regex scanner, mapped through the GPT-style byte-unicode
  permutation, then ranked BPE merges are applied by integer merge rank.
- Full attention: each full-attention layer carries K/V history across prompt
  tokens. Q and K are RMS-normalized per head in Q16, rotated by integer RoPE
  using a finite inverse-frequency table plus CORDIC sin/cos, scored with Q16
  dot products, normalized by finite-table softmax, then projected through
  `attn_output.weight`.

For linear-attention layers, the current implementation uses token-by-token
prefill with finite convolution and recurrent state:

```text
qkv = causal_conv1d(attn_qkv(norm(x)), conv_history)
z   = attn_gate(norm(x))
b   = ssm_beta(norm(x))
beta = sigmoid(b)
state_t = state_{t-1} * exp(g_t)
kv_mem = state_t * k
delta = (v - kv_mem) * beta
state_t = state_t + k outer delta
core = state_t * q
out = ssm_out(RMSNorm(core) * SiLU(z))
```

The decay term is computed from `ssm_alpha`, `ssm_dt.bias` and `ssm_a` through
finite Q16 lookup tables. This is still a bounded scalar implementation, not a
fast chunked kernel.

For full-attention layers, the current implementation uses token-by-token
prompt prefill:

```text
q, gate = attn_q(norm(x))
k       = attn_k(norm(x))
v       = attn_v(norm(x))
q       = RoPE(RMSNorm(q))
k       = RoPE(RMSNorm(k))
cache_kv.append(k, v)
score_t = dot(q, cache_k_t) / sqrt(head_dim)
prob    = finite_softmax(score)
out     = sum_t prob_t * cache_v_t
out     = attn_output(out * sigmoid(gate))
```

The RoPE path is finite: the inverse frequencies for Qwen's `rope_theta` are
compiled as Q30 constants, angle reduction is integer modulo `2*pi`, and
sin/cos are computed by CORDIC with a finite arctangent table.

## Integer Sampling Contract

Sampling lives in:

`src/sampling/dca_sampler.hpp`

`src/sampling/dca_sampler.cpp`

Implemented function:

- `SampleLogitsQ16`

The sampler receives full-vocabulary Q16 logits and applies:

```text
Q16 logits -> Top-K -> Q16 temperature -> finite exp table -> Top-P -> uint64 draw
```

Finite representations used here:

- `temperature_q16` and `top_p_q16` are parsed from CLI decimals into signed
  Q16 integers. No floating-point parser is used for these controls.
- `top_k` is an integer candidate count. `1` is greedy argmax; `<= 0` means no
  K limit.
- Exponentiation is a fixed Q16 table on `[-16, 0]` after subtracting the
  maximum retained logit and applying Q16 temperature division.
- Probability masses are integer weights over the retained candidate array.
- Randomness is a deterministic `uint64_t` xorshift state. With `seed = -1`,
  the state is derived from prompt history and decode step; with a fixed seed,
  the same prompt and step reproduce the same draw.
- Underflow or disabled sampling falls back to deterministic argmax.

## Boundary Conditions

- Each K-quant block represents at most 256 weights.
- A row is interpreted as consecutive K-quant blocks along the input dimension.
- Partial tail blocks are accepted through the explicit `count` argument.
- Unsupported tensor types fail fast instead of silently falling back.
- If tensor data is shorter than the shape-derived byte size, the operation
  throws.
- Head-only generation is capped to one token. Layered DCA decode honors
  `max_tokens` and reuses prompt/decode state between generated tokens.
- Model-token output is decoded through the loaded GGUF tokenizer. The old
  ASCII fallback is kept only for the explicit deterministic smoke generator.
- `--prompt-file` and `--stdin` are mutually exclusive and fail fast if both
  are supplied.
- `stream_callback` is invoked once per selected token piece. In the layered
  path the callback fires inside the decode loop, before the next token is run
  through the model state.
- Reusable chat sessions keep a finite prefix state instead of replaying all
  prior turns: integer token ids, Q8.8 hidden state, Q16 linear recurrent
  state, Q16 full-attention K/V state and an explicit next-position counter.
  `GenerateWithSession` evaluates only the new `prompt_delta`, then evaluates
  each generated token into the same finite state before the next turn.

## Current Tests

`src/test_components.cpp` builds synthetic Q4_K/Q5_K/Q6_K blocks where every
decoded weight is exactly `1.0` in Q16 form. Dotting those blocks with a
256-element vector of ones must produce:

```text
256 << 16 = 16777216
```

The same invariant is checked through `MatVecKQuantInt8Q16`.

The same synthetic blocks are also projected from a Q8.8 activation vector of
all `1.0` values. The result must again be `256 << 16`, which checks the
activation quantization and rescaling contract.

RMSNorm is checked with a Q8.8 vector of all `1.0` values and Q16 weights of
all `1.0` values. With `eps_q16 = 0`, every output must be `65536`, i.e. Q16
`1.0`.

The synthetic norm+projection chain combines both checks. With all-one Q8.8
input, all-one Q16 RMSNorm weights, and all-one Q4_K weights, the projection
must again be `256 << 16` and must not mark normalization saturation.

`src/test_e2e.cpp` also runs a small direct matvec against the real local GGUF
tensor:

```text
blk.0.attn_gate.weight [2048x2048] Q4_K
```

Before that smoke path, the test validates the target GGUF contract exactly:
metadata constants, all 320 expected tensor names, tensor shapes, accepted
dtypes, independently derived storage byte sizes, 32-byte tensor-data
alignment, and selected loaded byte counts. It then runs
`blk.0.attn_norm.weight` through `WeightToQ16` and executes
`RunDcaNormProjection` against `blk.0.attn_gate.weight`. Finally, when
`DCA_TEST_MODEL` is set, it also validates the target `qwen35` tokenizer path:
chat/tool/reasoning special tokens remain single tokens, and mixed ASCII,
combining-mark UTF-8, CJK, numbers and punctuation round-trip through
encode/decode. Finally, it runs the default layered decode path and checks that
at least one token and no more than the requested token count are produced.

`src/test_components.cpp` also checks the integer sampler:

- greedy mode returns the maximum Q16 logit,
- Top-K restricts candidates to the requested finite set,
- Top-P keeps at least the best candidate under tiny thresholds,
- emitted probabilities are Q16 integers.

`src/test_e2e.cpp` creates a synthetic GGUF fixture for CI. That fixture checks
GGUF parsing, tensor-data alignment, Qwen metadata, byte-level BPE merges,
special-token handling, F32-to-Q16 conversion, Q4_K projection and token-level
stream callback behavior without requiring a local model file. It also checks
that reusable session output matches cold replay in the deterministic smoke
path while reporting reused prefix tokens.

When `DCA_TOKENIZER_GOLDEN` is set, `src/test_e2e.cpp` also compares target
tokenizer ids against an external golden TSV generated from a reference
tokenizer such as Hugging Face. The checked-in prompt corpus for that release
check is `tests/data/tokenizer_parity_prompts.tsv`; the generated token-id TSV
stays external because it is tied to a specific tokenizer revision.

## Not Yet DCA-Complete

The following pieces are still outside the current contract:

- Checked-in target-model token-id goldens; release checks currently generate
  the TSV externally from the fixed prompt corpus.
- A compact synthetic layered-model fixture for more decode-path CI coverage.
- Faster kernels for long reusable chat sessions.

## Next Step

The next milestone is not another smoke path. It should tighten the remaining
front-end and verification gaps:

1. regenerate tokenizer golden TSVs for target tokenizer revisions,
2. add a compact synthetic layered-model fixture for deeper decode-path CI,
3. optimize the scalar kernels used by reusable chat sessions.
