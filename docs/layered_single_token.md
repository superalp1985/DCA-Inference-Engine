# Layered DCA Decode Path

This note describes the current real-token inference path. The project now
executes all 24 layers, builds prompt state once, and reuses that state across
generated tokens.

## Command

```powershell
cd E:\DCA\dca_transformer
.\build_codex\dca_transformer.exe `
  --model 'E:\DCA\qwen3.5-2b-q4km\Qwen3.5-2B-Q4_K_M.gguf' `
  --prompt 'DCA' `
  --max-tokens 2 `
  --echo `
  --verbose
```

Observed local result on 2026-07-06:

```text
Prompt: DCA
Mode: DCA layered argmax decode
Generation Result:
DCA：：
Tokens generated: 2
Time: about 9s
```

## Implemented Computation

For each prompt/decode token, the implementation runs:

1. `token_embd.weight` row decode from Q6_K into Q16.
2. Saturation to Q8.8 hidden state.
3. Layers `0..23`.
4. `output_norm.weight` RMSNorm.
5. Tied embedding projection over all `248320` vocabulary rows.
6. Integer argmax, or bounded integer sampling when `temperature_q16 > 0`.

Each layer applies attention/SSM first, then FFN:

```text
x = x + attention_or_ssm(RMSNorm(x))
x = x + ffn(RMSNorm(x))
```

The layer schedule follows the observed Qwen3.5/Qwen3-Next pattern:

```text
layer % 4 == 3  -> full attention
otherwise       -> Gated DeltaNet / linear attention
```

## DCA Arithmetic Choices

- Activations are Q8.8 between sublayers.
- Dense F32/F16 metadata weights are converted to Q16 before inference math.
- K-quant projections consume int8 activations and packed GGUF bytes directly.
- Sigmoid is a fixed Q16 table over `[-8, 8]` with integer interpolation.
- SiLU is computed as `x * sigmoid(x)` with saturating Q16 multiply.
- Residual outputs round Q16 back to Q8.8 and saturate to `int16`.
- The output head never samples from floats; it scans integer Q16 logits and,
  when sampling is enabled, applies Top-K/Top-P/temperature as integer
  transforms.
- `stream_callback` receives each decoded token piece inside the decode loop,
  before the next token updates recurrent or KV state.
- `GenerateWithSession` keeps the recurrent and K/V state across chat turns and
  evaluates only the newly appended chat-template delta before generation.

## Deliberate Limits

Remaining limits:

- Prompt tokens are prefed through the 24-layer path, and linear-attention
  layers carry finite convolution/recurrent state across those prompt tokens.
- Full-attention layers carry K/V history across prompt tokens, apply integer
  RoPE, and use finite softmax over previous prompt tokens.
- The tokenizer preserves loaded chat/tool special tokens and uses the Qwen3.5
  regex scanner before byte-level ranked BPE.
- The reusable chat path is correctness-first scalar code; it is now stateful,
  but still needs optimized kernels for practical long-session latency.
- Sampling is available through the DCA integer sampler. It is still a small
  scalar implementation, intended for correctness and auditability before
  speed.
- CLI `--stream` exposes token-level output for interactive use.

The target-GGUF shape and tokenizer-special tests are now in `src/test_e2e.cpp`.
The next step is to add a small synthetic GGUF fixture and a tokenizer parity
harness while preserving the same DCA rules.
