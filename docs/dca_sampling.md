# DCA Integer Sampling

The default inference path remains deterministic argmax. When
`--temperature` is greater than `0`, the engine now uses a bounded integer
sampler over Q16 logits:

```text
Q16 logits -> Top-K -> Q16 temperature -> finite exp table -> Top-P -> xorshift draw
```

## CLI Controls

- `--temperature F`: parsed as a Q16 decimal. `0` means greedy argmax.
- `--top-k N`: keeps the highest `N` logits. `1` means greedy argmax.
- `--top-p F`: parsed as a Q16 nucleus threshold. `1.0` disables Top-P.
- `--seed N`: integer seed. `-1` derives a deterministic seed from token
  history and decode step.

Examples:

```powershell
.\build_codex\dca_transformer.exe `
  --model 'E:\DCA\qwen3.5-2b-q4km\Qwen3.5-2B-Q4_K_M.gguf' `
  --prompt 'DCA' `
  --max-tokens 1 `
  --temperature 0.7 `
  --top-k 8 `
  --top-p 0.9 `
  --seed 42 `
  --echo `
  --verbose
```

## Arithmetic Contract

- Temperature and Top-P are parsed directly into signed Q16 integers. The CLI
  does not use floating-point parsing for these controls.
- Probabilities are computed only over the retained finite candidate set.
- The softmax exponent uses the same finite Q16 `exp(x)` lookup idea as the
  transformer path, clamped to `[-16, 0]` after subtracting the maximum logit.
- Randomness is a finite `uint64_t` xorshift state. With a fixed seed and
  prompt, sampling is reproducible.
- If temperature is `0`, Top-K is `1`, or probability weights underflow to
  zero, the sampler returns deterministic argmax.

This is intentionally small. It follows the common inference-engine sampler
shape used by llama.cpp and Hugging Face generation APIs, but keeps the actual
implemented arithmetic finite and inspectable.

## Validation

`src/test_components.cpp` checks:

- greedy mode returns the maximum Q16 logit,
- Top-K keeps only the requested candidate count,
- a very small Top-P threshold keeps at least the best token,
- sampled probabilities are Q16 integers.

The real GGUF smoke test still runs with greedy defaults so the stable marker
remains:

```text
Smoke text: DCA：：
Smoke tokens: 2
```

## References

- llama.cpp sampler pipeline:
  https://github.com/ggml-org/llama.cpp
- Hugging Face generation strategies:
  https://huggingface.co/docs/transformers/main/en/generation_strategies
