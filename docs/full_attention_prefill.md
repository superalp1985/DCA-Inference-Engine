# Full-Attention Prefill

The full-attention layers now use a finite prompt-history path instead of the
earlier one-token reduction.

## Implemented Path

For each full-attention layer and each prompt token:

```text
normed = RMSNorm(x)
q, gate = attn_q(normed)
k       = attn_k(normed)
v       = attn_v(normed)
q       = RoPE(RMSNorm(q))
k       = RoPE(RMSNorm(k))
cache.append(k, v)
score   = dot(q, cache.k) / sqrt(256)
prob    = finite_softmax(score)
mixed   = sum(prob * cache.v)
out     = attn_output(mixed * sigmoid(gate))
x       = x + out
```

## DCA Contract

- Q/K/V projections return Q16 values.
- Q and K RMSNorm use Q16 values and Q16 learned weights.
- RoPE uses a finite Q30 inverse-frequency table for Qwen's `rope_theta`.
- Angle reduction is integer modulo `2*pi`.
- Sin/cos are computed with CORDIC and a finite arctangent table.
- Attention scores are Q16 dot products converted to Q8.8 logits.
- Softmax uses the project's finite Q16 exponential table.
- Attention probabilities are Q0.16 integers.
- K/V cache values are stored as finite Q16 vectors.

## Remaining Limit

The same K/V state is now reused across generated decode steps. The remaining
work is to harden the implementation with exact target-model shape tests and
broader prompt cases.
