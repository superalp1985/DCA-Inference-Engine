# Target GGUF Tensor Layout Validation

This note records the hard contract now checked by `src/test_e2e.cpp` when
`DCA_TEST_MODEL` points at:

```text
E:\DCA\qwen3.5-2b-q4km\Qwen3.5-2B-Q4_K_M.gguf
```

The intent is practical DCA engineering: before inference arithmetic starts,
the binary file must match the finite object that the kernels think they are
operating on. A model whose tensor role, shape, dtype or storage size changes
must fail loudly instead of silently entering a half-compatible path.

## Checked Model Constants

- Hidden size: `2048`
- Layers: `24`
- Attention heads: `8`
- KV heads: `2`
- Head dimension: `256`
- FFN intermediate size: `6144`
- Context length: `262144`
- Vocabulary size: `248320`
- Tensor count: `320`

## Layer Schedule

The test treats layers `3, 7, 11, 15, 19, 23` as full-attention layers and all
other layers as Qwen3-Next/Gated DeltaNet linear-attention layers:

```text
layer % 4 == 3  -> full attention
otherwise       -> linear attention / SSM
```

This matches the observed local GGUF and the Qwen3-Next implementation pattern
used by the current inference path.

## Common Per-Layer Tensors

Every layer must contain:

- `attn_norm.weight [2048] F32`
- `post_attention_norm.weight [2048] F32`
- `ffn_gate.weight [2048x6144] Q4_K`
- `ffn_up.weight [2048x6144] Q4_K`
- `ffn_down.weight [6144x2048] Q4_K or Q6_K`

## Linear-Attention Layers

Layers where `layer % 4 != 3` must contain:

- `attn_gate.weight [2048x2048] Q4_K`
- `attn_qkv.weight [2048x6144] Q5_K`
- `ssm_alpha.weight [2048x16] Q8_0`
- `ssm_beta.weight [2048x16] Q8_0`
- `ssm_conv1d.weight [4x6144] F32`
- `ssm_dt.bias [16] F32`
- `ssm_a [16] F32`
- `ssm_norm.weight [128] F32`
- `ssm_out.weight [2048x2048] Q5_K`

These tensors feed the integer Q8.8 convolution history and Q16 recurrent
state used by the layered DCA path.

## Full-Attention Layers

Layers where `layer % 4 == 3` must contain:

- `attn_q.weight [2048x4096] Q4_K`
- `attn_k.weight [2048x512] Q4_K`
- `attn_v.weight [2048x512] Q4_K or Q6_K`
- `attn_output.weight [2048x2048] Q4_K`
- `attn_q_norm.weight [256] F32`
- `attn_k_norm.weight [256] F32`

The doubled query projection stores query and gate channels. K/V dimensions
follow the two KV heads with 256 dimensions per head.

## Global Tensors

- `token_embd.weight [2048x248320] Q6_K`
- `output_norm.weight [2048] F32`

The output head is tied to `token_embd.weight`; there is no separate
`output.weight` tensor in this target file.

## Storage Checks

For every tensor, the test derives byte size from shape and dtype using the
GGUF block layout:

- `F32`: `1` value per `4` bytes
- `Q8_0`: `32` values per `34` bytes
- `Q4_K`: `256` values per `144` bytes
- `Q5_K`: `256` values per `176` bytes
- `Q6_K`: `256` values per `210` bytes

The derived size must match `WeightInfo::size`. Tensor-data offsets must be
32-byte aligned. The test also reads selected tensors and checks that the
loaded byte count equals the metadata byte count.

## Verification Command

```powershell
cd E:\DCA\dca_transformer
$env:DCA_TEST_MODEL='E:\DCA\qwen3.5-2b-q4km\Qwen3.5-2B-Q4_K_M.gguf'
.\build_codex\dca_test_e2e.exe
```

Expected marker:

```text
Target GGUF tensor layout validated: 320 tensors
```

## References

- GGUF tensor metadata and aligned tensor-data offsets:
  https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
- Qwen3-Next architecture reference:
  https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_next/modular_qwen3_next.py
- ggml/llama.cpp GGUF and K-quant implementation practice:
  https://github.com/ggml-org/llama.cpp
