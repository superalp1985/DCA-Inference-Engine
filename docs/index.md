# Documentation Index

This directory records the current DCA Inference Engine design, implementation
notes, research notes and verification reports.

## Core Status

- [Arithmetic contract](dca_arithmetic_contract.md)
- [Relationship to DCA](dca_relationship.md)
- [Layered DCA decode path](layered_single_token.md)
- [Full-attention prefill](full_attention_prefill.md)
- [Tokenizer BPE path](tokenizer_bpe.md)
- [Tokenizer parity harness](tokenizer_parity.md)
- [Session reuse chat](session_reuse_chat.md)
- [DCA integer sampling](dca_sampling.md)
- [CI synthetic GGUF fixture](ci_synthetic_fixture.md)
- [Target tensor layout validation](tensor_layout_validation.md)
- [Accelerator roadmap](accelerator_roadmap.md)
- [GitHub open source checklist](github_open_source_checklist.md)
- [Status report - 2026-07-06](status_2026-07-06.md)

## Design

- [Architecture](design/architecture.md)
- [Parallelization](design/parallelization.md)
- [Compiler optimization](design/compiler_optimization.md)

## Research

- [Research summary](research/research_summary.md)
- [Technical survey](research/tech_survey_report.md)
- [Discrete softmax](research/discrete_softmax.md)
- [KV-cache quantization](research/kv_cache_quantization.md)

## Testing And Verification

- [Test plan](testing/test_plan.md)
- [Test results](testing/test_results.md)
- [DCA core test results](verification/dca_core_test_results.md)
- [Error analysis](verification/error_analysis.md)

## DCA Notation Used Here

- `Word[w]`: finite machine word, normally modulo `2^w` unless documented
  otherwise.
- `Qm.n`: fixed-point integer with `n` fractional bits.
- `Q8.8`: signed `int16` activation representation used between current
  transformer sublayers.
- `Q16`: signed integer fixed-point scale where `65536` represents `1.0`.
