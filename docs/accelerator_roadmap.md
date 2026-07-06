# Accelerator Roadmap

This project is CPU-first today. There is no Ascend/CANN, GPU or other NPU
backend in the current codebase. The DCA arithmetic contract is intentionally
written so that accelerator backends can be added later without changing the
meaning of the computation.

The present milestone is simpler: prove that the DCA inference path can run
end to end, can be tested in public CI, and can produce comparison fixtures.
Code optimization and hardware optimization are the next stage.

## Why DCA Is Hardware Friendly

DCA kernels are finite and explicit:

- weights are packed bytes or fixed-point integers,
- activations are Q8.8 or int8 with recorded shifts,
- nonlinearities are lookup tables plus integer interpolation,
- softmax is finite-table normalization,
- sampling uses integer candidate arrays and integer RNG state,
- chat state is explicit token ids plus Q16 recurrent/KV arrays.

That makes the scalar C++ path useful as a reference for future backend
kernels. A backend should optimize the operator only after the CPU reference
behavior is pinned down by tests.

## Ascend / CANN Direction

Huawei Ascend is the most interesting domestic accelerator target for a later
stage.
The CANN stack and Ascend C operator model are built around explicit operator
development for AI Core execution. That maps well to the current DCA operator
boundaries:

- packed K-quant matvec,
- Q8.8 activation packing,
- integer RMSNorm,
- fixed-point lookup-table nonlinearities,
- finite softmax,
- KV/recurrent state update,
- session-reuse decode loop.

The important porting rule is simple: the accelerator kernel must match the
CPU reference integer outputs, not merely approximate a floating-point model.

## First Kernels To Port Later

1. `ProjectKQuantQ8_8ToQ16`

   This is the highest-impact kernel. It consumes packed GGUF K-quant weights
   and Q8.8 activations, then returns Q16 projection outputs.

2. `RMSNormQ8_8ToQ16`

   RMSNorm is called repeatedly and has a compact integer contract: square
   sum, integer mean, integer square root, Q16 multiply.

3. Lookup-table nonlinearities

   Sigmoid, exp and softplus are table-driven. They are good candidates for
   vector kernels because no transcendental floating-point function is needed.

4. Full-attention state update

   The K/V cache is Q16 and finite. The current implementation is scalar and
   intentionally easy to compare.

5. Session decode loop

   Reusable chat state reduces replay work. Once the inner kernels are
   accelerated, this is the path that matters for interactive latency.

## Backend Contract

Every backend implementation should document:

- input and output integer widths,
- fixed-point scale,
- rounding rule,
- saturation or wrap behavior,
- memory layout,
- maximum supported tensor dimensions,
- comparison tolerance against the CPU reference.

For DCA, exact equality is preferred. If a backend must diverge because of a
hardware primitive, the difference should be measured and named.

## Practical Milestones

Current milestone:

- Keep the CPU reference path working.
- Add more synthetic fixtures and target-model comparison tests.
- Record exact integer outputs for small operators.

Later milestones:

- Add backend-neutral operator tests that dump small input/output fixtures.
- Implement Ascend C prototypes for Q8.8 packing and Q16 matvec.
- Compare CPU and Ascend outputs on synthetic K-quant blocks.
- Run target-model single-layer projection checks.
- Move the session decode loop to backend-dispatched kernels.

## References

- Ascend C custom operator tutorial:
  https://www.mindspore.cn/tutorials/experts/en/r2.3.1/operation/op_custom_ascendc.html
- Huawei Ascend / CANN documentation portal:
  https://www.hiascend.com/document
- ONNX Runtime CANN Execution Provider:
  https://onnxruntime.ai/docs/execution-providers/CANN-ExecutionProvider.html
- GGUF format:
  https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
