# Relationship To DCA

This repository is not the main DCA theory repository. It is the inference
engine companion to:

https://github.com/superalp1985/DCA-Discrete-Computer-Arithmetic

## Division Of Work

`DCA-Discrete-Computer-Arithmetic`:

- records the broader Discrete Computer Arithmetic idea,
- defines the finite-computation vocabulary,
- collects the mathematical background,
- explains why machine computation should be treated as finite objects,
- connects arithmetic, algebra, verification, discrete analysis and AI
  computation.

`DCA-Inference-Engine`:

- implements a concrete transformer inference experiment,
- keeps model data in explicit integer or fixed-point representations,
- validates GGUF tensor layout and tokenizer behavior,
- tests streaming and reusable chat state,
- provides CPU reference kernels that can later be used to check accelerator
  ports.

## Practical Interpretation

The DCA repository says what the contract should mean. This repository asks
what happens when that contract is applied to LLM inference.

That means this engine should stay modest and testable. It should not describe
itself as a complete mathematical system or as an optimized runtime. It is a
finite-arithmetic inference prototype: useful first because its arithmetic
surfaces are explicit and reproducible. Hardware comparison comes after the CPU
reference path is better tested.
