# Contributing to DCA Inference Engine

Thank you for helping with DCA Inference Engine. This project is small, researchy
and intentionally explicit. Contributions are welcome if they keep the finite
arithmetic contract visible.

## Good First Contributions

- Improve documentation and examples.
- Add tokenizer parity cases.
- Add GGUF metadata or tensor-layout checks for more models.
- Add small synthetic fixtures that run in CI.
- Improve integer kernel tests.
- Prototype backend kernels, especially Ascend/CANN experiments.

## Development Setup

```powershell
git clone <repo-url>
cd dca_transformer
cmake -S . -B build_codex -G Ninja -DCMAKE_BUILD_TYPE=Release -DCA_BUILD_TESTS=ON
cmake --build build_codex --config Release
ctest --test-dir build_codex --output-on-failure
```

The public tests do not require a real model file. Optional target-model tests
use:

```powershell
$env:DCA_TEST_MODEL = '<path-to-model.gguf>'
ctest --test-dir build_codex --output-on-failure
```

## DCA Contribution Rule

Inference code should state:

- integer width,
- fixed-point scale,
- rounding behavior,
- saturation or wrap behavior,
- tensor layout,
- failure behavior for unsupported dtypes or shapes.

Avoid silently falling back to floating-point inference code. Inspection and
test helpers may decode data for validation, but the active inference path
should remain explicit finite arithmetic.

## Pull Request Checklist

- Build succeeds.
- `ctest` passes without a private model.
- New behavior is documented.
- New arithmetic surfaces name their finite representation.
- Public tests do not require large model files.
- Generated build artifacts and model files are not committed.

## Style

- Use C++17.
- Prefer simple, inspectable code over clever abstractions.
- Keep comments short and useful.
- Keep docs beginner-friendly.

## License

By contributing, you agree that your contributions are licensed under the
Apache License 2.0.
