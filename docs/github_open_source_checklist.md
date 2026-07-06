# GitHub Open Source Checklist

Use this before the first public push.

## Required

- [x] `README.md` explains what the project is, how to build it and how to run
  tests.
- [x] `LICENSE` is Apache License 2.0.
- [x] `NOTICE` names the project and copyright holder.
- [x] `CONTRIBUTING.md` explains build, test and DCA contribution rules.
- [x] `SECURITY.md` explains vulnerability reporting and security limits.
- [x] `CODE_OF_CONDUCT.md` sets basic collaboration expectations.
- [x] `.gitignore` excludes builds, models and generated binaries.
- [x] GitHub Actions CI builds and runs public tests.
- [x] Issue and pull request templates are present.

## Before Publishing

- [ ] Confirm no private model files are inside the repository.
- [ ] Confirm no build directories are staged.
- [ ] Run `ctest --test-dir build_codex --output-on-failure`.
- [ ] Decide the public repository name and description.
- [ ] Push to GitHub.

## Suggested Repository

Name:

```text
DCA-Inference-Engine
```

Description:

```text
Inference engine companion to Discrete Computer Arithmetic (DCA): integer/fixed-point GGUF loading, Qwen-style tokenization, streaming, reusable chat state, and reproducible DCA tests.
```
