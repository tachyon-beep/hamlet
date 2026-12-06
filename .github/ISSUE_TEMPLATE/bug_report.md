---
name: Bug report
about: Something does not compile, run or behave as documented
title: ''
labels: bug
assignees: ''
---

## What happened

A short description, and what you expected instead.

## How to reproduce

- Config pack directory (for example `configs/default_curriculum`):
- Level (for example `L1_full_observability`):
- Exact command:

```bash
uv run python -m townlet.universe validate configs/<pack> --primary-level <level>
```

If the pack is not one of the shipped ones, attach it or paste the smallest version that still
shows the problem.

## Output

The full output, including the complete traceback.

```text
```

## Environment

- Commit (`git rev-parse --short HEAD`):
- OS:
- Python version:
- GPU or CPU (GPU model and CUDA version, or "CPU only"):
- PyTorch version:
