# Design

## Context

The [transfer decoder](../../../src/townlet/training/transfer.py) reads a whole save with `weights_only=True`, an allowlist and a separate process, then proves that it holds only plain values, tensors and `uint32` arrays. Uniform and both sequential replay types pass it today. [Flat prioritised replay](../../../src/townlet/training/prioritized_replay_buffer.py) does not, because it saves `float32` and `int64` NumPy arrays. [SECURITY.md](../../../SECURITY.md) says that saves need Python objects, which is true only of that type.

## Goals / Non-Goals

**Goals:** One reader for every path. A smaller sentence in SECURITY.md.

**Non-Goals:** Encryption, signatures, an export format, a network service that accepts uploads, and the proposed dangerous mode, which stays open as later work.

## Decisions

### Change the save, not the decoder

Save priorities and unit IDs as tensors, as sequential prioritised replay does. Admitting more NumPy types would widen what a file can contain.

### Keep the check in this process

`weights_only=True` with an exact allowlist, then the structural check. Transfer's check admits only CPU tensors. Resume keeps tensors on the recorded device, so its check admits that device too. Transfer keeps its separate process, which guards PyTorch's global registry.

### One place adds the note

The runner's outer handler adds it for every exception, and the final clean-up uses the same helper. A recording failure can surface there, after the handler, when training itself finished. Error types that know more keep adding their own detail.

## Decided

These were decided on 23 December 2026, and the recording question on 24 December 2026.

| Question | Decision | What follows |
| --- | --- | --- |
| Should a save be loadable in a way that can run code? | No. Always use the safe loader, with no unsafe mode for now | The [dangerous mode proposal](../../../docs/architecture/DECISIONS.md#proposals-not-decided) stands as later work, after the first release with export. It would be added then, and would amend this change's requirement |
| Should a recording failure stop training? | Yes, as today. The error names the last safe save | A recording can still cost a training run. The live feed never stops one |

## Risks / Trade-offs

- [A rare state holds a type nobody expected] → Run the checkpoint suites over every learner, replay and curiosity combination before removing the old mode.
- [PyTorch's restricted mode has its own faults] → SECURITY.md keeps the advice to open only files you trust.
