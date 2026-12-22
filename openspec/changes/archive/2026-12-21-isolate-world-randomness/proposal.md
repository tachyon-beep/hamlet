# Proposal

## Why

With fixed weights, one extra tick in an [evaluation world](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/execution-gap-analysis.md#one-more-tick-in-another-world)
changed another world’s next decision from ADVANCE to WAIT. In a
[command pipeline](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-gap-analysis.md#yesterday-and-the-next-draw),
an unused ROLL sample moved the next BED draw in that world.

## What Changes

- Give each world independent policy randomness during checkpoint play
  and evaluation, including Monte Carlo dropout. Preserve stochastic
  sampling, batching, recurrent state and the greedy control.
- Give independent command draws stable identities across unrelated edits.
  Retain intentionally shared samples and the order within a declared sequence.
- **BREAKING** Identify the revised random behaviour in recorded runs and
  reject incompatible continuation. Restore all required state at supported
  boundaries and undo draws from refused operations.
- Keep explicitly shared learning and curiosity working while preserving
  world-local simulation and resource ownership.

## Capabilities

### New Capabilities

- `world-randomness` — Preserve each world’s draws across execution order, unrelated actions and continuation.

### Modified Capabilities

## Impact

[Recovery obligation 3](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/recovery-exit.md#3-keep-independent-worlds-independent)
covers the policy selector, network dropout, command and effect execution,
recovery state, CPU and CUDA checks. Seeded results in affected modes may
change across versions. The work does not add new checkpoint boundaries,
independent learners, new trial orchestration or multiple actors per world.
