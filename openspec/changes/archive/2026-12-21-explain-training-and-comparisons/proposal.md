# Proposal

## Why

On `39d876df33f`, four transaction worlds with budgets of 1, 5 and 128
all reported completion after 0, 0 and 8 updates respectively. An operator
needs to know [what was learned](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/execution-gap-analysis.md#a-completed-run-with-no-work),
what survived a fault and what a comparison or transfer actually establishes.

## What Changes

- Report requested, attempted, retained and unused work in the right units.
  Detect impossible training early, explain zero updates and preserve
  deliberate tests of fresh policies. Align runner and launcher results.
- Diagnose a failed decision with its source, operands, world, actor, tick,
  stack and last safe save. Preserve exact recovery and distinguish an
  interrupted attempt from a deliberately shortened training batch.
- Keep reward comparisons and admit a labelled change of information alone.
  Require a common measure and matched held-out inputs. Admit each checkpoint
  against its own pack. Separate independent training seeds from repeat play.
- Explain input, action and learning changes before transferring parameters.
  Preserve deliberate partial reuse and verify the recipient can keep learning.
- Measure avoidable inactive work and checkpoint copies against equivalent
  training and recovery.
- **BREAKING** Version affected reports and persisted evidence. Refuse
  incompatible data.

## Capabilities

### New Capabilities

- `training-accounting` — Work, learning opportunities and the saved boundary.
- `run-failures` — Actionable diagnostics and exclusion of failed work.
- `paired-evaluation` — Comparable trials across distinct admitted experiments.
- `policy-transfer` — Meaningful differences and trainable reuse of weights.

### Modified Capabilities

## Impact

[Obligation 6](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/recovery-exit.md#6-make-training-failure-and-comparison-intelligible)
covers preflight, trainer, launchers, saves, evaluation, comparison and
transfer. It consumes [4’s interface](../2026-12-21-preserve-world-interactions/proposal.md)
and [5’s outcome samples](../2026-12-21-separate-events-rewards-and-measures/proposal.md).
It preserves episode saves. Tick saves, automated studies, curriculum and
candidate selection, the training viewer and external game export remain
separate work.
