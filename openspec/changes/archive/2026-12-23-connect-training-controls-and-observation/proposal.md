# Connect training controls and observation

## Why

A worker can earn a payment just before shutdown discards its batch. Adding live observation and candidate selection independently could count that payment twice on retry or keep a candidate chosen on discarded work. [Recovery repairs 7 and 8](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/recovery-exit.md#7-restore-lost-training-controls) need the same account of what happened.

## What Changes

- Let a VFS condition over accepted training evidence choose the next practice task for one learner. Preserve the history that makes the next choice reproducible.
- Require a VFS rule for replay eligibility across lessons. Make the treatment of priorities and scaling history explicit. Preserve the original task, payment and draws on retained examples.
- Select a useful training candidate by a separate authored criterion. Protect the latest safe continuation even when it scores worse.
- Let spectators follow a chosen training world from observation to decision to result. Distinguish attempted work, accepted batches and durable saves across pause, retry and rewind.
- **BREAKING** Version any changed compiled, checkpoint, recording, database and viewer contracts with their implementation. Refuse incompatible continuation or playback explicitly.

## Capabilities

### New Capabilities

- `practice-progression` — Change lessons within a fixed experiment and resume the same learning decisions.
- `training-candidates` — Keep the candidate the author selected and the safe point the runner can resume.
- `training-observation` — Follow actual training with independent views and reconcile discarded work.

### Modified Capabilities

None. The proposal builds on pending changes listed below.

## Impact

This proposal builds on [training accounting](../2026-12-21-explain-training-and-comparisons/specs/training-accounting/spec.md), [payment evidence](../2026-12-21-separate-events-rewards-and-measures/proposal.md) and [interaction reporting](../2026-12-23-correct-vfs-lifecycle-outcomes/specs/interaction-reporting/spec.md). It affects compilation, VFS read permissions, learner state, replay, checkpoint publication, recording and the viewer. The existing static curriculum and episode-boundary recovery remain supported.

The [worked example](../../../../docs/design/execution-and-training.md#one-decision-through-a-restart) applies the [approved replay rule](../../../../docs/architecture/OPEN_QUESTIONS.md#changing-lessons) to two tasks with the same reward. The author chooses to keep compatible examples from both. Shared worlds, validation trials and saves within an episode retain their [later scope](../../../../docs/roadmap.md).
