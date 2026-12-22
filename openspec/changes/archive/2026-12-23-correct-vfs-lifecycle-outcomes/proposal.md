# Proposal

## Why

The [VFS implementation review](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-remediation.md#1-correct-existing-behaviour) found six ways a result can depend on unrelated work, lost precision or an inference made after the fact.
Repair these paths before using their results to judge a more general VFS implementation.

## What Changes

- Restrict spawn predicate checks to the worlds actually making the attempt.
  A bad value in another live world must wait until a rule needs it there.
- For the current periodic form, retry a refused replacement at the next
  declared interval. For the current random placement form, request one
  candidate per single replacement regardless of the initial quantity.
  Retire exhausted requests before they consume further draws.
- Honour the declared Poisson probability even near certainty. Preserve the
  world, order and purpose of every admitted draw.
- Keep elapsed and remaining effect ticks exact through VFS hook evaluation.
- Count completed interactions from committed outcomes. Report effort and
  interruptions separately, including across restarts.
- **BREAKING** Corrected scheduling and sampling can change same-seed
  trajectories. Exact counter types can change expression checking.
  Identify affected compiled products and refuse incompatible reuse.

## Capabilities

### New Capabilities

- `spawn-attempts` — Eligibility, retry timing, initial quantities and seeded replacement attempts.
- `effect-time-readings` — Exact elapsed and remaining counters available to authored hooks.
- `interaction-reporting` — Consistent effort, interruption and completion totals from committed decisions.

### Modified Capabilities

## Impact

This change extends the pending contracts for [independent worlds](../2026-12-21-isolate-world-randomness/specs/world-randomness/spec.md),
[object lifetimes](../2026-12-21-preserve-world-interactions/specs/object-references/spec.md)
and [committed interactions](../2026-12-21-preserve-world-interactions/specs/interaction-resolution/spec.md).
It touches item scheduling, expression binding, effects, training summaries,
recording consumers, affected identities, declarations and author references.

The [owner decision](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-remediation.md#retry-timing-and-candidate-count)
also requires authors to define both policies independently in ordinary
VFS. Preserve the information needed to choose the next deadline and the
number of candidates. The [authoring requirements](../../../../docs/design/worlds.md#authoring-retries-and-placement-candidates)
cover next-tick retries and multiple candidates as well as the repaired
forms. Deliver those general facilities under I3 in the remediation plan.

General object libraries, new authoring syntax, additional actors and learner
extensions have separate work there. This proposal leaves the existing
[recovery decision](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/recovery-exit.md) in place.
