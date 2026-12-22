# Proposal

## Why

John [approved five repairs](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-remediation.md#five-approved-repairs)
after the command and claim investigation at `027b471b57b`. The
[architecture decision](../../../../docs/architecture/OPEN_QUESTIONS.md#independent-branches-and-bounded-allocation)
changes what `parallel` means, bounds same-tick work and replaces the
unproven numeric holder route with typed VFS allocation.

Commit `1e418bd1d2b` implemented the source for all five without tests.
Its message records that testing was paused. A CPU run of the full suite
on 21 December 2026 found nine tests that pass at `027b471b57b` and fail
at `1e418bd1d2b`. Black and mypy each flag one file from that commit.
Nothing exercises the new cycle bound, claim checks, branch isolation,
delivery order or two-place allocation. Settle these before the
[R1–R6 repairs](../2026-12-23-correct-vfs-lifecycle-outcomes/proposal.md) build on
the same scheduler and executor.

## What Changes

- Bound same-tick execution. Count every immediate lifecycle edge,
  including reapplication. Reject provable unconditional cycles on
  compilation. Charge cumulative work per world and tick across both
  drains. Diagnose exhaustion with the world, tick and call path and
  never publish an incomplete step.
- Make every execution limit a declared experiment setting: work per
  world and tick, pending entries, longest delay and cascade depth. The
  pack supplies each value. Inspection and the pre-run report show it,
  and it enters the compiled identity, resume gate and comparison inputs.
- Validate slot claims at compilation and reload. Require a slot axis,
  a payload that fits it and an explicit integral count in `[0, width]`,
  even for an action that is currently inactive. Zero remains a no-op.
- Give each `parallel` branch the group's entry values, including reads
  in immediate hooks. Reject overlapping mutations, direct or indirect,
  unless the author resolves them explicitly after the group.
- Evaluate a delay's length on enqueue. Deliver in due-tick and enqueue
  order. Append new zero-delay work behind ready siblings and skip
  cancelled owners.
- Let a pack select, grant, refuse and release one of two typed places
  through ordinary VFS declarations, with no Python allocation policy.
- Refuse a `for_each` agent row that is not provably in its own world, and
  let a loop over a null `agent_ref` visit nobody.
- Classify and resolve the nine failing tests, re-record the shipped
  identities for compiled format 1.100 and clear the lint and type findings.
- **BREAKING** Packs with command programs must declare the execution
  limits. Shipped packs and fixtures declare the values the engine
  applies today, so their behaviour is unchanged.
- **BREAKING** A number no longer names an agent in `for_each`. Read an
  `agent_ref` or use `all_agents`. No shipped pack is affected.
- **BREAKING** Sibling reads in `parallel` no longer see earlier siblings'
  writes. Compiled format 1.100, checkpoint format 40 and expression semantics
  `consumer-snapshot-v2` require a rebuild and refuse older artifacts
  and continuations.

## Capabilities

### New Capabilities

- `command-execution-bounds` — Finite same-tick work under declared limits, with attributable exhaustion.
- `slot-claims` — Checked slot width, payload and count for numeric claims.
- `independent-branches` — Entry snapshots and explicit conflict resolution for `parallel`.
- `command-delivery-order` — Separate scheduling and ordered delivery of delayed work.
- `typed-place-allocation` — Authored selection and release of several typed places on one offer.
- `loop-agent-rows` — Loops that name agents only of their own world.

### Modified Capabilities

None. The approved behaviour extends the [world randomness](../../../specs/world-randomness/spec.md),
[object references](../../../specs/object-references/spec.md) and
[compiled experiment](../../../specs/compiled-experiment/spec.md) baselines
without changing their requirements.

## Impact

This change covers the effects compiler, executor, scheduler and branch
analysis, the transition write compiler, spawn-cycle validation, the
command codec, shipped pack identities and the configuration references
for effects, actions and variables. It changes no token layout or random
draw domain. Equal random operands in sibling `parallel` branches are
numbered by what each branch changes, not by position.

R1–R6, training controls, library syntax and shared actors stay in their
own changes. This proposal leaves the [recovery decision](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/recovery-exit.md)
and repair order in place.
