# Design

## Context

See the [budget example](proposal.md#why). The [clock ledger](../../../../src/townlet/training/clock_ledger.py)
already counts vector ticks, eligible transitions, optimiser updates and
completed batches separately. [DemoRunner](../../../../src/townlet/demo/runner.py)
can reach its launch limit before it judges the declared training horizon.
The [study worker](../../../../scripts/learning_check/train_worker.py) applies
another test for completion. A checkpoint can represent an initial policy.

## Goals / Non-Goals

**Goals.** Let an operator trace a result back to the exact learner state
and explain a failed attempt without guessing which work was committed.
Allow useful comparisons while preserving experiment-specific admission.

**Non-goals.** Keep whole vector steps, current learner families and
episode recovery. Leave continuing worlds, live interventions, new
save points, study orchestration, curriculum and external export to the
[separate capabilities](../../../../docs/roadmap.md).

## Decisions

### Use the accepted clocks and one reason for stopping

Extend compiler replay feasibility with sound bounds from resolved
predicates, including a guaranteed first-step ending. Compare the maximum
available experience with replay requirements at each possible update.
Account for sequence eligibility and cadence. A sampled early ending
cannot prove impossibility. Reject provably impossible declared training,
repeat known constraints at pre-run and keep the runtime check where the
bound is inconclusive. Explicit fresh evaluation remains available.

At launch intersect the effective episode stop and live budget with the
accepted boundary. A positive training request too small for the first
whole step yields an explicit no-work result, with the required minimum
and unused amount. Keep any valid initial save identifiable. A budget
that allows one tick can leave useful experience and zero updates. Explain
replay warm-up, cadence or truncation. Preserve explicit zero-episode
inspection and idempotent resume at an already finished boundary.

Have the runner publish one disposition shared by launchers, the database
and machine-readable summaries. Include requested limits, effective seed,
starting boundary, attempted and retained counts with units, unused budget,
cut reasons and update diagnosis. Derive retained counts from the accepted
checkpoint and report launch deltas separately from lifetime totals. Keep
a failed attempt separate from the immutable earlier save. Reading the
latest database counters to describe an older checkpoint would mislabel it.

### Keep failure evidence outside training data

Bind source and expression locations at compilation. Associate the active
decision, masks, operands, targets and term identities with execution.
Materialise the failing row and preserve the original exception chain on
error. For an empty mask include contributing exclusions and the relevant
state before sampling. Use the inputs actually read. Re-evaluating a
random expression can fabricate a different explanation.

Show the operator the run, actor, world, episode, tick and most recent
safe save, including when none exists. Keep restricted diagnostics out
of policy inputs and public replay. Preserve the existing writer locks
and checkpoint admission order. Quarantine a diagnostic prefix from
samples, progress, published recordings and recovery. Do not commit a
partially failed vector step.

### Compare a declared difference without weakening admission

First load each checkpoint against its own experiment. Keep the ordinary
[held-out identity](../../../../src/townlet/demo/evaluation_view.py) and
[reward comparison](../../../../scripts/compare_runs.py). A labelled
information comparison uses an additional checked projection of the
compiled experiment. It isolates only authorised publication and its
dependent presentation or encoding metadata. Retain both full identities
and expose the actual differences. Dropping the entire groups hash would
also hide physics and write permissions.

Match physical rules, state definitions, rights, vision, clocks, stop
conditions, action meanings, external input generation and the selected
measure. Compare the ordered worlds, seeds, episode sequences, cap and
evaluation controls. Hold the rest of the treatment fixed for an
information-only claim. Check external inputs by world and instant under
the same draw protocol. Where coupling cannot be established, give
separate scores and a reason. A matching hash of shapes or a matching
prefix alone cannot establish pairing. Never require policy-dependent
consequences to agree.

Report the actual paired population, exclusions, per-side sample counts
and direction of subtraction. Do not manufacture pairs for missing
observations. Keep each checkpoint’s training seed, weights, work and
evaluation seed identifiable. Repeated plays measure one policy.

### Explain what transfers before installing tensors

Extend the verified [transfer description](../../../../src/townlet/training/transfer.py)
with derived, comparable meanings for observations, normalisation,
bindings, memory, actions, timing and learning settings. Show old and new
values, matches, exclusions and reinitialised parameters before installation.
Validate any new evidence against its source. Existing hard compatibility
checks still apply. A change in scale or discount deserves disclosure
even when a deliberate parameter transfer remains permitted. Stage a
target-owned copy. A recipient starts its own training history.

### Measure the actual repeated work

Compare dense, sparse and early-ending batches at fixed live work.
Count policy rows and bytes copied at every retained boundary separately
from published saves. Time equivalent runs on CPU and CUDA. Compact
inactive rows or reuse immutable data only where it helps while preserving
per-world RNG, native training draws, recurrent state, valid experience,
clock cadence and exact recovery. Restarting finished lanes or retaining
mutable references changes the experiment.

## Risks / Trade-offs

- Failure tracing adds hot-path work → bind sites once and gather detailed
  diagnostics only on failure, retaining transient operands where needed.
- Proxy identities can admit invalid pairs → use a positive list of
  publication differences, test one physical change at a time and refuse
  an unverified pair.
- Performance changes can shift learning → compare ordered updates and
  resumed state with the unoptimised control on each device.

## Migration Plan

Own runner disposition, operator diagnostics, training evidence, comparison
and transfer. Consume [4’s interface](../2026-12-21-preserve-world-interactions/design.md)
and [5’s samples](../2026-12-21-separate-events-rewards-and-measures/design.md)
through the current compiler, step and completion boundaries. Version
changed checkpoint, database, evaluation, comparison and transfer records
with their readers. Reject incomplete evidence before mutation. Preserve
the previous runtime, compatible saves and packs for rollback. Recheck
the [combined run](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/recovery-exit.md#working-on-repairs-4-to-6-in-parallel).
