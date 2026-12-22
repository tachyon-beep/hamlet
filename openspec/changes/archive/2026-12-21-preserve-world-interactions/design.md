# Design

## Context

The [proposal](proposal.md) starts from `39d876df33f`. The compiler now
fixes interaction order, the VFS reads the consumer’s snapshot and command
draws identify their sites. Those guarantees can still preserve the wrong
coordinate, tick or subject. The environment currently sends a floating
tick and [fills observable effect owners with −1](../../../../src/townlet/environment/vectorized_env.py).
The [publisher](../../../../src/townlet/environment/token_publishers.py)
also accepts only one owner per column across worlds.

## Goals / Non-Goals

**Goals.** Carry one decision from its legal choices to the realised
interaction and its authorised observations. Prepare geometry, bindings
and storage once. Bound repeated work by the actual representation.

**Non-goals.** Keep today’s discrete choice interface, one actor per world
and existing calendar semantics. New substrate families, path reactions,
arbitrary target selection, mixed rosters and cameras follow recovery.
Use ordinary VFS for deposits, wear, refunds and ownership policy.

## Decisions

### Compute in the declared geometry

Compile continuous bounds and fixed points into an origin and local
offsets before any lossy conversion. Retain enough precision to reconstruct
absolute positions for VFS and records. Check step, radius, endpoints and
normalisation together on the selected backend. Represent the translated
five-unit trip. Clamping published values alone leaves reach broken.

Expose the boundary-adjusted displacement to metric evaluation once.
Walking and straight-line readings use that displacement directly. A
second norm of a rounded unit direction can flip a threshold. Strata’s
configured metric still decides reach. Keep all supported boundary modes
and the zero-width aspatial path.

### Choose what the worker may learn

Compile a distinction between an intentional whole-region report and a
strictly local report. Retain q30 region identity when requested. In the
local case apply visibility and access before grouping, ordering and
summarising. Size the declared output for visible fragments. Invalid
capacity must never silently merge or drop observations. Check other
channels, including target rows, masks and derived distances. Tell the
author about deliberate extra disclosures at compile and pre-run.
Filtering the coordinates of already grouped walls leaves a clue.

### Make reachability advice and placement precise

Keep malformed geometry, violated constraints and guaranteed absence of
any legal choice as errors. Explain potential traps or lack of movement
as advisories when an actor can still act. A required round trip cannot
be inferred from a grid. Preserve resolution-time requirements even when
an open target made the action selectable.

For each ordered placement, exclude fixed and blocked cells. Bound earlier
occupancy by distinct possible competitors *and* their distinct reachable
cells inside the candidate set. Resolve ambiguous finite overlaps by
matching earlier draws to candidate cells. A potential exhaustion needs
a feasible earlier draw sequence. Use counts for unrestricted spaces,
boxes and repeated zones before considering explicit cells. This admits
the [A–B–C strip](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/strata-gap-analysis.md#where-the-worker-starts)
without retrying an unlucky draw or changing its probability.

For sparse unrestricted layouts sample without replacement by coordinate.
If collisions make this expensive, switch to sampling uniformly from the
remaining cells with the same world’s stream. Taking the first free cell
would favour one end of the grid.
Skip flat strides when the plan can use axes. Keep the shared random
ordering for overlapping zones and the distinct world and episode draw
lifetimes. Independent resampling per zone can bias that ordering. Keep
dense plans where the real work warrants them. Preserve the seeded mapping
for unchanged plans. Version changed draw mappings and check replay from
accepted seeds.

For two offers choosing from {A, B} then {B, C}, I checked all six orders
with the [current placement code](../../../../src/townlet/environment/arena_placement.py).
One yields (A, B), two yield (A, C) and three yield (B, C). A fresh draw
for the second offer would give the wrong proportions even though every
individual placement looked legal.

### Keep time and resolution attached to the decision

Use an integer tick through the engine, VFS comparisons, clock reduction
and records. Reduce by the period before forming a floating phase. Preserve
decimal window boundaries. Check exactness where a publication requires a
conversion. The existing `time_in_window` helper requires a declared level
period. Diagnose a missing period at that use. Elapsed work and a
counter advanced by a VFS rule need only the decision tick. The
[authored clock design](../../../../docs/design/variables.md#one-clock-many-schedules)
allows independent schedules over that tick.

Use the compiled order when resolving `INTERACT`. Capture the active world,
actor, entry tick, chosen action, actual target if any, and progress change
at the point of resolution. Distinguish unfulfilled requirements, continued
work, interruption and completion. Reuse the existing interaction predicates.
A later lookup of the first open target can point to the wrong job.

### Separate a live object from its storage

Keep the [pooled arena](../../../../docs/architecture/OPEN_QUESTIONS.md#a44-groups-and-capacity).
Resolve a subject by world, scope and live instance, including its generation
where rows recycle. Carry that binding through effects, delayed work and
publication. Distinguish a raw row, a live reference, the item slot, a
member’s subject and the author’s collection projection. Use a per-world
binding for observable effects. Mask unauthorised associations before
publication. Reusing an unrelated token lane would change its meaning.

Compile [collection storage](../../../../src/townlet/vfs/collections.py)
by capacity of eligible live owners, with a mapping from the pooled row.
Include the mapping in allocations, snapshots and release. Check failed
admission, expiry and recycling. A fixed block for every possible row
charges every coin for a bag it cannot own.

### Derive workable sizes before allocation

Use checked arithmetic for axes, movements, tensor shapes, observations,
effects, collection cells and history. Derive a common compatible coordinate
width for ordinary ranks and widen where required by a compiled interface.
A universal width of 100 merely changes the ceiling. Preserve current
cross-rank transfer where semantics match. Separate actual addressability,
backend or declared budget failures from size advisories. Count the expanded
action vocabulary before materialising it. Avoid enumerating an empty
high-rank world during validation as well as placement.

## Risks / Trade-offs

- New geometry or draws alter decisions → compare fixed paths and masks,
  verify within-device replay, lane permutations and independent worlds.
- Compact storage adds indirection → measure lookup, expiry, publication
  and memory for both a bag and a request queue.
- Visibility can depend on topology → compare complete policy inputs,
  including spare rows, when only a hidden connection changes.

## Migration Plan

Own geometry, time, placement, interaction facts and observation layouts.
Supply their semantics to [5](../2026-12-21-separate-events-rewards-and-measures/design.md)
and [6](../2026-12-21-explain-training-and-comparisons/design.md) through existing
step and compiled-level interfaces. Keep changes to shared emitters narrow.
Exercise the existing consumers before integrating the other two changes.

Update declarations, examples and references together. Stamp affected
compiled, placement, action, token, layout and saved identities. Record old
and new token schema hashes with the reason and check both parity pins.
Reject stale layouts before use. Roll back with the matched prior packs,
runtime and untouched saves. Recheck the [combined run](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/recovery-exit.md#working-on-repairs-4-to-6-in-parallel).
