# Proposal

## Why

On `39d876df33f` a worker could reach a job five units away until I moved
both to a different origin. The [translated trip](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/strata-gap-analysis.md#five-units-from-work),
[a missed opening](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/strata-gap-analysis.md#which-tick-opens-the-job)
and [two tools with different wear](../../../../docs/design/worlds.md#follow-a-temporary-effect)
all test whether the worker can act on the facts the author specified.

## What Changes

- Use the same geometry for movement, reach, observation and VFS. Support
  several metric readings on one displacement. Keep a strictly local view
  private even when distant walls connect. Preserve deliberate disclosures.
- Admit legal stationary and one-way play. Place sparse objects reproducibly
  without enumerating a large empty grid or refusing a guaranteed free cell.
- Preserve exact ticks, including beyond 16,777,216. Run elapsed commitments
  without a calendar. Carry the selected offer and what happened to it
  through publication, interruption, completion and restart.
- Follow the actual subject of a reading or effect through movement, expiry
  and reuse. Allocate collections according to eligible owner capacity.
  Replace arbitrary limits with cost warnings and specific technical refusals.
- **BREAKING** Make disclosure choices explicit. Version changes to spatial
  representation, placement, observation and persisted identities. Refuse
  stale inputs and update affected packs and guides together.

## Capabilities

### New Capabilities

- `spatial-observations` — Geometry, legal travel and permitted spatial readings.
- `interaction-resolution` — Exact time, target priority and commitment lifetimes.
- `object-references` — Live subjects, collection membership and authorised joins.
- `world-capacity` — Feasible placement and resource costs for declared worlds.

### Modified Capabilities

## Impact

[Obligation 4](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/recovery-exit.md#4-preserve-space-time-and-the-chosen-object)
covers Strata, arena validation, action resolution, VFS storage, effect and
token publication, and the interfaces consumed during training and transfer.
It supplies transition facts to [5](../2026-12-21-separate-events-rewards-and-measures/proposal.md)
and [6](../2026-12-21-explain-training-and-comparisons/proposal.md). It keeps one actor
per world. General target selection, new movement controls, networks and
a spectator interface remain separate work.
