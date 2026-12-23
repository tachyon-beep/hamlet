# Proposal

## Why

Two workers can ask for one remaining unit on the same tick. Checked one after another, the first in storage always wins. Checked together, both are paid. [q38](../../../docs/architecture/DECISIONS.md#q38) forbids the first and requires a declared tie-break that is seeded and recorded. This is the [second step](../../../docs/design/schoolyard.md#two-requests-for-one-unit) of the milestone.

## What Changes

- Let an author declare a limited unit and how simultaneous requests for it are settled.
- Settle each contest once, before any effect that depends on winning.
- Expose the result of each request to rules, rewards and permitted reports.
- Record every request, the draw and the result.
- Remove the refusal that change 12 put in place for packs that declare a settlement.

## Capabilities

### New Capabilities

- `contested-requests`: Settling simultaneous requests for a limited unit.

### Modified Capabilities

- `slot-claims`: Adds claims made by several agents on one tick.

## Impact

Interaction resolution, item commands, the phase schedule, claims, random streams, availability, records and the viewer.

**Order.** Fourteenth. It needs 12 and 13, because a departing agent must not hold a request. It completes the roadmap's two numbered steps.
