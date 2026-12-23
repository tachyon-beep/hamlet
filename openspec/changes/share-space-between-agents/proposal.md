# Proposal

## Why

After change 12 two agents can stand in one cell and pass through each other. [q33](../../../docs/architecture/DECISIONS.md#q33) splits the rules: the stratum says what a cell may hold, and each group says whether its members block and how they spawn. [STRATA §10](../../../docs/architecture/STRATA.md#10-several-agents-per-world-on-one-stratum-target-not-built) asks for a declared answer when two agents want one cell.

## What Changes

- Let a stratum declare how many blocking things a cell may hold.
- Let each group declare whether its members block, how far apart they spawn, or that they have no place.
- Settle two moves into one place with the contest rule from change 14.
- Refuse a population that cannot be placed.
- **BREAKING** Strata and groups gain required fields.

## Capabilities

### New Capabilities

- `shared-space`: What happens when agents want the same place.

### Modified Capabilities

None.

## Impact

Stratum and group declarations, movement resolution, legal moves, spawn placement and its feasibility check, and the space references.

**Order.** Fifteenth. It needs 12 and 14, because entering a cell is a contest.
