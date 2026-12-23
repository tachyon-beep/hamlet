# Proposal

## Why

A queue, a corridor or a production line has one axis. A grid must have at least two, so an author writes a grid that is one cell high and removes two moves, or a continuous line with rounded steps. [STRATA §5](../../../docs/architecture/STRATA.md) lists the discrete line as core design, and the [roadmap](../../../docs/roadmap.md#space) lists it as wanted.

## What Changes

- Accept a one-axis grid, with every rule that grids already have: edges, walls, zones, vision, reach and placement.
- Give it two moves, and the names LEFT and RIGHT.
- Show it in the viewer as one row.

## Capabilities

### New Capabilities

- `discrete-line`: A one-axis grid.

### Modified Capabilities

None.

## Impact

The stratum schema, the grid substrate, action names, observations, the viewer and the stratum references. Existing packs are unchanged.

**Order.** Nineteenth. Independent, and useful for small milestone tests.
