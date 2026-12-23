# Design

## Context

Moves are resolved for one agent against walls and edges by [`resolve_move`](../../../src/townlet/substrate/base.py). Placement draws one start per world in [`arena_placement.py`](../../../src/townlet/environment/arena_placement.py), and the feasibility check assumes one. The [movement-resolution](../../specs/movement-resolution/spec.md) and [world-capacity](../../specs/world-capacity/spec.md) specs stay as they are.

## Goals / Non-Goals

**Goals:** Predictable occupancy on grids and the discrete line.

**Non-Goals:** Pushing, collisions on continuous strata, path planning and rules triggered by contact.

## Decisions

### Moves settle together

Take every proposed destination after walls and edges. Accept moves into free room, then settle the rest, until nothing changes. This lets a line move on and stops a swap.

### Legality stays about the world, not the others

A move into an occupied cell is legal and may fail. Masking it would tell an agent where others stand before change 16 lets it see them.

### Grids first

A continuous stratum refuses a blocking group until contact is designed.

## Open assumptions

None of these is decided. Each row states what this change assumes until the project owner settles it. If an assumption is wrong, change its row before the work starts.

| Question | Assumed here | What it settles |
| --- | --- | --- |
| Can two adjacent blocking agents swap places? | No | Whether agents can pass each other in a corridor |
| Is a move into an occupied cell legal? | Yes, and it may fail | Masking it would reveal an agent that the pack may be hiding |

## Risks / Trade-offs

- [A long chain of moves takes many passes] → The number of passes is bounded by the number of agents in the world. Measure it at 2, 10 and 100.
- [Feasible separation is hard to prove] → Use a simple sufficient bound, and refuse with advice when it cannot be shown.
