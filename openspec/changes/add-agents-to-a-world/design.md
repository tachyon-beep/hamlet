# Design

## Context

The refusal is in [`groups_config.py`](../../../src/townlet/config/groups_config.py). In a scratch copy, removing it and the token capacity check led to a third refusal, so nothing silent is reachable today. Ten sites would be silent once those guards go. The main one is [`registry.py`](../../../src/townlet/vfs/registry.py), which takes the number of worlds from the number of agents.

The decisions behind this change are [q1](../../../docs/architecture/DECISIONS.md#q1), [q3](../../../docs/architecture/DECISIONS.md#q3), [q31](../../../docs/architecture/DECISIONS.md#q31), [q42](../../../docs/architecture/DECISIONS.md#q42), [q53](../../../docs/architecture/DECISIONS.md#q53) and [q54](../../../docs/architecture/DECISIONS.md#q54).

## Goals / Non-Goals

**Goals:** The first step of the roadmap milestone. A one-agent pack behaves as it does today.

**Non-Goals:** Departure (change 13), contested requests (14), cell limits and blocking (15), sight of other agents (16), separate networks, reductions that name another group (16), several brains, agents that join a running world, and turns that skip an agent.

## Decisions

### Store agents in flat rows with a map to their world

Row `world × capacity + place`, with one shared map from row to world. The item arena already works this way, and most consumers already index a flat agent row. A `[world, place]` tensor would touch every consumer's shape for the same information.

### Test first, guards last

Write a failing test for each silent site before removing a guard. Remove the capacity guard in the last task of the change.

### Agents may share a cell for now

Nothing blocks until change 15, and the reference page says so.

### No sight of others for now

An agent sees itself, as today. Inspection reports that two agents can affect each other without seeing each other.

### One ending for a world for now

Any agent's ending closes its world, as today. Change 13 separates them. Release the two together, because [q7](../../../docs/architecture/DECISIONS.md#q7) wants departure declared from the start.

## Open assumptions

None of these is decided. Each row states what this change assumes until the project owner settles it. If an assumption is wrong, change its row before the work starts.

| Question | Assumed here | What it settles |
| --- | --- | --- |
| What is the field for the active count called? | `active`, beside `capacity` | A name only. The page calls it the active count |
| Where does `per_agent` live? | On the level's brain | [AGENTS §6](../../../docs/architecture/AGENTS.md#6-what-an-author-writes) binds the level brain with it |

## Risks / Trade-offs

- [A silent site is missed] → Run every pack at capacities 1 and 2 with one active agent and require equal trajectories. Then compare two agents in one world with a plain Python reference of the same rules.
- [Memory grows with reserved places] → The estimate and the launch report show reserved and active places separately.
- [The change is large] → Each task group below keeps one-agent packs green, so the work can land in several pull requests with the capacity guard still in place.
