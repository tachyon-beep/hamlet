# Proposal

## Why

After change 12 agents affect each other and cannot see each other. [q8](../../../docs/architecture/DECISIONS.md#q8) and [q39](../../../docs/architecture/DECISIONS.md#q39) allow sight of others only through declared exposure, filtered by vision. [q27](../../../docs/architecture/DECISIONS.md#q27) and [q66](../../../docs/architecture/DECISIONS.md#q66) promise reductions over a group and more kinds of reader once worlds hold several agents.

## What Changes

- Let a member of an agent group be exposed to the agent itself, to others or to a named group.
- Publish one row for each other agent that the observer may see, filtered by the stratum's vision.
- Let expressions reduce over a named group, with a filter and an explicit value for the empty case.
- Add a typed reference to the agent that an expression belongs to.
- **BREAKING** `exposed_to` and `readable_by` take the wider set, and members of agent groups stop using `agent`. Observation layouts move for packs that use it.

## Capabilities

### New Capabilities

- `seeing-others`: What one agent can learn about another.

### Modified Capabilities

None.

## Impact

Access roles, token types and publishers, group reductions, the expression reference and the observation pages. Transfer across a changed layout follows today's rules.

**Order.** Sixteenth, last of the milestone's activities. It needs 12 and 13, since presence can change. It can swap places with 15.
