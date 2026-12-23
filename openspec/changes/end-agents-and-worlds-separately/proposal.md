# Proposal

## Why

One ending closes a whole world today, which is right for one agent and wrong for two. [q7](../../../docs/architecture/DECISIONS.md#q7) requires each agent group to say what happens to an agent that finishes, and names "leaves" as the first option. The [decision on the last participant](../../../docs/architecture/DECISIONS.md#evaluation-and-participant-decisions) lets a world carry on empty when the author says how.

## What Changes

- Require each agent group to declare what happens when an agent finishes. `leaves` is the first value.
- Say for each ending whether it finishes an agent or the world.
- Close a departed agent's last example once, while the others continue.
- Require a rule for a world that could be left empty.
- **BREAKING** Agent groups, item groups and endings gain required fields.

## Capabilities

### New Capabilities

- `agent-departure`: An agent that finishes while its world continues.

### Modified Capabilities

- `world-endings`: Adds the difference between an agent's ending and a world's.

## Impact

Terminal declarations and evaluation, presence, effects and items of a departed agent, replay successors, measures, evaluation reports, recordings and the viewer.

**Order.** Thirteenth. It needs 12, and ships with it.
