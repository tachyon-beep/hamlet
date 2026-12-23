# Proposal

## Why

Every world holds one agent, and the compiler refuses a group with room for two. [Two workers in one world](../../../docs/roadmap.md#two-workers-in-one-world) is the next milestone. This change is its first half: reserve two places, run with one active worker, then change only the active count to two ([Schoolyard](../../../docs/design/schoolyard.md#one-worker-then-two)).

## What Changes

- Allow an agent group with a capacity above one, and declare how many of its places are active.
- Give each active agent its own state, position, observation, memory, legal choices, draws and reward.
- Require `per_agent: shared` on the level's brain, and refuse `per_agent: separate` with a reason.
- Let loops, today's reductions and measures cover every active agent of their own world.
- Let rules read an agent's location, and let a reward include the group only where a term says so.
- Refuse, until later changes land, a shared unit that two agents could take on one tick.
- **BREAKING** Agent groups declare an active count and level brains declare `per_agent`. Every pack is edited once. Declaration, artifact, checkpoint, recording and feed versions move.

## Capabilities

### New Capabilities

- `shared-worlds`: Several agents acting in one world with one shared brain.

### Modified Capabilities

- `loop-agent-rows`: Adds that `all_agents` covers every active agent of the world.

## Impact

State storage, expression readers, commands, effects, item ownership, placement, observation, action selection, replay, curiosity, accounting, checkpoints, evaluation, recordings, the feed and the viewer. The [gap analysis](../../gap-analysis-0.3.0.md#what-assumes-one-agent-per-world) lists the places that would go wrong without an error.

**Order.** Twelfth, first of the milestone. It needs change 1, so that ignored settings cannot hide in the new fields, and change 7, so that two agents' effects have one order.
