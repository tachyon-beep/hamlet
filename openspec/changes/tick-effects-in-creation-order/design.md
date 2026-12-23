# Design

## Context

[`_tick_scope_collection`](../../../src/townlet/effects/manager.py) walks a copy of the list backwards, so that removing an entry does not move the ones still to come. The order is a side effect of that technique.

Each scope keeps one list for each target, in a dictionary. The outer loop visits targets in the order in which they first had an effect that episode, and a target keeps its place after its effects end. An item loses its place when it leaves.

## Goals / Non-Goals

**Goals:** One order for everything an author can queue.

**Non-Goals:** Authored priorities between effects.

## Decisions

### Walk forwards by identity

Take the instances that exist at the start and check each by identity before it runs. That gives the same safety without the reversed order.

### Order across targets by creation number

Every effect already has a number that counts up within its world. A renewal or merge keeps it and a replacement takes a new one. Tick a world's effects in a scope by that number. Without this, two workers' effects would run in an order that no page states, which [q38](../../../docs/architecture/DECISIONS.md#q38) rejects for simultaneous actions.

### Change it now

No shipped pack depends on the order. The second worker will add more effects per world, which makes a later change dearer.

## Decided

These were decided on 23 December 2026.

| Question | Decision | What follows |
| --- | --- | --- |
| Which order do effects run in? | Oldest first | Results change where two effects in one scope of a world do not commute |

## Risks / Trade-offs

- [An outside pack's results move] → The effects family has no semantics version today. Add one, so that an old save is refused instead of continuing under new rules.
