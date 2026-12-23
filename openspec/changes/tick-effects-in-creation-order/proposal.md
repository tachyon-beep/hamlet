# Proposal

## Why

Two effects on one target run newest first, and only a comment in a test says so ([G20](../../gap-analysis-0.3.0.md#not-documented)). A worker with a bonus of 10 and a rule that applies (x + 1) × 2 ends the tick with 12 or 22 depending on that order. Interrupts, delayed work and collections already use creation order.

## What Changes

- Tick the effects on one target in the order they were created.
- State the order of the four scopes: global, agent, item, affordance.
- **BREAKING** Results change where two effects on one target do not commute. The effects family gains a semantics version.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `command-delivery-order`: Adds the order in which active effects tick.

## Impact

The effect manager, its identity, and the effects and runtime references. Packs whose effects commute give the same results.

**Order.** Seventh. Do it before change 12.
