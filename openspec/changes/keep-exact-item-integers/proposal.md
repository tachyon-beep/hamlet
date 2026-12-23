# Proposal

## Why

Whole-number members work on the world and on agents, and are refused on objects. An author who counts servings or a serial number on an item must use a decimal, which stops being exact above 16,777,216. [PRIMITIVES §5](../../../docs/architecture/PRIMITIVES.md) and the [roadmap](../../../docs/roadmap.md) list this as wanted, and exact storage exists for every other owner.

## What Changes

- Accept `type: int` on item members and store it exactly.
- Allow whole-number arithmetic, comparison and reductions on it.
- Allow exposure under the rule that other integers follow.

## Capabilities

### New Capabilities

- `item-integers`: Exact whole numbers on objects.

### Modified Capabilities

None.

## Impact

Item storage, expression reads and writes, access checks, checkpoints, observations of items and the variables reference. The checkpoint format moves.

**Order.** Eighteenth. Independent.
