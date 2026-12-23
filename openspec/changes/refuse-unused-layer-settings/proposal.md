# Proposal

## Why

A Q head with no hidden layers must still declare `activation`, `layer_norm` and `dropout`, which it never uses and which change its identity. Refusing them is [approved](../../../docs/architecture/DECISIONS.md#later-learning-choices). An encoder with no hidden layers has the same fault. Changing only its unused activation produced a second brain hash ([K5](../../gap-analysis-0.3.0.md#choices)).

## What Changes

- Refuse the three settings on a `q` head or a flat encoder with `hidden: []`, and require them when there are hidden layers.
- **BREAKING** Packs with an empty stack drop those fields. Brain identities, the declaration version and the checkpoint format move.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `author-diagnostics`: Adds layer settings that no layer uses.

## Impact

The brain declaration, inspection, the migration tool, shipped packs with a direct head, and the brain reference.

**Order.** Tenth. Land it with change 7, since both invalidate saves.
