# Proposal

## Why

After a restock the [named fraction](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-gap-analysis.md#which-stock-did-the-rule-read)
still read 0.2 while the same calculation inline read 0.8, reversing a worker’s
decision. Reusing eight named doublings cost 255 additions inside one rule.

## What Changes

- **BREAKING** Correct named pure reads to use the consumer’s visible state,
  including helpers that require static metadata. Rebuild stale executable plans.
- Keep a saved value, history read and sampled result tied to their declared
  instant. Preserve phase order, active rows, access, error handling and draw identity.
- Reuse equivalent pure work on one snapshot. Bound recurring work by the
  distinct calculations actually needed. Keep runtime efficient after reload.
- Preserve conditional masking and check an editable, sparse set of codes
  against existing general operations. Validate results at real receiving boundaries.

## Capabilities

### New Capabilities

- `vfs-expression-evaluation` — Define when consumers read a formula or a stored value and when evaluations may share a result.

### Modified Capabilities

## Impact

[Recovery obligation 2](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/recovery-exit.md#2-give-a-reusable-rule-one-meaning)
covers expression binding, transition and command lowering, evaluation,
plan reconstruction, examples and tests. A corrected rule can change a
training trajectory. Preserve existing valid author declarations. No new
random stream scheme, signalling system, inventory operation or wholesale
batching rewrite is required.
