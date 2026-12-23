# Proposal

## Why

A pack can write to an object's protected member through a loop or an item effect, compile cleanly and stop hours later with `PermissionError` ([G12](../../gap-analysis-0.3.0.md#partly-built)). The same write in an item's own program is refused at compile. [VFS §4.3](../../../docs/architecture/VFS.md#43-engine-dynamics-and-the-write-check) promises the check at compile for all of them.

## What Changes

- Check writes to `item.<member>` inside `for_each` loops against every group the collection can hold.
- Check writes in item effects against every item group the effect can reach.
- **BREAKING** A pack that would fail when the write ran is refused at compile.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `object-references`: Adds permission checks for writes that reach an object through a loop or an effect.

## Impact

Static access validation and its diagnostics. No runtime behaviour changes, and the runtime check stays.

**Order.** Second. Independent of the others.
