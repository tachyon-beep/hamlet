# Proposal

## Why

The strength of an effect and the number of items placed must be literal numbers, while an effect's duration can be calculated. [UAC §5.5](../../../docs/architecture/UAC.md) sets checked calculations for all three as the target. Today an author who wants strength to follow tiredness writes one branch for each value.

## What Changes

- Accept a VFS expression for `intensity` and `quantity`, with the checks that `duration` has.
- Keep literals working, with the same results.
- Stop with a located error when a live value is out of range.

## Capabilities

### New Capabilities

- `command-amounts`: Calculated strength and quantity in commands.

### Modified Capabilities

None.

## Impact

The command schema, compiler and executor, static access checks, and the effects and items references. Declaration and compiled versions move.

**Order.** Seventeenth, and independent of the milestone. It needs change 1, which gives sampled commands the same refusals.
