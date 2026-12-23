# Proposal

## Why

`inspect` can read a compiled experiment without its source pack, and a run cannot start from one. [Decision 1](../../../docs/design/compiler.md#what-the-recipient-gets) of the compiler design says that a recipient should be able to inspect it, choose a level and run it with nothing else from the author. Two detached levels already ran through the engine by hand.

## What Changes

- Accept a compiled file wherever training and evaluation accept a pack.
- Check the file and explain a version that this Hamlet cannot run.
- Stop storing the author's absolute path in the file.
- Record in the run that it began from a file, and which one.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `compiled-experiment`: Adds launching from the file alone.

## Impact

Launch resolution, the runner, evaluation, the artifact format and two reference pages. The compiled version moves.

**Order.** Twentieth. It needs change 4, because the promise of equal results rests on the execution profile.
