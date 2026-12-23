# Design

## Context

[`check_path`](../../../src/townlet/universe/validation/static_access.py) skips `item.<x>` when it knows no single item profile, and says that the runtime authorises it. [Collections](../../../src/townlet/vfs/collections.py) already record which groups they can hold, and the read side already requires a name to exist on every possible owner.

## Goals / Non-Goals

**Goals:** The write side follows the rule that reads follow.

**Non-Goals:** Data-dependent permissions, and any change to who may write.

## Decisions

### Check every possible owner

Refuse when any reachable group denies the write. The alternative, a warning, leaves the failure for later in the run, which is the fault being fixed.

### Keep the runtime check

It protects a loaded artifact and costs little.

## Risks / Trade-offs

- [A pack relies on a branch that never reaches the sealed group] → The author narrows the collection's groups, or uses two collections. Say so in the message.
