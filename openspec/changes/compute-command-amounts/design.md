# Design

## Context

[`DurationProgram`](../../../src/townlet/effects/executor.py) already compiles, checks and samples an authored duration once. The two amounts are `StrictFloat` and `StrictInt` in the [command schema](../../../src/townlet/config/effects_config.py).

## Goals / Non-Goals

**Goals:** One treatment of amounts in commands.

**Non-Goals:** A calculated target, position or number of placement attempts, and strength that changes while an effect runs.

## Decisions

### Follow duration

Use the same expression checks, draw rules and error type. Read the caller's state, because the command belongs to the caller.

### Charge the work as it happens

Placement attempts are already charged against the tick's work limit when they run. A calculated quantity uses the same charge, so no new estimate is needed.

## Open assumptions

None of these is decided. Each row states what this change assumes until the project owner settles it. If an assumption is wrong, change its row before the work starts.

| Question | Assumed here | What it settles |
| --- | --- | --- |
| Is a calculated quantity of 0 allowed? | Yes, and it places nothing | A literal 0 stays refused, since it can never do anything. UAC §5.5 asks for positive counts, so this amends it |

## Risks / Trade-offs

- [The identity of existing packs moves] → Lower a literal to the same stored form as today, and check that its behaviour hash is unchanged.
