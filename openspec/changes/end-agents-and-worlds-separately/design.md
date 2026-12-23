# Design

## Context

Change 12 keeps one ending per world. The terminal program already records every match and selects one ([UAC §4.7](../../../docs/architecture/UAC.md#47-facts-and-stopping)). The [Schoolyard design](../../../docs/design/schoolyard.md#after-the-last-worker-leaves) gives the numbers used in the scenarios.

## Goals / Non-Goals

**Goals:** Departure, world endings and an empty world, each stated by the author.

**Non-Goals:** New agents entering a running world, agents that wait or stay without a brain, and continuing worlds with no episode end.

## Decisions

### The place stays empty

A departed agent's place is not reused in the episode. Reuse needs a lifetime identity, which arrives with admission.

### Declare the reach of an ending

An explicit field is safer than deriving it from the variables the condition reads, because a world ending can read an agent's state through a reduction.

### Refuse a possible empty world at compile

The compiler checks whether any ending can finish the last agent. It does not try to prove when.

## Open assumptions

None of these is decided. Each row states what this change assumes until the project owner settles it. If an assumption is wrong, change its row before the work starts.

| Question | Assumed here | What it settles |
| --- | --- | --- |
| What is the departure field called? | `on_finish: leaves` | A name only |
| What happens to a carried item? | The item group must say, with no default | Whether an item may be dropped at the agent's last place, removed or held by the world |

## Risks / Trade-offs

- [A learner sees shorter histories for early leavers] → Measures report results per agent and per world, and never average them without saying so.
- [Sequence replay crosses a departure] → Sequences are cut at the terminal, as they are at an episode end today.
