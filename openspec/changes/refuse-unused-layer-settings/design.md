# Design

## Context

[`_hidden_layers`](../../../src/townlet/agent/networks.py) builds nothing for an empty list. [Inspection](../../../src/townlet/universe/inspection.py) already labels the head's three settings `identity_only`, and does not mention the encoder.

## Goals / Non-Goals

**Goals:** One spelling for one network.

**Non-Goals:** The dueling head, whose contract [COMPILER §12.2](../../../docs/architecture/COMPILER.md) keeps separate.

## Decisions

### Split the schema by shape

A stack is either empty or a list with its three settings. The schema then refuses the wrong form, with no special case in the compiler.

## Decided

These were decided on 23 December 2026.

| Question | Decision | What follows |
| --- | --- | --- |
| Does the rule cover the encoder too? | Yes. Refuse unused layer settings there as well as on the `q` head | Decision 6 is widened |

## Open assumptions

None of these is decided. Each row states what this change assumes until the project owner settles it. If an assumption is wrong, change its row before the work starts.

| Question | Assumed here | What it settles |
| --- | --- | --- |
| And dueling streams? | No | COMPILER §12.2 asks to keep that contract separate |

## Risks / Trade-offs

- [Every brain hash moves] → Land it with another breaking change, so that saves are invalidated once.
