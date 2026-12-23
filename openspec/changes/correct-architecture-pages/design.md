# Design

## Context

The pages already say how to read them, and every relative link resolves. The faults are in what the sentences claim. HLD, `functions.md` and `movement.md` are right, and most corrections can link to them.

## Goals / Non-Goals

**Goals:** Each page agrees with the code and with the other pages.

**Non-Goals:** New design, and any change to a decision beyond recording what was built.

## Decisions

### Cite symbols

COMPILER and STRATA cite about 50 line numbers at two old commits. A symbol name survives an edit, and the newer passages already use them.

### No spec change

The behaviour described is already in main specs, so this change sets `skip_specs`.

## Decided

These were decided on 23 December 2026.

| Question | Decision | What follows |
| --- | --- | --- |
| Is wall visibility a level setting? | Yes. Keep it per level and correct the page | `structure_disclosure` follows q62, as vision does, and q29 gains a note that says so |

## Risks / Trade-offs

- [A corrected page goes stale again] → Prefer one sentence and a link over a restatement.
