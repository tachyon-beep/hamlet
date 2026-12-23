# Design

## Context

[`inspect`](../../../src/townlet/universe/inspection.py) passes the effect and level expressions to the reader search. Rewards, curiosity and movement are compiled elsewhere and record their own reads. [q55](../../../docs/architecture/DECISIONS.md#q55) allows a scheduled weight only with a ramp and rescoring, which are not built.

## Goals / Non-Goals

**Goals:** The author learns the consequence before training.

**Non-Goals:** Ramps, rescoring and scheduled weights, which stay in A49.

## Decisions

### Warn about a payment, do not refuse

A reward can read a lesson for good reasons, such as a goal that exists only there. The [diagnostics amendment](../../../docs/architecture/DECISIONS.md#later-amendments) prefers a warning for a valid experiment. Record in q55 that this route has no ramp or rescoring.

### Check conditions over a small table

A condition reads five integers or sums with known limits. Evaluate it over the reachable counts, and stay silent when the check cannot decide.

## Decided

These were decided on 23 December 2026, and the second and third questions on 24 December 2026.

| Question | Decision | What follows |
| --- | --- | --- |
| May a lesson change what a reward is worth? | Yes, with a warning to the author | This is looser than [q55](../../../docs/architecture/DECISIONS.md#q55), which allows a change only as a ramp with old payments rescored |
| May a lesson change curiosity weights and movement? | Yes, with the same warning | No extra refusal is needed |
| Do the ramp and rescoring in q55 still bind a declared schedule? | Yes, once declared schedules are built | This is the part of q55 that stays |

## Risks / Trade-offs

- [The reachability check calls a working transition impossible] → Warn only when every reachable count is covered, and test the boundaries of the window.
