# Design

## Context

[`reward_identity`](../../../src/townlet/training/reward_identity.py) hashes `learner.intrinsic` with the drive and the reward transform, and every head carries that hash. Evaluation reports use the same function and should keep it.

## Goals / Non-Goals

**Goals:** A curiosity setting never decides whether a policy can move.

**Non-Goals:** Transferring curiosity state, and reusing features under a new reward, which is a later item.

## Decisions

### Report it, because the scores do carry it

A donor's Q-values include the novelty it was paid. That is a reason to tell the operator, as the spec already does for a changed discount, and not a mismatch in meaning.

### Keep the discount and day length as they are

The check covers the discount only when the drive pays a potential, and the day length only when a payout calls `time_in_window`. A drive that pays by the hour means something else when the day changes, so it still refuses. Otherwise the report lists the difference under timing or learning, as today. One case needs care. Today the day length also counts when only the curiosity weight reads it. That is a curiosity difference, so it is reported and does not refuse.

### Leave resume alone

Curiosity stays part of the run's identity, as q59 also says.

## Decided

These were decided on 23 December 2026.

| Question | Decision | What follows |
| --- | --- | --- |
| Should a curiosity change block a transfer? | No. Allow it and report the difference | q59's reason stands, and BAC §2.10 is corrected |

## Open assumptions

None of these is decided. Each row states what this change assumes until the project owner settles it. If an assumption is wrong, change its row before the work starts.

| Question | Assumed here | What it settles |
| --- | --- | --- |
| Does a changed day length still refuse a transfer when the drive reads it? | Yes, as today | A drive that calls `time_in_window` pays for different ticks when the day changes |
| And when only the curiosity weight reads it? | No. Report it | It follows the decision on curiosity, but the day length itself was not part of that decision |

## Risks / Trade-offs

- [Inflated scores mislead the recipient at first] → The report says so, and `fresh` head settings remain available through the partial policy.
