# Design

## Context

Claims write a slot and return no result ([VFS §6.4](../../../docs/architecture/VFS.md#64-occupancy-claims)). The [typed place composition](../../specs/typed-place-allocation/spec.md) records one result per request, for one agent, and later writes and rewards read it. [Bounded allocation](../../../docs/architecture/DECISIONS.md#independent-branches-and-bounded-allocation) already leaves the policy to the author. What is missing is choosing between simultaneous requesters. [`action_executor.py`](../../../src/townlet/environment/action_executor.py) resolves requests in row order, and the [phase schedule](../../../src/townlet/vfs/transition_schedule.py) runs interaction effects and item commands before claims.

## Goals / Non-Goals

**Goals:** One general operation. The author keeps stock, wages, queues, eligibility and priorities.

**Non-Goals:** Negotiation between agents, auctions with bids, several units for one requester and offers that pass to a second target.

## Decisions

### Add selection alone

A settlement names the requests, a VFS score for each and a tie-break, and gives each requester a result. A plain lottery is a constant score. Stock, payment, slots and objects stay ordinary writes that read the result, as the typed place example already does. [Schoolyard](../../../docs/design/schoolyard.md#can-the-proposed-operations-express-it-efficiently) says to isolate selection if only that is missing.

### Claims and pickups use it

A claim or pickup that several agents can attempt names a settlement. Claims alone cannot carry this, because they return no result and cannot target items.

### Three points in a step

Gather eligible requests after moves resolve, settle, then run the effects of attempts and of successes. Item, interaction and custom effects that depend on a result move after the settlement. Eligibility is tested on the state at resolution, as interactions are today.

### Ties need a rule

The pack must name `random` or state that ties cannot happen. A tie with no rule stops the step and names the requesters.

## Open assumptions

None of these is decided. Each row states what this change assumes until the project owner settles it. If an assumption is wrong, change its row before the work starts.

| Question | Assumed here | What it settles |
| --- | --- | --- |
| Add selection alone, or extend claims? | Add selection alone | [Schoolyard](../../../docs/design/schoolyard.md#can-the-proposed-operations-express-it-efficiently) says that no new primitive has been chosen |
| Must a tie-break be declared even when a score decides? | Yes | Whether an unexpected tie is a compile matter or a run failure |

## Risks / Trade-offs

- [The winner's delivery then fails] → The author chooses. Exclude full destinations before the contest, or release the unit in a later effect. The reference page shows both.
- [Cost with many requesters] → Group requests by target and select once. Work grows with the number of requests, not with pairs.
