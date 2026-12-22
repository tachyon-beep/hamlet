# interaction-resolution Specification

## Purpose

Give rules, learners and authorised reports a common account of the action, its target and the time at which it took effect.

## Requirements

### Requirement: Exact decision time
Hamlet SHALL keep the identity of every supported tick exact in VFS, availability, action masks, execution and recorded decisions. A periodic calculation SHALL use the period declared for that calculation. Ordinary tick arithmetic and elapsed work SHALL remain available without a level calendar.

#### Scenario: A clock crosses the single-precision boundary
- **WHEN** a two-tick day opens an offer only in the interval [1, 2)
- **THEN** ticks 16,777,215 and 16,777,217 allow interaction and ticks 16,777,216 and 16,777,218 exclude it
- **AND** the predicate, selected action and replay retain the same tick and availability

#### Scenario: A window crosses midnight
- **WHEN** a seven-tick day opens from 5 inclusive to 1 exclusive
- **THEN** the offer is open on ticks 0, 5, 6 and 7 and closed on ticks 1 through 4 and 8
- **AND** a use of `time_in_window` without its required level period fails at its declaration

### Requirement: Deterministic target resolution
For the existing `INTERACT` action, Hamlet SHALL resolve one interaction by the declared target priority using availability at selection and requirements at resolution. It SHALL identify which offer actually fired for each world, actor and tick, subject to each reader’s permissions.

#### Scenario: Two open offers
- **WHEN** Job and Bed are open, in reach and eligible, with Job first
- **THEN** INTERACT selects Job alone and the action effects, interaction facts, rewards and authorised record identify Job
- **AND** reversing the authored priority selects Bed while a file rename preserves priority

#### Scenario: An open offer fails its requirements
- **WHEN** Job is first but fails its resolution condition
- **THEN** an eligible Bed can fire without Job’s effects
- **AND** if neither qualifies the record distinguishes the attempted action from a successful interaction and neither receives credit

### Requirement: Elapsed commitments
Authors SHALL be able to define elapsed work in ticks independently of a repeating calendar. VFS rules SHALL distinguish continuing, interrupted, completed and restarted work on the actual target.

#### Scenario: A shift starts again
- **GIVEN** a worker starts with 20, deposits 2 at each start, pays 1 per tick, recovers the deposit on interruption and earns 10 at completion
- **WHEN** the worker works twice, leaves, returns, works three times and leaves again without a calendar
- **THEN** the balances are 17, 16, 18, 18, 15, 14, 23 and 23
- **AND** the first interruption clears progress and the completed shift pays once without an interruption refund

#### Scenario: The author removes the refund
- **WHEN** the author removes only the refund rule from that experiment
- **THEN** the interruption still clears progress and no implicit payment replaces the removed rule
