# Spec Delta

## Purpose

Separate deciding when delayed work is due from running it, so the result does not depend on declaration order or sibling writes.

## ADDED Requirements

### Requirement: A delay's length is fixed on enqueue

Hamlet SHALL evaluate a delay's tick expression when the work is enqueued. The delayed body SHALL run separately at delivery with its own read context, even for a zero delay.

#### Scenario: A sibling changes the delay input

- **GIVEN** a `parallel` group in which one branch sets d to 5 and another schedules work after d ticks, with d at 2 on entry
- **WHEN** the group runs in either branch order
- **THEN** the work is due 2 ticks later in both cases

### Requirement: Delivery follows due tick and enqueue order

Hamlet SHALL deliver live work in order of due tick and then enqueue order. New zero-delay work SHALL follow siblings that are already ready. Work whose owner was cancelled before delivery SHALL be skipped. The existing phase order around movement and effects SHALL be preserved.

#### Scenario: Immediate and zero-delay assignments

- **GIVEN** a program that schedules x ← 2 with a zero delay and then assigns x ← 1 immediately
- **WHEN** the tick completes
- **THEN** x is 2 whichever command was declared first

#### Scenario: Two assignments due together

- **WHEN** two live assignments to x fall due on the same tick
- **THEN** they run in the order they were enqueued

#### Scenario: A cancelled owner

- **GIVEN** work scheduled for an effect that is interrupted before the work falls due
- **WHEN** the due tick arrives
- **THEN** the work is skipped and still charged against the tick's work limit

### Requirement: Saves preserve pending order

Hamlet SHALL preserve the due tick, enqueue order, cancellation and intended owner of pending work across supported saves. Reuse of a row SHALL NOT redirect pending work to a new occupant.

#### Scenario: Resume with work in the queue

- **GIVEN** three pending jobs, one of them cancelled, at a supported save boundary
- **WHEN** the run resumes from that save
- **THEN** the remaining jobs run in the same order and on the same ticks as in the uninterrupted run
