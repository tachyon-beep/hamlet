# command-delivery-order Specification

## Purpose

Separate deciding when delayed work is due from running it, so the result does not depend on declaration order or sibling writes.

## Requirements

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

### Requirement: Saves and copies treat pending work consistently

A checkpoint SHALL be written only between episodes, where the episode reset discards pending work. A resumed run SHALL deliver the same jobs on the same ticks as the uninterrupted run. An in-memory copy of a running world SHALL preserve the due tick, enqueue order, cancellation and intended owner of its pending work. Reuse of a row SHALL NOT redirect pending work to a new occupant.

#### Scenario: Resume after an episode that ended with work in the queue

- **GIVEN** an episode that ends with three pending jobs, one of them cancelled
- **WHEN** the run resumes from the checkpoint written after that episode
- **THEN** none of those jobs is delivered or charged and the next episode matches the uninterrupted run on every due tick, delivery and weight

#### Scenario: Copy a world with work in the queue

- **GIVEN** three pending jobs, one of them cancelled, in a running world that `check` copies
- **WHEN** the original and the copy advance
- **THEN** both run the remaining jobs in the same order, on the same ticks and for the same charge

### Requirement: Effects tick in creation order

Within each scope, Hamlet SHALL tick a world's effects from oldest to newest, whether they share a target or not. A renewal or merge SHALL keep the effect's place. A replacement SHALL take a new place. One made while its own scope is ticking SHALL first tick on the following turn. One made for a scope still to come SHALL tick on the same turn.

#### Scenario: Two effects that do not commute

- **GIVEN** a value of 0, an older effect that adds 10 and a newer one that applies (x + 1) × 2
- **WHEN** one tick completes
- **THEN** the value is 22

#### Scenario: Two targets in one world

- **GIVEN** an effect on one item that ended, then an older effect on a second item and a newer one on the first
- **WHEN** both write the same global value on one tick
- **THEN** the newer effect reads the value that the older one wrote
- **AND** the effect that ended earlier gives the first item no priority

#### Scenario: An effect that ends another

- **WHEN** the older effect interrupts the newer one during its tick
- **THEN** the newer effect does not tick on that turn

#### Scenario: An effect that starts another

- **WHEN** an agent effect starts an effect on an agent and another on an item during its tick
- **THEN** the item effect ticks on that turn
- **AND** the new agent effect first ticks on the next turn

#### Scenario: A renewal

- **WHEN** the older effect is renewed
- **THEN** it still ticks first on the next turn

### Requirement: Scopes tick in a stated order

Hamlet SHALL tick global effects first, then those on agents, items and affordances.

#### Scenario: A world effect and a worker's effect

- **WHEN** both write the same global value on one tick
- **THEN** the worker's effect reads the value that the world effect wrote
