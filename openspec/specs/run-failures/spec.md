# run-failures Specification

## Purpose

Help an operator find the exact decision that failed without treating unfinished work as training data or a valid result.

## Requirements

### Requirement: Attribute a failed calculation
Hamlet SHALL halt on a live invalid calculation and identify the experiment, level, world, actor, episode, tick, phase, original source, expression, failing operation, relevant values and call stack. It SHALL identify the last safe save or explicitly report its absence.

#### Scenario: Transaction 63
- **GIVEN** a persistent transaction counter and a reward term `1.0 / (63.0 - position_in_stream)`
- **WHEN** the second 32-transaction episode advances the counter from 62 to 63
- **THEN** the operator sees the reward term, source location, counter value 63, denominator zero, actual world and decision context, and the original error and stack
- **AND** the diagnostic identifies the safe checkpoint after 32 transactions when saves occur every episode

#### Scenario: The fault uses a sampled operand
- **WHEN** a failing expression used a seeded sample
- **THEN** diagnostics show the value actually read without drawing again
- **AND** private diagnostic inputs remain outside policy observations and unauthorised reports

### Requirement: No invented escape action
Hamlet SHALL halt when a live choice is required and no legal action exists. It SHALL explain the exclusions and relevant state before drawing a policy choice or executing a substitute.

#### Scenario: The last action becomes unavailable
- **WHEN** a live worker loses its last permitted action
- **THEN** the operator sees the affected world, actor, tick, legal mask, active exclusion rules, source locations, state and stack
- **AND** no fabricated WAIT, retry or hidden fallback enters experience

#### Scenario: No further choice is due
- **WHEN** a world ends on this tick and its next mask is empty
- **THEN** the completed terminal remains valid

### Requirement: Failed work stays outside valid history
A failure SHALL preserve existing safe run data. Neither the failed transition nor an uncommitted failed batch SHALL contribute to valid replay, learning progress, published saves, outcome scores or recordings.

#### Scenario: Resume after a failed batch
- **WHEN** transaction 63 fails after one committed 32-transaction batch
- **THEN** the operator can distinguish the failed attempt from the accepted save and the committed history still ends at 32
- **AND** resuming the unchanged experiment repeats the same fault from the same retained state

#### Scenario: No accepted save exists
- **WHEN** an error precedes the first safe publication
- **THEN** the operator receives a failed status with no claimed recovery point and no valid experience from the failed attempt

### Requirement: Every failure names its recovery point

Hamlet SHALL attach the run, level, batch and last safe save, or the absence of one, to every error that stops training.

#### Scenario: A work limit is exhausted

- **GIVEN** a run with one accepted save
- **WHEN** a command chain exceeds its declared work limit
- **THEN** the error names the world, tick, chain and limit
- **AND** it also names the save that a resume would use

### Requirement: A recording failure is identified

When recording stops training, Hamlet SHALL say that recording failed, name the cause and the setting involved, and name the last safe save.

#### Scenario: The queue is full

- **WHEN** the recorder cannot accept another frame
- **THEN** the error names `max_queue_size`, its value and the episode, and the run stops at its last accepted batch
