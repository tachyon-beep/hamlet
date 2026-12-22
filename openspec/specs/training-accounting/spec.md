# training-accounting Specification

## Purpose

Show an operator how much training a particular save represents, including work that was requested, attempted, discarded or never possible.

## Requirements

### Requirement: Training feasibility
Hamlet SHALL reject a declared training objective that available facts prove cannot make an update. It SHALL identify the limiting declarations, warn about shorter launch limits and preserve intentional evaluation of fresh policies.

#### Scenario: An early ending precludes learning
- **WHEN** one world has one episode, a cap of 500, replay minimum 500 and an update every four ticks, and a predicate guaranteed by bounds ends the episode on tick one
- **THEN** compilation explains why only one transition is possible and identifies the predicate and learning constraints
- **AND** an observed early ending alone cannot establish this guarantee

#### Scenario: A fresh policy is intentional
- **WHEN** the operator explicitly evaluates a policy without training
- **THEN** the result identifies its starting state and zero updates without claiming training occurred or inventing a failed objective

### Requirement: One account of actual work
The runner, launchers and reports SHALL agree on the stop reason and retained work. They SHALL distinguish live transitions, vector ticks, completed batches, learner updates and predictor work, with effective limits, unused budget and separate attempted and retained counts.

#### Scenario: A whole tick must fit
- **GIVEN** four live worlds, one 32-tick launch, replay minimum and batch size eight and one update opportunity per four vector ticks
- **WHEN** the operator requests live transition budgets of 1, 5 and 128
- **THEN** the runs use 0, 4 and 128 transitions, leaving 1, 1 and 0 unused
- **AND** they retain 0, 1 and 32 vector ticks and 0, 0 and 8 learner updates respectively
- **AND** all launch paths distinguish no fitting step, experience without an update and actual updates

#### Scenario: A shorter launch ends before learning
- **WHEN** a launch ends before the declared training horizon with no optimiser update
- **THEN** the run explains the cause and records how much replay is available
- **AND** an unexpected zero-update result at the full training horizon remains a diagnosed failure

### Requirement: Account for the actual recovery boundary
Hamlet SHALL bind retained work to the verified save and distinguish launch increments from cumulative work. An ordinary interruption SHALL resume from the accepted episode boundary, preserving the learner, replay, draw streams and next decisions.

#### Scenario: Shutdown and a budget cut differ
- **GIVEN** one world, three 32-transaction episodes, a save each episode and an update every four ticks from tick four
- **WHEN** shutdown occurs after transaction 62
- **THEN** 62 attempted transitions and 15 attempted updates are distinguishable from 32 retained transitions and 8 retained updates
- **AND** exact resume reaches the same final state as 96 uninterrupted transitions and 24 updates
- **AND** a deliberate budget of 62 retains 62 transitions and 15 updates and identifies the cut without scoring the unfinished world

#### Scenario: Some worlds finish early
- **WHEN** 31 worlds finish on tick one and one finishes on tick 32
- **THEN** the run records 63 live decisions and 32 vector ticks regardless of physical batch size
- **AND** inactive worlds contribute no replacement decisions, updates or draws of their own
