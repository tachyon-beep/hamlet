## ADDED Requirements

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
