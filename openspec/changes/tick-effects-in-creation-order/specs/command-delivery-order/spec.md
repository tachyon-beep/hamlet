## ADDED Requirements

### Requirement: Effects tick in creation order

Hamlet SHALL tick the effects on one target from oldest to newest. A renewal or merge SHALL keep the effect's place. A replacement SHALL take a new place. One made while effects are ticking SHALL first tick on the following turn.

#### Scenario: Two effects that do not commute

- **GIVEN** a value of 0, an older effect that adds 10 and a newer one that applies (x + 1) × 2
- **WHEN** one tick completes
- **THEN** the value is 22

#### Scenario: An effect that ends another

- **WHEN** the older effect interrupts the newer one during its tick
- **THEN** the newer effect does not tick on that turn

#### Scenario: A renewal

- **WHEN** the older effect is renewed
- **THEN** it still ticks first on the next turn

### Requirement: Scopes tick in a stated order

Hamlet SHALL tick global effects first, then those on agents, items and affordances.

#### Scenario: A world effect and a worker's effect

- **WHEN** both write the same global value on one tick
- **THEN** the worker's effect reads the value that the world effect wrote
