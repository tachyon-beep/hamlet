## ADDED Requirements

### Requirement: Effects tick in creation order

Within each scope, Hamlet SHALL tick a world's effects from oldest to newest, whether they share a target or not. A renewal or merge SHALL keep the effect's place. A replacement SHALL take a new place. One made while effects are ticking SHALL first tick on the following turn.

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

#### Scenario: A renewal

- **WHEN** the older effect is renewed
- **THEN** it still ticks first on the next turn

### Requirement: Scopes tick in a stated order

Hamlet SHALL tick global effects first, then those on agents, items and affordances.

#### Scenario: A world effect and a worker's effect

- **WHEN** both write the same global value on one tick
- **THEN** the worker's effect reads the value that the world effect wrote
