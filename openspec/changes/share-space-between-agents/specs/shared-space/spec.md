## Purpose

Let an author decide whether agents can share, block or pass, and make each outcome predictable.

## ADDED Requirements

### Requirement: Occupancy is declared

The stratum SHALL declare how many blocking members a cell can hold, and each agent, item and affordance group SHALL declare whether its members block.

#### Scenario: Room for one

- **GIVEN** cells that hold one blocking member and workers that block
- **WHEN** a worker moves toward a cell where another stands still
- **THEN** it stays where it is and its move is recorded as blocked

#### Scenario: Workers who do not block

- **WHEN** the group declares that its members do not block
- **THEN** both workers can stand in one cell

### Requirement: A contested move has a declared result

When more agents enter a cell than it can hold, Hamlet SHALL settle the entries by the declared contest rule. An agent that loses SHALL keep its place.

#### Scenario: Two workers, one empty cell

- **WHEN** both step into the same empty cell on one tick
- **THEN** one enters, the other stays, and the draw is recorded

#### Scenario: A swap

- **WHEN** two adjacent blocking workers move into each other's cells
- **THEN** both stay where they are

#### Scenario: A line moves on

- **WHEN** one worker leaves a cell as another enters it
- **THEN** both moves succeed

### Requirement: Spawning respects separation

Hamlet SHALL place each group at its declared separation, and SHALL refuse at compile a population that the space cannot always hold.

#### Scenario: Too many workers

- **WHEN** four blocking workers must start at least 3 apart on a 3 × 3 grid
- **THEN** compilation refuses the group and names the separation, the count and the space

### Requirement: A group can take part without a place

An agent group in a world with space SHALL declare either a placement or that it has no place. An agent without a place SHALL have no location, distance, reach or occupied cell.

#### Scenario: A dispatcher in the yard

- **GIVEN** a yard with workers who move and a dispatcher who has no place
- **WHEN** the dispatcher acts
- **THEN** it can use only actions that need no reach
- **AND** it blocks nobody and no origin is invented for it

#### Scenario: Neither is declared

- **WHEN** the group states no placement and no opt-out
- **THEN** compilation refuses the group and names both choices

### Requirement: A world without space is unaffected

An aspatial level SHALL need no occupancy setting and SHALL settle no contest over place.

#### Scenario: Two traders without a map

- **WHEN** two agents act in an aspatial world
- **THEN** no move, block or separation is reported
