# movement-resolution Specification

## Purpose

Let Strata turn any requested vector into a legal position, so that a longer or fractional request can never pass through a wall or change silently.

## Requirements

### Requirement: Only Strata changes a position

An authored function SHALL be able to request a move and SHALL have no way to assign a position. Every request SHALL be resolved against the declared edges, walls and topology.

#### Scenario: A request to leave the grid

- **WHEN** a function returns a vector that points past a clamped edge
- **THEN** the agent stops at the edge

### Requirement: Long moves stop before a wall

On a grid, a move of more than one cell SHALL follow a path of single steps allowed by the declared topology and SHALL end in the last free cell before the first wall on that path. A move of one cell SHALL resolve as it did before this change.

#### Scenario: A thin wall

- **GIVEN** an agent at row 1, a wall across row 2 and free cells below it
- **WHEN** a function returns a move of three rows down
- **THEN** the agent stays at row 1

#### Scenario: A gap before the wall

- **GIVEN** the same column with the wall across row 4
- **WHEN** a function returns a move of five rows down from row 1
- **THEN** the agent stops at row 3

#### Scenario: No squeezing between corners

- **GIVEN** a grid with `diagonals: false` whose two free regions touch only at a corner
- **WHEN** a function returns (1, 1) from the cell at that corner
- **THEN** the agent does not cross into the other region

#### Scenario: Through a wrap seam

- **GIVEN** a wrap axis of eight cells with a wall at cell 1
- **WHEN** an agent at cell 6 is given a move of five cells forward
- **THEN** it crosses the seam and stops at cell 0

### Requirement: Grid moves are whole cells

On a grid, Hamlet SHALL accept a returned vector whose elements are whole numbers in either numeric type and SHALL refuse any other element with an error that names the function, world, tick and value. Hamlet SHALL NOT round on the author's behalf.

#### Scenario: Seven tenths of a cell

- **WHEN** a function returns (0.7, 0) on a grid
- **THEN** the step fails with the function, world, tick and value, and publishes nothing

#### Scenario: Keeping the remainder

- **GIVEN** a function that adds a stored remainder, returns the rounded total and stores what is left
- **WHEN** it is asked for 0.25 cells right on each of four ticks
- **THEN** the agent has moved exactly one cell right after the fourth tick

#### Scenario: An impossible vector

- **WHEN** a function returns a value that is not finite in a live world
- **THEN** the step fails with the same located error on every spatial stratum

### Requirement: Strata reports the move it made

Strata SHALL report the travelled vector in the unit of the command's vector, after edges and walls. On a wrap axis it SHALL count the distance covered, including whole laps. On a bounce axis it SHALL give the net change in position.

#### Scenario: A whole lap

- **WHEN** an agent on a wrap axis of five cells is moved five cells
- **THEN** its position is unchanged, the travelled vector reads 5 on that axis and the velocity reading is zero

#### Scenario: Clamped short

- **WHEN** an agent one cell from a clamped edge is moved four cells towards it
- **THEN** the travelled vector reads 1 on that axis
