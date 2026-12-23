## Purpose

Let an author place agents and offers on a single line of cells without a spare dimension.

## ADDED Requirements

### Requirement: A line is a grid with one axis

An author SHALL be able to declare a grid with one axis. Movement, edges, walls, zones, distance, reach, vision and placement SHALL follow the rules of other grids.

#### Scenario: Walk to work

- **GIVEN** a clamped line of 5 cells with the worker at 0 and the job at 4
- **WHEN** the worker chooses RIGHT four times
- **THEN** it stands on the job and can interact
- **AND** a fifth RIGHT leaves it there

#### Scenario: A wrapped line

- **GIVEN** the same line with wrapped edges
- **WHEN** the worker at 0 chooses LEFT
- **THEN** it stands at 4

#### Scenario: A wall

- **GIVEN** cell 2 is blocked
- **WHEN** the worker at 1 chooses RIGHT
- **THEN** it stays at 1

### Requirement: A line has no spare parts

A line SHALL offer only moves along its axis and SHALL publish one coordinate. A setting that needs a second axis SHALL be refused.

#### Scenario: What the worker can do

- **WHEN** the author inspects the level
- **THEN** the movement actions are LEFT and RIGHT and the position has one coordinate

#### Scenario: Diagonals

- **WHEN** the line enables diagonal moves
- **THEN** compilation refuses that setting and says why

### Requirement: A line matches a one-row grid

Under equivalent moves, a line SHALL give the same positions, distances and reach as a grid one cell high.

#### Scenario: The same course twice

- **GIVEN** a line of 5 cells and a 5 × 1 grid with matching offers
- **WHEN** the worker makes the same moves in both
- **THEN** it reaches the same places on the same ticks
