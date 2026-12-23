## ADDED Requirements

### Requirement: An ending names who it finishes

Each ending SHALL declare whether it finishes one agent or the whole world, and reports SHALL name the ending and the agent or world it finished.

#### Scenario: Saved up and closing time

- **GIVEN** `saved_up` finishes an agent and `closing_time` finishes the world
- **WHEN** the first worker saves 100 at tick 20 and closing time falls at tick 30
- **THEN** the report names `saved_up` for the first worker and `closing_time` for the second
