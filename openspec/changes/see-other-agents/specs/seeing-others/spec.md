## Purpose

Make what agents know about each other the author's decision, down to whether they know that anyone is there.

## ADDED Requirements

### Requirement: Others are seen only by declaration

An agent SHALL observe another agent's state only where that member is exposed to it and the observer's vision covers the other agent.

#### Scenario: Wages are private

- **GIVEN** `tiredness` is exposed to others and `money` is not
- **WHEN** two workers stand side by side
- **THEN** each sees the other's tiredness and neither sees the other's money

#### Scenario: Out of sight

- **GIVEN** a vision radius of 2
- **WHEN** the other worker is 3 cells away
- **THEN** the observer's inputs and legal choices are the same as if the other worker were elsewhere out of sight

### Requirement: Presence is information

Hamlet SHALL let an agent learn that another agent exists, or has left, only where the group's presence is exposed.

#### Scenario: Nobody is announced

- **GIVEN** a group whose presence is not exposed to others
- **WHEN** the second worker leaves
- **THEN** no input of the first worker changes because of it
- **AND** inspection says which effects of the other worker can still be noticed

### Requirement: A rule can summarise a group

Authors SHALL be able to reduce a member over a named group in the same world, with a filter and a required value for when nobody qualifies.

#### Scenario: Average health of the living

- **GIVEN** workers with health 0.4, 0.8 and 0
- **WHEN** a rule takes the mean over workers whose health is above 0
- **THEN** the result is 0.6

#### Scenario: Nobody left

- **WHEN** no worker qualifies and the empty value is 0
- **THEN** the result is 0 and no error is raised

### Requirement: An agent can be told apart from itself

An expression on an agent SHALL be able to refer to that agent, so that a filter can leave it out.

#### Scenario: Nearest colleague

- **WHEN** a worker's rule counts workers within 1 cell other than itself
- **THEN** a worker alone in the area counts 0

### Requirement: Storage order carries nothing

Reordering the other agents an observer sees SHALL NOT change a token-set brain's scores, and no row SHALL carry the storage place as a feature.

#### Scenario: Two colleagues change places in storage

- **WHEN** the same two colleagues are stored in the other order
- **THEN** the observer's Q-values are unchanged within the declared numerical tolerance
