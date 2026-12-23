## Purpose

Let an author put several agents in one world with a count, and keep each agent's experience its own.

## ADDED Requirements

### Requirement: Population is a count

An author SHALL declare how many places an agent group reserves and how many are active at the start. Changing only the active count SHALL need no other edit to rules, brain or world.

#### Scenario: One worker, then two

- **GIVEN** the Schoolyard pack with two reserved places and one active worker
- **WHEN** the author changes the active count to 2 and recompiles
- **THEN** each world holds two workers with their own health, money and tiredness
- **AND** no other line of the pack changes

#### Scenario: More active than reserved

- **WHEN** the active count exceeds the capacity
- **THEN** compilation refuses it and names both numbers

### Requirement: Each agent has its own experience

Hamlet SHALL give each active agent its own observation, legal choices, memory, action and reward, and SHALL store each example under its world and agent.

#### Scenario: Two routes to one job

- **WHEN** one worker reaches the job and works while the other walks
- **THEN** only the first worker's money rises and only its drive pays for it
- **AND** replay holds one example for each worker on that tick

#### Scenario: Same place, separate draws

- **WHEN** both workers explore on one tick
- **THEN** their exploration draws come from separate sequences

### Requirement: Worlds stay independent

A change to one world's agents SHALL NOT change the state, legal choices or world draws of another world whose actions are held fixed.

#### Scenario: A neighbour with a second worker

- **GIVEN** two worlds with fixed action sequences
- **WHEN** a different action is given to a worker in the first world
- **THEN** the second world's state and draws are bitwise unchanged

### Requirement: An empty place does nothing

A reserved place with no agent SHALL take no action, consume no draw, receive no reward and add no training example.

#### Scenario: Spare capacity

- **GIVEN** one active worker
- **WHEN** capacity rises from 1 to 2 with the active count fixed
- **THEN** the worker's trajectory under fixed actions is unchanged
- **AND** work and memory reports count one active agent and two reserved places

### Requirement: World readings cover every active agent

A reduction or measure over a world's agents SHALL include every active agent of that world and no other.

#### Scenario: Average health

- **GIVEN** two active workers with health 0.4 and 0.8
- **WHEN** a world rule reads the mean health of its agents
- **THEN** it reads 0.6

### Requirement: Location can be read and not set

Hamlet SHALL let expressions read an agent's location as a read-only value of that agent, on a stratum that has places.

#### Scenario: A toll for the far side

- **WHEN** a rule charges a worker whose first coordinate is above 3
- **THEN** it charges only the workers who stand there
- **AND** a rule that writes the location is refused at compile

### Requirement: Each agent is paid for its own state unless told otherwise

An agent's reward SHALL read its own state. A term SHALL include other agents only through a declared reduction, and inspection SHALL mark such a term.

#### Scenario: A team bonus

- **GIVEN** a term that pays 0.1 for each delivery by any worker, and a term that pays 1 for the worker's own
- **WHEN** one of two workers delivers once
- **THEN** that worker is paid 1.1 and the other 0.1

### Requirement: One shared network is declared

A level's brain SHALL declare `per_agent`. Hamlet SHALL accept `shared` and SHALL refuse `separate` as not built.

#### Scenario: A separate network each

- **WHEN** an author writes `per_agent: separate`
- **THEN** compilation refuses it at that field and says which value works today

### Requirement: An unsettled contest is refused

Hamlet SHALL refuse a pack in which two active agents could take the same unit on one tick, until the pack can declare how that contest settles.

#### Scenario: A claim on a shared slot

- **GIVEN** two active workers and a custom action bound to the job that claims a slot
- **WHEN** the author compiles
- **THEN** the refusal names the claim and the two possible claimants
- **AND** it never falls back to the order in which agents are stored
