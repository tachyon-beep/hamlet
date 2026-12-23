## Purpose

Let several agents ask for the same limited thing at once, and make who gets it the author's rule.

## ADDED Requirements

### Requirement: A contest is settled once by the author's rule

For simultaneous eligible requests, Hamlet SHALL apply the declared settlement once per world and tick before any effect that depends on its result.

#### Scenario: Two workers and one shift

- **GIVEN** two eligible workers with 5 each, one unit of stock and a wage of 10 for a delivered shift
- **WHEN** both ask on the same tick and the seeded tie-break picks the second
- **THEN** stock falls to 0, the second worker has 15 and the first has 5

#### Scenario: One worker asks

- **WHEN** only one eligible worker asks
- **THEN** it succeeds and no tie-break draw is consumed

### Requirement: Trying and winning are separate facts

Hamlet SHALL let rules charge or reward an attempt separately from a success.

#### Scenario: A fee for trying

- **GIVEN** the same contest with a charge of 1 for each attempt
- **WHEN** the second worker wins
- **THEN** the balances are 4 and 14

#### Scenario: A fee for delivery

- **GIVEN** the same contest with a charge of 1 for each completed delivery
- **WHEN** the second worker wins
- **THEN** the balances are 5 and 14

### Requirement: The tie-break is seeded and recorded

Hamlet SHALL draw a declared random tie-break from the contest's own sequence, and SHALL record the eligible requests, the draw and each result.

#### Scenario: The same seed again

- **WHEN** the run is repeated, or resumed from before the contest
- **THEN** the same worker wins and the record is identical

#### Scenario: Storage order changes

- **WHEN** the two workers are stored in the other order with their identities unchanged
- **THEN** the same worker wins

### Requirement: A result reaches only its readers

Each request's result SHALL follow the declared access rules. A refused agent SHALL learn that it was refused and no more, unless the pack exposes more.

#### Scenario: What the loser knows

- **WHEN** the first worker is refused
- **THEN** its observation can carry its own refusal
- **AND** it carries neither the winner nor the number of requests

### Requirement: Taking one object is a contest

Hamlet SHALL settle simultaneous attempts to take one object by the declared rule. Exactly one agent SHALL receive the object.

#### Scenario: One lunchbox, two hands

- **WHEN** two eligible workers pick up the same lunchbox on one tick
- **THEN** one of them owns it and the other is refused
- **AND** commands that follow a successful pickup run for the owner alone

### Requirement: Other worlds are unaffected

A contest in one world SHALL NOT change the stock, results or draws of another.

#### Scenario: A second yard

- **WHEN** a contest is added to the first of two worlds
- **THEN** the second world's trajectory under fixed actions is unchanged
