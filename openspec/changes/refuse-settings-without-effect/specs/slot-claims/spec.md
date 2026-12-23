## ADDED Requirements

### Requirement: An empty numeric slot is below zero

Hamlet SHALL treat a numeric slot as empty only while its value is below zero, and SHALL warn when a claim's target can never hold such a value.

#### Scenario: Slots that start at zero

- **GIVEN** a two-slot numeric member that starts at `[0, 0]` and that nothing sets below zero
- **WHEN** an action claims a slot
- **THEN** compilation warns that every slot counts as taken and suggests an initial value of -1

#### Scenario: Slots that start below zero

- **WHEN** the same member starts at `[-1, -1]` and the action claims with the value 1
- **THEN** the slots read `[1, -1]` after one claim

### Requirement: A single claim takes no clamp

Hamlet SHALL refuse a `clamp` on `claim_if_free`, which has one slot and stores the claimed value as written.

#### Scenario: A clamp that would be ignored

- **WHEN** an action writes `claim_if_free` with `clamp: [0, 5]`
- **THEN** compilation refuses it at that write
