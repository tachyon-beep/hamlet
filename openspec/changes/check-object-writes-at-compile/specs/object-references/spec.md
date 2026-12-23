## ADDED Requirements

### Requirement: Object writes are authorised before play

Hamlet SHALL check at compile that every object a loop or effect can bind permits each write in its body. The refusal SHALL name the write, the member and the group that denies it.

#### Scenario: A sealed member in a loop

- **GIVEN** a collection that can hold lunchboxes whose `servings` member no one may write
- **WHEN** a loop over it writes `item.servings`
- **THEN** compilation refuses the write at its authored line and names the lunchbox group

#### Scenario: One of two groups denies the write

- **GIVEN** a collection that can hold two groups, of which one permits the write
- **WHEN** the loop body writes the member
- **THEN** compilation refuses it and names the group that denies it

#### Scenario: An item effect

- **WHEN** an effect scoped to items writes a member that a reachable item group seals
- **THEN** compilation refuses it whether or not the effect fires in a sample
