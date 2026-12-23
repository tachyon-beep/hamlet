## Purpose

Let an object carry a count or a deadline that stays exact for as long as the object exists.

## ADDED Requirements

### Requirement: Item integers are exact

Hamlet SHALL store, read, write, save and restore an item's integer member exactly over the range that integers have on other owners.

#### Scenario: Past the decimal limit

- **GIVEN** an item whose `serial` is 16777216
- **WHEN** a rule adds 1
- **THEN** the value is 16777217, also after a save and a resume

#### Scenario: Beyond the integer range

- **WHEN** a write would overflow
- **THEN** the step stops at that write and names the item, member and value

### Requirement: Item integers follow the rules for integers

Hamlet SHALL apply to an item's integer member the checks on type, access, bounds and exposure that apply to an integer on an agent.

#### Scenario: A half serving

- **WHEN** a rule writes 0.5 to an integer member
- **THEN** compilation refuses it as it does on an agent

#### Scenario: A mixed profile

- **GIVEN** an item group with one integer and one decimal member
- **WHEN** an item is removed and its place is reused
- **THEN** both members start again at their declared values
