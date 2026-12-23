## Purpose

Let the size of a consequence follow the state of the world without a branch for every value.

## ADDED Requirements

### Requirement: Strength can be calculated

An author SHALL be able to give a triggered effect's strength as an expression, evaluated once when the command runs in the target's world.

#### Scenario: Tired workers strain more

- **GIVEN** `intensity: "1 + tiredness"` and a worker whose tiredness is 0.5
- **WHEN** the command triggers the effect
- **THEN** the effect starts with strength 1.5
- **AND** it keeps 1.5 when tiredness later changes

### Requirement: Quantity can be calculated

An author SHALL be able to give an item quantity as an expression whose value is a whole number. Zero SHALL place nothing.

#### Scenario: A delivery that depends on stock

- **GIVEN** `quantity: "min(orders, 3)"`
- **WHEN** there are 5 orders
- **THEN** 3 items are placed

#### Scenario: No orders

- **WHEN** there are 0 orders
- **THEN** no item is placed and later commands run

### Requirement: Impossible amounts are refused

Hamlet SHALL refuse an amount that is provably out of range at compile, and SHALL stop with the command, world and value when a live strength is not finite, or a live quantity is negative or not whole.

#### Scenario: Half an item

- **WHEN** a live quantity evaluates to 1.5
- **THEN** the step stops at that command and names the value
- **AND** nothing from that step is stored
