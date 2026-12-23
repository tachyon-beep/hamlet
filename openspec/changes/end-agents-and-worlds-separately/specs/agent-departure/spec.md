## Purpose

Let one agent finish without ending the experience of the others, and keep its record complete.

## ADDED Requirements

### Requirement: Departure is declared

Every agent group SHALL declare what happens to an agent that finishes. Hamlet SHALL support `leaves` and SHALL refuse a group that omits the choice.

#### Scenario: One worker collapses

- **GIVEN** two workers in a group that declares `leaves`
- **WHEN** the first worker's health reaches 0 at tick 12
- **THEN** it is absent from tick 13 until the episode ends
- **AND** the second worker keeps choosing and earning

### Requirement: A last example closes once

Hamlet SHALL store a departing agent's final transition as terminal exactly once, and SHALL add no example, draw or reward for it afterwards.

#### Scenario: Leaving in mid-episode

- **WHEN** a worker leaves at tick 12 of an episode that ends at tick 30
- **THEN** its last example has no future value
- **AND** its replay holds 12 examples and the other worker's holds 30

### Requirement: A departed agent's belongings follow a rule

Hamlet SHALL end a departed agent's own effects without running later ticks, and SHALL treat items it carried by the rule the item group declares for a lost owner.

#### Scenario: A lunchbox left behind

- **WHEN** a worker leaves while carrying a lunchbox
- **THEN** the lunchbox follows its group's declared rule and never belongs to an empty place

### Requirement: An empty world needs a rule

Hamlet SHALL refuse a pack whose worlds could be left without agents unless a world ending covers that case or the pack declares unattended work with its own ending.

#### Scenario: Stop at once

- **GIVEN** a world ending that fires when no worker is present
- **WHEN** the last worker leaves at tick 12
- **THEN** the episode ends at tick 12

#### Scenario: Finish the queue

- **GIVEN** two waiting orders and a declared rule that clears one per tick, then stops
- **WHEN** the last worker leaves at tick 12
- **THEN** the world clears them at ticks 13 and 14 and then ends
- **AND** no action, wage or policy draw is recorded for either tick

#### Scenario: Neither is declared

- **WHEN** the author compiles without a rule for an empty world
- **THEN** the refusal names the ending that can empty it and both ways to settle it
