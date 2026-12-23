# independent-branches Specification

## Purpose

Make the result of a `parallel` group independent of the order its branches are written or visited.

## Requirements

### Requirement: Branches read the group's entry values

Every branch of a `parallel` group SHALL read the values that held when the group was entered, including reads made by immediate hooks that the branch triggers. Inside a branch, an ordered list and its immediate hooks SHALL see their own earlier changes. A nested group SHALL take a fresh snapshot at its own entry. An ordinary list SHALL remain sequential.

#### Scenario: Copying a sibling's target

- **GIVEN** x is 0 and a `parallel` group holds the branches x ← 1 and y ← x
- **WHEN** the group runs with the branches in either order
- **THEN** x is 1 and y is 0 in both cases
- **AND** the same two commands in an ordinary list leave y at 1

#### Scenario: A hook reads a sibling's target

- **GIVEN** one branch writes x and the other applies an effect whose immediate hook copies x into y
- **WHEN** the group runs in either branch order
- **THEN** y holds the entry value of x

#### Scenario: A loop selects from a sibling's target

- **GIVEN** one branch writes a value that another branch's `for_each` uses to choose its elements
- **WHEN** the group runs
- **THEN** the loop chooses from the entry value in its own world, and never from another world's rows

### Requirement: Overlapping mutations need an authored resolution

Hamlet SHALL refuse on compilation and on reload a `parallel` group in which two branches can mutate the same target or contend for the same structural resource, whether directly, through nested commands or through any immediate lifecycle hook, resource admission, implicit removal or alias. The diagnostic SHALL report both conflicting paths. Hamlet SHALL NOT choose a winner by branch traversal.

#### Scenario: An indirect collision

- **GIVEN** one branch writes x and the other spawns an item whose spawn hook writes x
- **WHEN** the pack is compiled
- **THEN** Hamlet refuses the group and names both paths to x

#### Scenario: An explicit resolution

- **GIVEN** two branches compute separate bids and a single write after the group selects one by an authored rule
- **WHEN** the pack is compiled and run with the branches in either order
- **THEN** compilation succeeds and the selected bid is the same in both orders

### Requirement: Branch read sets are rebuilt, not trusted

Hamlet SHALL derive the values each branch must protect from the checked program when compiling and when loading, and SHALL refuse a stored artifact that supplies them. The changed meaning SHALL be identified so that older artifacts and continuations are refused.

#### Scenario: A stored read set is tampered with

- **WHEN** a compiled artifact supplies its own branch read sets
- **THEN** Hamlet refuses the artifact and names the field, as it does for a stored draw address

#### Scenario: An artifact from before the change

- **WHEN** a run tries to resume from an artifact compiled under the earlier sequential sibling semantics
- **THEN** Hamlet refuses the continuation and names the changed expression semantics
