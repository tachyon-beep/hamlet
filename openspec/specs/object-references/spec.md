# object-references Specification

## Purpose

Let authors track the same live object across movement, state changes and temporary effects without transferring its history to a replacement.

## Requirements

### Requirement: Object readings follow their subject
Hamlet SHALL keep each authorised member reading bound to its live subject within its world, independently of location, collection position and observation order.

#### Scenario: Two tools exchange places
- **WHEN** two tools with different wear exchange locations and one moves between declared collections
- **THEN** each published wear reading still identifies the same tool
- **AND** its projected collection position reflects the author’s selection without changing the subject of its state

#### Scenario: A slot has a new occupant
- **WHEN** one tool expires and a new tool occupies its former row
- **THEN** the old live reference no longer resolves and the new tool starts with its own state
- **AND** the documented ability to refer to a raw row remains distinct from live membership

### Requirement: Effect association is specific and authorised
Hamlet SHALL identify the actual subject of an observable effect when the association is authorised. Hidden associations SHALL remain undisclosed across every published field and ordering choice.

#### Scenario: The same effect column belongs to different tools
- **WHEN** an effect applies to the left tool in one world and the right tool in another
- **THEN** an authorised observer can identify the affected tool in each world after reordering the worlds
- **AND** changing the subject changes the association without moving either tool

#### Scenario: Subject hidden from the worker
- **WHEN** an operator can see the subject and a worker can see only the effect, with other permitted facts held fixed
- **THEN** changing the subject changes the operator’s record and leaves the worker’s observation and legal mask identical

### Requirement: Lifetimes govern pending work
Effects, collection operations and delayed commands SHALL respect subject lifetime, author-defined access and world ownership. Refused operations SHALL leave no partial membership, charges or draws beyond the declared consequences of refusal.

#### Scenario: Expiry before a delayed write
- **WHEN** a scheduled modification refers to a live tool that expires before delivery and its row is reused
- **THEN** the replacement receives neither the pending modification nor any active effect of the old tool
- **AND** the other tool and another world’s pending work follow their own schedules

#### Scenario: Reapplication and interruption
- **WHEN** an effect is renewed and then interrupted while an independent command remains scheduled on a live subject
- **THEN** the declared renewal and interruption affect only the matching effect and the independent command still executes

#### Scenario: A full collection refuses entry
- **WHEN** an author attempts to move a live object into a full or unauthorised collection
- **THEN** Hamlet preserves the declared failure behaviour, original membership and isolation from other worlds
- **AND** a later permitted retry sees the correct available capacity and independent random streams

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
