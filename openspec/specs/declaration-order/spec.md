# declaration-order Specification

## Purpose

Authors can organise a pack across files while keeping control of every order that affects play or the model interface.

## Requirements

### Requirement: Transport-independent meaning
Within an unchanged declaration scope, the compiler SHALL preserve effective behaviour and interface identities when a file moves or changes name without changing declared content or order. Source provenance SHALL identify the actual files.

#### Scenario: Move a fragment past another in discovery order
- **GIVEN** a seeded level with Job explicitly before Bed in separate fragments and random placement for both
- **WHEN** the author renames Job’s file so it is discovered last
- **THEN** placement, slot bindings, action meanings, observations and effective level and resume identities match the original
- **AND** inspection locates Job in the new file even if the source fingerprint changed

#### Scenario: Two eligible interactions in a mapless world
- **GIVEN** the same explicit priority, an aspatial worker with zero money and two available offers
- **WHEN** the worker interacts once before and after the rename in separate runs
- **THEN** both runs select Job and credit 10

#### Scenario: Deliberate priority edit
- **GIVEN** the mapless worker starts with the same two offers
- **WHEN** the author deliberately places Bed first and recompiles
- **THEN** the interaction selects Bed, credits zero and the effective identity changes

### Requirement: Explicit order across fragments
The compiler SHALL honour authored list order and declared precedence for every order-sensitive family. It SHALL accept an explicit order across fragments and refuse unresolved precedence at the contributing sources. Unordered bindings SHALL use declared identities independently of discovery order.

#### Scenario: Missing or conflicting priority
- **WHEN** two fragments contribute ordered entries with absent, incomplete or conflicting relative precedence
- **THEN** compilation refuses the ambiguity, identifies the family, scope and affected origins and explains how to supply the order
- **AND** no filename, alphabetic sort, deployment filter or inferred default decides the winner

#### Scenario: Move an ordered list across documents
- **GIVEN** an item action catalogue with a deliberately nonalphabetical list and an ordered level rule sequence
- **WHEN** the author splits either across documents with equivalent explicit order
- **THEN** action IDs, rule execution order and their behavioural identities stay fixed

#### Scenario: Reorganise independent declarations
- **WHEN** independent keyed entries with no ordering semantics move between fragments
- **THEN** their bindings remain stable without requiring artificial priority

### Requirement: Scope and collision integrity
The compiler SHALL retain family cardinality, whole-declaration overrides and source-specific collision diagnostics during ordering.

#### Scenario: Repeated identity
- **WHEN** two fragments declare the same identity in the same namespace
- **THEN** compilation names both source positions even when the fragments declare different precedence

#### Scenario: Override a pack default
- **WHEN** a permitted level declaration replaces a pack default
- **THEN** only that level uses the entire replacement and inspection identifies its origin
- **AND** moving a declaration into a different scope is treated as a scope change
