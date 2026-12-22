# spatial-observations Specification

## Purpose

Let a worker judge movement and reach using the declared geometry while seeing only the spatial facts the author permits.

## Requirements

### Requirement: Geometry survives a change of origin
Hamlet SHALL preserve movement, distances, reach, legal masks and bounded observations under a representable translation. Hamlet SHALL identify an unsupported representation before launch.

#### Scenario: Translate a continuous line
- **WHEN** a worker starts at the low end of each of [0, 5] and [100000000, 100000005] with a job at the high end, step and reach 5 and clamped boundaries
- **THEN** both workers measure 5, can interact at reset and can reach the declared endpoint in one positive move
- **AND** each normalised target coordinate and offset starts at 1 and the normalised velocity remains in bounds

#### Scenario: Precision would change a decision
- **WHEN** a declared geometry cannot distinguish two required positions on the selected backend
- **THEN** preflight identifies the offending source, precision constraint and affected operation before simulation

#### Scenario: A world without space
- **WHEN** an aspatial worker selects a permitted action
- **THEN** no invented location, distance, movement requirement or spatial filter affects the choice

### Requirement: Simultaneous distance readings
Authors SHALL be able to calculate multiple distances in VFS from the same permitted boundary-adjusted displacement without changing Strata’s reach metric.

#### Scenario: Two metrics agree on the displacement
- **WHEN** the displacement is (3, 4) or wrapping yields (−3, 4)
- **THEN** Manhattan distance is 7 and Euclidean distance is 5
- **AND** both distances are zero at the target

#### Scenario: A threshold depends on the second metric
- **WHEN** a Manhattan world tests the Euclidean distance of (1, 4) against the directly computed Euclidean norm with an inclusive upper bound
- **THEN** the predicate passes and reach continues to use Manhattan distance

### Requirement: Legal stationary and one-way play
Hamlet SHALL admit legal nonmoving and one-way courses, warn about possible traps and enforce explicit constraints and the requirement for a legal live choice.

#### Scenario: No return journey
- **WHEN** only RIGHT, INTERACT and WAIT are enabled on a clamped three-cell course
- **THEN** the author sees the return limitation and the worker can move twice and interact at the last cell

#### Scenario: No movement required
- **WHEN** the only enabled choices on a one-cell grid are WAIT and an available INTERACT
- **THEN** the worker can make either choice
- **AND** disabling every legal choice produces a diagnostic without adding a substitute action

### Requirement: Locality covers the whole permitted view
Hamlet SHALL distinguish a strictly local report from intentionally disclosed region identity and instruments. Facts outside the declared view SHALL NOT affect any policy input or mask when permitted facts and legal choices are unchanged.

#### Scenario: Two visible wall ends
- **WHEN** two wall ends one cell from the observer are joined only beyond sight in a second layout with the same permitted facts
- **THEN** local presence, payloads, row count, grouping, order, identifiers, summaries and masks agree
- **AND** an explicitly selected whole-region report can disclose the connection

#### Scenario: An instrument sees further
- **WHEN** a report filters a distant target while another authorised distance reading or ordinary target row discloses it
- **THEN** inspection and pre-run identify the additional disclosure
- **AND** the intentional reading remains usable without granting access to hidden inputs
