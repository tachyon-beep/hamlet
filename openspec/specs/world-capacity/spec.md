# world-capacity Specification

## Purpose

Let authors scale a valid world and understand the actual work, storage and technical limits imposed by its declarations.

## Requirements

### Requirement: Feasible ordered placement
Hamlet SHALL admit guaranteed feasible placements without weakening exclusion, occupancy or zone constraints. It SHALL reject a declaration whose ordered draws can leave a required placement without a legal cell.

#### Scenario: Overlap leaves one guaranteed cell
- **WHEN** two offers draw without replacement from A and B, and an avoiding worker draws from B and C
- **THEN** either offer order is admitted and the worker starts at C

#### Scenario: A draw can strand the worker
- **WHEN** an offer can take either A or B and the avoiding worker can start only at B
- **THEN** compilation explains the competing placements and the possible exhaustion of B without silently rerolling or relaxing avoidance

### Requirement: Sparse placement scales with the requested layout
A few unconstrained placements on a large open grid SHALL avoid work and storage proportional to all cells. Placement SHALL preserve the declared distribution, resampling lifetime and reproducibility by world identity.

#### Scenario: A large sparsely occupied grid
- **WHEN** a worker and two offers occupy a grid with 100 axes of length two, the selected operations fit the available resources and no operation requires enumerating cells
- **THEN** the experiment can place them and move on the final axis without building a list or fixed-width index of all cells
- **AND** the same seed, world and episode give the same placements after a lane permutation, cache reload or resume

#### Scenario: Persistent and resampled targets
- **WHEN** one layout is fixed for the world and another is drawn each episode
- **THEN** each respects its declared lifetime and placement distribution, including avoidance and overlapping zones

#### Scenario: Overlapping zones share one ordering
- **WHEN** two targets select distinct cells from {A, B} then {B, C} using the same order of preference across the three cells
- **THEN** across all six possible orders, (A, B) occurs once, (A, C) twice and (B, C) three times

#### Scenario: A continuous axis beyond eight
- **WHEN** an otherwise representable 100-axis continuous world enables movement on the final axis and the worker moves along it away from any boundary
- **THEN** the selected move changes only that coordinate and the observation and action descriptions identify it correctly

### Requirement: Proportional collection storage
Hamlet SHALL charge item-owned collection capacity to eligible live owners and account for indexing overhead. Storage optimisation SHALL preserve the declared owner, pool, access, lifetime and capacity.

#### Scenario: One eligible bag per world
- **WHEN** four worlds each allow 512 pooled rows, one bag holding 256 coins and three static reference slots
- **THEN** four such bags fit the existing one-million-integer collection guard
- **AND** increasing unrelated coin capacity alone does not multiply reserved bag contents

#### Scenario: The same operations on a queue
- **WHEN** an author gives a queue owner references to pending requests with the same capacities
- **THEN** admission, lookup, removal, expiry and owner reuse obey the same generic rules and storage accounting

### Requirement: Explain resource constraints
Hamlet SHALL warn during compilation where cost is knowable and at pre-run about expensive supported declarations. It SHALL identify a specific representation, hardware or budget constraint for a size refusal. Authored finite capacities remain binding.

#### Scenario: Move beyond earlier ceilings
- **WHEN** an otherwise valid experiment exceeds eight axes, 300 actions, 10,000 grid cells, 256 history entries or collection members, or 64 concurrent effects per scope
- **THEN** the old constant alone cannot prevent compilation or execution
- **AND** estimates reflect actual movement expansion, publication width, live capacities, history depth, work per read and world count where relevant

#### Scenario: A real limit is exceeded
- **WHEN** an operation requires more storage or index range than is available
- **THEN** Hamlet identifies the declaration, operation, required size and limiting resource before allocation
- **AND** it neither truncates the experiment nor expands an author’s finite capacity
