# slot-claims Specification

## Purpose

Prove that a numeric claim fits its target before any action can run it, on fresh compilation and on reconstruction.

## Requirements

### Requirement: Claim targets declare a fitting slot axis

Hamlet SHALL require a `capacity_claim` target to declare a slot axis and a payload whose row axes and element shape fit that axis. Hamlet SHALL refuse a scalar or reference target with a located diagnostic that suggests `claim_if_free` for a single holder.

#### Scenario: A scalar target

- **GIVEN** an action writes `capacity_claim` to a scalar affordance member
- **WHEN** the pack is compiled
- **THEN** Hamlet refuses the write at its authored location and says the target has no slot axis

#### Scenario: A payload wider than the slots

- **WHEN** the claimed payload has more elements than the declared slot width
- **THEN** Hamlet refuses the write at its authored location before any episode starts

### Requirement: Claim counts are explicit and in range

Hamlet SHALL require an explicit integral count in the closed range from zero to the slot width. A zero count SHALL leave the target unchanged. Hamlet SHALL check the count on compilation and again when reconstructing a compiled artifact.

#### Scenario: Invalid counts

- **WHEN** the count is missing, fractional, negative or greater than the slot width
- **THEN** Hamlet refuses each case with the write's location and the offending value

#### Scenario: A zero count

- **WHEN** an action claims zero slots
- **THEN** the target and its owners are unchanged

#### Scenario: Reload repeats the proof

- **GIVEN** a compiled artifact edited so that a claim's count exceeds its width
- **WHEN** the artifact is loaded
- **THEN** Hamlet refuses it with the same diagnostic as compilation

### Requirement: Inactive actions are checked too

Hamlet SHALL apply the claim checks to every authored write, whether or not the action can be enabled at the time. An empty action mask SHALL NOT make an invalid write valid.

#### Scenario: A disabled action with an invalid claim

- **GIVEN** an action with an invalid claim that no level enables
- **WHEN** the pack is compiled
- **THEN** Hamlet refuses the write at its authored location

### Requirement: Numeric slots do not establish holders

Hamlet SHALL NOT treat numeric slot values as typed holders. Numeric values SHALL keep their numbers under a permutation of world rows, while typed references are remapped.

#### Scenario: Permuting world rows

- **GIVEN** a numeric slot holding 1.0 and a typed reference to the agent in row 1
- **WHEN** persistent world rows are permuted on resume
- **THEN** the numeric slot still holds 1.0 and the typed reference follows the same agent
