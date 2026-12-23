# policy-transfer Specification

## Purpose

Help a developer decide which trained parameters to reuse and understand how the recipient’s inputs, actions and learning assumptions differ.

## Requirements

### Requirement: Explain changed meanings before installation
Hamlet SHALL compare verified source and recipient declarations before installing parameters. It SHALL identify changed observation meanings, scales, permissions, bindings, actions, timing, memory and learning settings even when the parameter shapes agree.

#### Scenario: A scale changes
- **WHEN** the recipient doubles a normalisation maximum so raw energy 1 maps to 0.5 instead of 1
- **THEN** the transfer report identifies the variable, both scales and the change in interpretation before loading
- **AND** compatible deliberate reuse remains possible without claiming equivalent decisions

#### Scenario: Learning changes with identical inputs
- **WHEN** the recipient changes only the discount from 0.99 to zero
- **THEN** the report identifies the change in future credit separately from input or parameter changes

#### Scenario: An index changes meaning
- **WHEN** action 8 identifies an interaction in the donor and movement in the recipient
- **THEN** positional equality cannot count those actions as a match even if some other parameters remain reusable

### Requirement: Deliberate reuse remains trainable
Hamlet SHALL enforce the selected transfer policy and report inherited, excluded and newly initialised parameters. A successful recipient SHALL have its own trainable state and leave the donor intact.

#### Scenario: Complete reuse
- **WHEN** compatible donor weights initialise a new learner and it receives a nonzero learning signal
- **THEN** the initial inherited parameters match the verified source, subsequent updates change inherited weights and the donor remains unchanged
- **AND** the recipient records its own counters and can resume its own training

#### Scenario: Only part of a policy is reusable
- **WHEN** a requested full transfer has incompatible parameters
- **THEN** Hamlet explains the mismatch before modifying the recipient
- **AND** an explicitly requested compatible partial transfer names every retained and excluded part without claiming the whole policy travelled

#### Scenario: Missing or inconsistent evidence
- **WHEN** a source’s recorded interface disagrees with its verified contents
- **THEN** installation fails before modifying either the recipient or the donor

### Requirement: Any supported replay can donate

Hamlet SHALL accept a compatible donor whatever replay type its learner used, and SHALL NOT import that replay.

#### Scenario: A donor with flat prioritised replay

- **GIVEN** a donor trained with a token-set encoder and `replay.type: prioritized`
- **WHEN** a compatible recipient starts from it
- **THEN** the transfer succeeds and the parameters match the donor's
- **AND** the recipient starts with its own empty replay

### Requirement: A curiosity change is reported and does not block

Hamlet SHALL admit a transfer between experiments that differ only in curiosity, and SHALL name each changed curiosity setting before it installs any parameters.

#### Scenario: A different predictor learning rate

- **GIVEN** a donor and a recipient that differ only in the curiosity predictor's learning rate
- **WHEN** the operator transfers the policy
- **THEN** the transfer succeeds and the report shows both rates
- **AND** the recipient's curiosity starts fresh

#### Scenario: The donor was paid for novelty

- **WHEN** the donor trained with a novelty bonus and the recipient has none
- **THEN** the report says that the inherited scores include past novelty payments

#### Scenario: A different wage

- **WHEN** the drive also differs
- **THEN** the transfer is refused as it is today

### Requirement: A day length counts where the drive reads it

Hamlet SHALL refuse a transfer whose day length differs when a drive term depends on it. In every other case it SHALL report the two day lengths and SHALL NOT refuse on that account.

#### Scenario: Paid by the hour

- **GIVEN** a drive term that pays only inside `time_in_window(tick, 9, 17)`
- **WHEN** the donor's day has 24 ticks and the recipient's has 48
- **THEN** the transfer is refused with `reward_mismatch`

#### Scenario: Only curiosity follows the clock

- **GIVEN** a curiosity weight that calls `time_in_window` and a drive that does not
- **WHEN** only the day length differs
- **THEN** the transfer succeeds and the report shows both day lengths
