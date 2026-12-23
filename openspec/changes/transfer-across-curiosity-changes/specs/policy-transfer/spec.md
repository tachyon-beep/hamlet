## ADDED Requirements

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
