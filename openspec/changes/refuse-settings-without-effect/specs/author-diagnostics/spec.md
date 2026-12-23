## ADDED Requirements

### Requirement: A clock needs a stratum that keeps time

Hamlet SHALL refuse a level that activates its clock on a stratum whose temporal support is disabled, and SHALL name both settings.

#### Scenario: Two switches disagree

- **GIVEN** a stratum with `temporal_support: disabled`
- **WHEN** a level declares `active_temporal: true` and `day_length: 24`
- **THEN** compilation refuses it at `active_temporal`
- **AND** no report states a number of ticks per day

### Requirement: Every refusal keeps its place

Hamlet SHALL report a refusal inside an authored function with the same code, file, line and advice as the same mistake written inline.

#### Scenario: A fraction of something unbounded

- **WHEN** an authored function returns `fraction(0.5)`
- **THEN** the author sees the fraction diagnostic at that line of the function
- **AND** the report is not an unclassified error at the pack folder
