## ADDED Requirements

### Requirement: Any supported replay can donate

Hamlet SHALL accept a compatible donor whatever replay type its learner used, and SHALL NOT import that replay.

#### Scenario: A donor with flat prioritised replay

- **GIVEN** a donor trained with a token-set encoder and `replay.type: prioritized`
- **WHEN** a compatible recipient starts from it
- **THEN** the transfer succeeds and the parameters match the donor's
- **AND** the recipient starts with its own empty replay
