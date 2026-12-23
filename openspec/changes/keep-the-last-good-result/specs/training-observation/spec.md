## ADDED Requirements

### Requirement: A save that cannot be served leaves the last one playing

When a newer save fails its checks, Hamlet SHALL keep serving the policy it already has, tell each viewer once which save was refused and why, and not try that save again.

#### Scenario: Automatic loading meets a bad save

- **GIVEN** a viewer playing save 1 with automatic loading on
- **WHEN** save 2 fails its identity check
- **THEN** play continues with save 1 and the viewer names save 2 and the reason
- **AND** a later valid save 3 is loaded as usual

### Requirement: One reading has one appearance

The viewer SHALL give a meter the same colour in every panel at the same moment.

#### Scenario: A low meter without a declared colour

- **WHEN** a meter stands at 0.2 of its range in a world without a map
- **THEN** the side panel and the dashboard show it in the same colour
