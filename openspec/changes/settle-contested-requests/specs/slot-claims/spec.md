## ADDED Requirements

### Requirement: Several claimants share the free slots

When several agents claim slots of one member on a tick, Hamlet SHALL settle them by the declared rule and give each winner a different slot.

#### Scenario: Three workers, two slots

- **WHEN** three eligible workers claim from two free slots
- **THEN** two of them hold one slot each and the third is refused
- **AND** each worker's result is available to later effects
