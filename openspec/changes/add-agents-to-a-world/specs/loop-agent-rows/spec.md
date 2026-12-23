## ADDED Requirements

### Requirement: A loop over all agents covers its world

A loop over `all_agents` SHALL visit every active agent of its own world once, in place order, and no agent of another world.

#### Scenario: A festival pays everyone

- **GIVEN** two worlds with two active workers each
- **WHEN** a rule in the first world loops over `all_agents` and adds 1 to `money`
- **THEN** both workers in the first world gain 1 and nobody in the second does
