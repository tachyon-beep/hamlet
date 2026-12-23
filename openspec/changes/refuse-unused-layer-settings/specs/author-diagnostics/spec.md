## ADDED Requirements

### Requirement: Layer settings need a layer

Hamlet SHALL refuse activation, normalisation and dropout on a `q` head or flat encoder with no hidden layers, and SHALL require all three when hidden layers are declared.

#### Scenario: A direct head

- **WHEN** a `q` head declares `hidden: []` with `dropout: 0.1`
- **THEN** compilation refuses `dropout` and says that no layer would use it

#### Scenario: A head with layers

- **WHEN** a `q` head declares `hidden: [64]` without `activation`
- **THEN** compilation asks for it at that head

#### Scenario: Two spellings of one network

- **WHEN** two packs describe the same network with no hidden layers
- **THEN** their brain identities are equal
