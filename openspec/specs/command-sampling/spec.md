# command-sampling Specification

## Purpose

Let an author draw a random value in a command and trust that the declared distribution is the one used.

## Requirements

### Requirement: Each distribution has an exact parameter list

Hamlet SHALL accept only the parameters that the named distribution reads, and SHALL refuse a missing or extra name at its authored location.

#### Scenario: A normal draw with bounds

- **WHEN** an author writes `sample: normal` with `mean`, `std`, `min` and `max`
- **THEN** compilation refuses `min` and `max`, names the parameters that `normal` reads and suggests a clamp in a following command

### Requirement: Impossible parameters are refused

Hamlet SHALL refuse a literal parameter outside its distribution's domain at compile. It SHALL stop the run with a located error when a calculated parameter leaves that domain in a live world. It SHALL NOT replace the value.

#### Scenario: A rate of zero

- **WHEN** an exponential draw has the literal rate 0
- **THEN** compilation refuses it at that parameter

#### Scenario: A rate that reaches zero during play

- **GIVEN** a rate read from a variable that a rule lowers
- **WHEN** it is 0 when a live world draws
- **THEN** the step stops with the command, world, tick and value
- **AND** nothing from that step is stored

### Requirement: A draw is finite

Hamlet SHALL refuse to store a draw that is not finite, before any bound on the target is applied.

#### Scenario: A draw that overflows

- **WHEN** a lognormal draw with mean 100 exceeds the target's range
- **THEN** the step stops at the command and the target keeps its previous value
- **AND** a bounded target does not hide the fault by storing its bound
