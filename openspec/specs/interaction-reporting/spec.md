# interaction-reporting Specification

## Purpose

Give authors the same count of completed interactions in run summaries and authorised records, including when work stops and starts again.

## Requirements

### Requirement: Count committed interaction outcomes

Reports SHALL count completion only from committed completion facts for the resolved subject, world, participant and decision. They SHALL preserve successful effort and interruption as separate facts. Aggregating, replaying or resuming SHALL neither invent nor duplicate a completion.

#### Scenario: Interrupted efforts exceed a duration

- **GIVEN** an interaction takes three consecutive successful ticks
- **WHEN** a worker makes two attempts of two successful ticks each and interrupts both
- **THEN** the summary reports four successful ticks, two interruptions and zero completions for that offer
- **AND** a later uninterrupted three-tick attempt raises those totals to seven, two and one

#### Scenario: A different offer resolves on the interruption tick

- **WHEN** one offer is interrupted and another completes instantly on the same decision
- **THEN** the interruption belongs to the first offer and only the second receives completion credit
- **AND** the summary agrees with the authorised decision records even if the second offer is no longer available afterwards

#### Scenario: A final live decision

- **WHEN** an interaction completes on the stopping transition and the batch continues in another world
- **THEN** the stopping world receives exactly one completion and inactive rows add none
- **AND** a report reconstructed from the same retained decisions gives the same counts without changing reward, measures or learner updates

#### Scenario: Recording follows another participant

- **WHEN** world A completes and world B interrupts while the recording follows B
- **THEN** each summary agrees with the committed facts for its own world and the recording agrees with B
- **AND** disabling recording leaves the summary counts unchanged
- **AND** returning to a safe save after a failed publication removes any discarded contributions before replaying the decisions
