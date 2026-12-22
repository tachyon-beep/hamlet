# world-endings Specification

## Purpose

Record what happened to each participant and let the author decide which facts end the episode independently of reward or judgement.

## Requirements

### Requirement: Facts can be recorded without a verdict
Hamlet SHALL support named VFS facts with their world, participant, episode and tick. A fact SHALL carry no compulsory win, loss, reward, rank or instruction to stop.

#### Scenario: Record and continue
- **WHEN** a worker reaches a declared savings threshold that the author records without selecting it as a stop
- **THEN** the record identifies what happened and to whom, the next decision remains available and no automatic judgement or payment follows

#### Scenario: No named event at all
- **WHEN** an aspatial stream has no declared events, endings or scores
- **THEN** it can run to its limit and report the actual reason for stopping without inventing a winner or survival result

### Requirement: Authored predicates decide closure
Hamlet SHALL allow an author to use VFS predicates over the committed transition to control episode closure and to share a fact with other consumers. It SHALL preserve all matches and apply the declared order only among eligible stops.

#### Scenario: Stop at or after the five hundredth response
- **GIVEN** a response counter reaches 500 with fatigue 0.75 and fatigue next reaches zero on response 503
- **WHEN** one experiment stops at 500 and another requires both at least 500 responses and zero fatigue
- **THEN** the episodes end at 500 and 503 respectively, and both can record reaching 500 on the same response

#### Scenario: Several matches on one transition
- **WHEN** a report-only fact and two stop conditions hold on the same transition
- **THEN** all three are recorded once and the first qualifying stop is selected
- **AND** payment and measures using the chosen stop agree on its identity without repeating a shared random sample

### Requirement: Closure distinguishes resolution from interruption
Hamlet SHALL distinguish an authored terminal, a time cap, an external cut and a fault in the data used for learning, measurements, saved records and reports.

#### Scenario: Ending at the limit
- **WHEN** a declared stop qualifies on the last allowed tick
- **THEN** that stop takes precedence and learning treats the transition as terminal

#### Scenario: Time expires with a live successor
- **WHEN** the cap alone ends the episode
- **THEN** the record has no selected terminal and learning retains the real successor and legal choices for bootstrapping

#### Scenario: The trainer interrupts the stream
- **WHEN** a budget, shutdown or error prevents an unfinished world from reaching its own ending or cap
- **THEN** the interruption is identifiable and supplies no fabricated terminal or eligible outcome sample
