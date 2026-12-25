# training-observation Specification

## Purpose

Let a spectator understand the learner's actual decisions without affecting training or confusing repeated work with retained results.

## Requirements

### Requirement: Follow the chosen training decision

Hamlet SHALL distinguish training, checkpoint play, a fresh policy and playback. For the selected world and actor it SHALL present permitted entry observations, legal mask, scores, actual choice, resolved target, payment and ending separately from successor readings. Audience limits SHALL apply to the delivered payload.

#### Scenario: An attempt falls through to a second offer

- **GIVEN** a spectator following a training world other than lane zero
- **WHEN** the first open offer fails its requirement and the second succeeds
- **THEN** the display identifies the entry choice, actual offer, result and successor in that world
- **AND** a hidden reason stays out of a restricted payload even when it is available to the operator

#### Scenario: Repetition and interruption

- **WHEN** four identical alerts occur on consecutive decisions
- **THEN** the log shows four alerts at every playback speed
- **AND** in a separate trace with two interrupted attempts of two ticks each at a three-tick job, the viewer reports four ticks, two interruptions and zero completions
- **AND** neither elapsed work nor a change of action label supplies a completion

### Requirement: Reconcile discarded work

Hamlet SHALL distinguish successive attempts at the same logical decision and identify which results remain authoritative after abandonment, retry or rewind. A displayed payment SHALL contribute at most once to retained totals. Acceptance of a batch SHALL be distinguishable from publication of a durable save.

#### Scenario: Abandoned work reappears

- **GIVEN** a training tick shown before its batch is accepted
- **WHEN** shutdown discards the batch and the same world, episode, actor and tick are retried
- **THEN** the earlier attempt is identifiable as discarded and only the retained attempt contributes to the total
- **AND** a spectator returning after the retry can establish the same result or see an explicit history gap

#### Scenario: Observer failure follows acceptance

- **WHEN** a spectator disconnects after batch acceptance but before the next durable publication
- **THEN** observation failure alone cannot undo or duplicate the learner's accepted result
- **AND** a later restart from an older publication identifies which subsequent results were lost

### Requirement: Keep observation independent and bounded

Each spectator SHALL have independent navigation within permitted history. Capture and delivery SHALL bound resource use and identify lag, missing intervals and source changes without changing learner inputs, draw order, updates or save decisions.

#### Scenario: Two spectators follow one run

- **WHEN** one spectator pauses and steps once while another follows live training
- **THEN** the first advances exactly one recorded decision, the second continues independently and training matches the same work without spectators
- **AND** switching source clears stale history and exposes any gap rather than fabricating decisions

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
