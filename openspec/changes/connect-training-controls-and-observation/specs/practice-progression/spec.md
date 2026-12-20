# Spec Delta

## Purpose

Let an author change a learner's practice in both directions using evidence gathered during training, and resume the same sequence of decisions.

## ADDED Requirements

### Requirement: Change only declared practice inputs

Hamlet SHALL compile each permitted stage transition and its VFS condition against the declared training evidence. A transition SHALL preserve fixed definitions, roles, capacities and the brain interface, including indirect dependencies of the changed setting.

#### Scenario: The next batch practises another task

- **GIVEN** one level with two declared tasks and one learner with a fixed action vocabulary and layout
- **WHEN** accepted evidence satisfies the advance condition
- **THEN** the next batch activates the second task and the operator can identify the changed opportunities and their cause
- **AND** a later retreat restores the first task without replacing the world rules or the learner

#### Scenario: A lesson rewrites a fixed setting indirectly

- **WHEN** a task selector would change the declared vision setting through a named calculation
- **THEN** compilation identifies the forbidden dependency even when both stages have identical input widths
- **AND** ordinary visibility changes caused by movement under a fixed rule remain permissible

### Requirement: Use accepted evidence once

Hamlet SHALL apply each decision at its declared boundary using only authorised training samples, with explicit ordering, history, empty-window behaviour and conflict resolution. It SHALL report the learner, source stage, evidence, rule, outcome and effective next stage.

#### Scenario: A cut closes only part of the work

- **GIVEN** one eligible completed world and one unfinished world closed by a deliberate budget cut
- **WHEN** the learner accepts the batch
- **THEN** only the completed world's eligible sample enters the window
- **AND** a repeated acknowledgement adds no sample and applies no additional transition

#### Scenario: No new sample

- **GIVEN** a rule that holds on missing evidence
- **WHEN** no eligible sample arrives
- **THEN** practice remains unchanged and no fallback score enters history

### Requirement: Resume the effective curriculum

Hamlet SHALL retain the effective plan, consumed definitions, stage history, applicable replay policy, clocks and draws needed to resume learning. Changing a learning input SHALL invalidate incompatible continuation. Independent report changes SHALL leave learning unchanged.

#### Scenario: Restore before retreat

- **WHEN** training resumes from the higher stage with the same subsequent evidence, cut history and interventions as a continuous run
- **THEN** both runs admit the same replay examples, sample the same next batch, make the same update and retreat at the same boundary
- **AND** retained examples preserve the original payments and task identities within their authorised lifetime
