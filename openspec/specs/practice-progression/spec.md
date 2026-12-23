# practice-progression Specification

## Purpose

Let an author change a learner's practice in both directions using evidence gathered during training, and resume the same sequence of decisions.

## Requirements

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

### Requirement: Let the author define replay across lessons

For a plan that changes lessons, Hamlet SHALL require explicit VFS rules for sampling eligibility and the response of applicable priorities and scaling history. These rules SHALL operate on permitted evidence. Retained examples SHALL preserve their collection task, original payment and realised draws. Sampling SHALL respect current permissions, lifetime, compatibility and required context even when the rule accepts an example.

#### Scenario: Two tasks share a reward

- **GIVEN** a plan that admits compatible examples from either task and keeps their priorities and running scale
- **WHEN** practice advances from A to B and the progress window clears
- **THEN** eligible A examples remain available with their priorities and scale intact at the change
- **AND** the learner can identify their original task and payment without repeating any draws

#### Scenario: The author restricts sampling without discarding history

- **GIVEN** another plan whose VFS predicate compares the collection task to the active task
- **WHEN** practice advances to B and later retreats to A
- **THEN** the learner excludes A examples while practising B and can reuse permitted A examples still retained on retreat
- **AND** filtering alone neither relabels the examples nor restores expired rights

#### Scenario: A permissive rule cannot widen access

- **WHEN** a retained example passes the rule but the learner no longer has permission to use its required context
- **THEN** the learner cannot use that example or reconstruct the missing context from another participant's history

#### Scenario: The plan omits a replay decision

- **WHEN** a plan changes lessons without specifying eligibility or how applicable priorities and scaling history respond
- **THEN** compilation identifies the missing decision without assuming retention or reset

### Requirement: Resume the effective curriculum

Hamlet SHALL retain the effective plan, consumed definitions, stage history, applicable replay policy, clocks and draws needed to resume learning. Changing a learning input SHALL invalidate incompatible continuation. Independent report changes SHALL leave learning unchanged.

#### Scenario: Restore before retreat

- **WHEN** training resumes from the higher stage with the same subsequent evidence, cut history and interventions as a continuous run
- **THEN** both runs admit the same replay examples, sample the same next batch, make the same update and retreat at the same boundary
- **AND** retained examples preserve the original payments and task identities within their authorised lifetime

### Requirement: Every reader of a setting is listed

Inspection SHALL list each calculation that reads a practice setting, directly or through a named value, whatever part of the experiment owns it.

#### Scenario: A reward reads the lesson

- **GIVEN** a reward weight that is 2 in one lesson and 1 in the other
- **WHEN** the author inspects the level
- **THEN** the setting's readers include that reward term, its field and its line

### Requirement: A lesson that changes a payment is disclosed

Hamlet SHALL warn at compile and at preflight when a practice setting can change a reward, a curiosity weight or movement. The warning SHALL name the path, and say that retained examples keep their original payments.

#### Scenario: Pay doubles in the second lesson

- **WHEN** the author compiles that experiment with a rule that keeps every example
- **THEN** the warning names the reward term and says that a sampled batch can mix both payments
- **AND** the experiment still runs

#### Scenario: The lesson only opens another door

- **WHEN** a setting is read only by availability and observations
- **THEN** no such warning appears

### Requirement: A transition that cannot fire is disclosed

Hamlet SHALL warn when a transition's condition is false for every reading its window and declared episodes allow.

#### Scenario: Ten samples from a window of five

- **GIVEN** a window of 5
- **WHEN** a transition requires `window_count == 10`
- **THEN** compilation warns at that condition and names the window size
