## ADDED Requirements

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
