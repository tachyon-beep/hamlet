## ADDED Requirements

### Requirement: Each side names the policy it plays

A comparison SHALL let the operator choose the latest learner, the candidate or a declared baseline for each side, and SHALL record the choice, the parameters' identity and the work behind them.

#### Scenario: Did later training help?

- **GIVEN** one save that holds a candidate from batch 40 and a learner from batch 100
- **WHEN** the operator compares the two
- **THEN** both play the same held-out worlds and the report gives the paired difference
- **AND** it says that both come from one training run

#### Scenario: Is it better than waiting?

- **WHEN** the operator compares a learner with a declared baseline that always chooses `WAIT`
- **THEN** the report gives the paired difference and shows no training work for the baseline
- **AND** it says that the two sides choose actions in different ways

#### Scenario: A save without a candidate

- **WHEN** the operator asks for a candidate that the save does not hold
- **THEN** the comparison refuses that side and names the save

### Requirement: Identical policies are refused

A comparison SHALL refuse two sides that hold the same parameters under the same observation and action contract, whichever files they came from.

#### Scenario: A candidate that is also the latest learner

- **WHEN** both sides resolve to the same parameters
- **THEN** the comparison identifies the duplicate and reports no difference

## MODIFIED Requirements

### Requirement: Admit both experiments independently
Hamlet SHALL validate each checkpoint against its own experiment, access rules and recorded identities before pairing. A comparison SHALL NOT confer permission to serve, transfer or resume a checkpoint under a different experiment.

#### Scenario: Equal width hides a different meaning
- **WHEN** two observations have seven values but one publishes the amount and the other a threshold flag
- **THEN** each checkpoint still requires its own compatible declarations and information rights
- **AND** a rights-only change that invalidates serving or resume still fails those checks

#### Scenario: Same checkpoint twice
- **WHEN** the operator supplies two copies of the same checkpoint and selects the same policy from each
- **THEN** the comparison identifies the duplicate and refuses the claimed pair

#### Scenario: Two policies in one checkpoint
- **WHEN** the operator selects the latest learner and the candidate from one checkpoint, and their parameters differ
- **THEN** the comparison admits both and reports that they share one training run
