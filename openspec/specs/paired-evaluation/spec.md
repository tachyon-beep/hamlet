# paired-evaluation Specification

## Purpose

Compare two independently admitted policies on a common held-out problem and identify what changed and what was measured.

## Requirements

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

### Requirement: Identify the treatment being compared
Hamlet SHALL preserve reward comparisons and support an explicitly labelled information comparison in which only permitted publication and its necessary metadata differ. It SHALL establish matching physical rules, vision, input generation, ordered held-out trials, evaluation protocol, horizon and selected measure.

#### Scenario: Change the incentive
- **WHEN** two dispatch policies trained with different shipping incentives face the same held-out problems and dispatch measure
- **THEN** the comparison identifies both rewards and reports the paired measure even if their actions and pay differ

#### Scenario: Change what the operator lets a worker see
- **GIVEN** both experiments calculate the same amount, threshold flag and fatigue, with identical access, physics and reward
- **WHEN** only the amount or flag is published alongside fatigue and two held-out worlds each supply 32 matching transactions
- **THEN** the report identifies both publications and pairs the 64 common input events by world and step
- **AND** the policies can act differently and produce different consequences without losing the pair

#### Scenario: One policy ends its world sooner
- **GIVEN** a reward or information comparison in which one policy stops a world after 4 decisions and the other plays 32
- **WHEN** every external input agrees at the 4 decisions both made
- **THEN** the pair stands and the report counts the inputs only one side reached as unmatched, separately for each side
- **AND** an unmatched input is never a mismatch, while a different or missing input at a shared decision withholds the pair

#### Scenario: Play causes a random value in a reward comparison
- **WHEN** two policies trained with different rewards play a world where an action draws its payoff or a taken item is replaced at random
- **THEN** the comparison reports the paired measure, names each draw that play can change and says how play reaches it
- **AND** it states that chance after the policies part is included in the difference
- **AND** the external inputs both sides reached must still match

#### Scenario: Play causes a random value in an information comparison
- **WHEN** the same kind of draw occurs in a comparison of what the policies see
- **THEN** the report names the draw and withholds the pair, because the two policies need not have met the same events
- **AND** each side's own scores remain available

#### Scenario: A second difference changes the problem
- **WHEN** a physical rule, write permission, vision range, external draw, evaluation cap or selected measure differs, or the common inputs cannot be established
- **THEN** the report identifies the mismatch and withholds a paired claim
- **AND** any independently valid scores remain available as separate results

### Requirement: Expose what stands behind a score
Each comparison SHALL identify both source runs, effective training seeds, checkpoint identities, retained work and update counts, interruptions, evaluation seeds and ordered world episodes. It SHALL state the measure, units, sign of the difference and eligible population.

#### Scenario: Repeated play of one learner
- **WHEN** one checkpoint is evaluated repeatedly against another
- **THEN** the report distinguishes the number of independently trained policies from repetitions of each policy and discloses zero-update policies

#### Scenario: Missing observations
- **WHEN** a selected measure has no eligible sample on one side for a paired episode
- **THEN** the report identifies the exclusion, keeps both sample counts and calculates no difference from a fabricated value
- **AND** no aggregate paired estimate is reported when no valid pairs remain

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
