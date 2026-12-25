# world-randomness Specification

## Purpose

Operators can reproduce each world’s decisions and simulation draws without interference from unrelated actions, batch positions or samples.

## Requirements

### Requirement: Independent policy selection
With a fixed policy, matching inputs, starting memory, effective seeds and execution conditions, decisions in checkpoint play and evaluation SHALL depend only on the relevant world’s own history and sampling events. Random masks, scores, actions and next memory SHALL remain bitwise identical under changes confined to another independent world.

#### Scenario: A neighbour takes one more turn
- **GIVEN** two held-out worlds using the same frozen checkpoint and Monte Carlo dropout
- **WHEN** only the first world runs for four turns instead of three before the next episode
- **THEN** the second world has identical policy draws, scores, first action and subsequent private state in its next episode
- **AND** the original checkpoint is unchanged

#### Scenario: Change batch order
- **WHEN** the same worlds appear in reverse row order under the same effective seeds and per-world histories
- **THEN** comparing by world ID yields identical draws, scores, actions and next memory
- **AND** padding or an inactive row consumes no eligible selection in another world

#### Scenario: Repeated Monte Carlo dropout samples
- **WHEN** a policy requests successive Monte Carlo dropout samples on the same observation with recurrent history reset for each request
- **THEN** each request uses a distinct dropout sampling event, and repeating the run reproduces that sequence
- **AND** epsilon exploration retains its existing per-world decision tick identity
- **AND** a greedy evaluation still disables dropout and no diagnostic read creates another selection

### Requirement: Independent command draw sites
At a fixed seed, world, accepted episode and tick, each independent command sample SHALL retain its draw when unrelated commands, files or rows change. The identity SHALL distinguish owners, hooks, invocations, operands and bound subjects. The rule applies to direct samples and random expressions in command pipelines.

#### Scenario: Add an unused sample
- **GIVEN** world zero runs ROLL then BED and world one runs BED twice
- **WHEN** the author appends an unused sample to ROLL and repeats the same decisions
- **THEN** the original ROLL draw and every BED draw match by world and event
- **AND** the result holds with no active effect declarations

#### Scenario: Nested and deferred commands
- **WHEN** an unrelated branch samples or an independent delayed effect fires before a retained draw
- **THEN** that retained draw matches its control for the same owner, subject, tick and invocation
- **AND** repeated genuine invocations remain distinct

### Requirement: Intentional dependencies are explicit
A named sample reused by several readers SHALL retain its one realised value. An intentionally shared sequence SHALL retain its declared scope and order. Isolation SHALL preserve the existing distinction between private state and intentionally shared learner or curiosity updates.

#### Scenario: Shared value and separate draws
- **WHEN** two rules reference one stored random result alongside two independent samples
- **THEN** both rules receive the same stored value and the independent samples retain separate identities
- **AND** inspection identifies any intentional shared sequence and its scope

#### Scenario: Learning across worlds
- **WHEN** worlds train a shared policy or use declared shared curiosity
- **THEN** the shared update can affect a subsequent choice or bonus
- **AND** with actions and shared inputs fixed, another world’s resources, simulation draws and private curiosity state remain unchanged

### Requirement: Recovery preserves draw position
At every supported save boundary Hamlet SHALL record or deterministically reconstruct the exact continuation, including live random state required by the execution contract. Incompatible state SHALL be rejected before installation. A rejected operation SHALL leave its protected random state intact.

#### Scenario: Continue after a completed episode
- **WHEN** a run resumes from a supported checkpoint under matching conditions
- **THEN** subsequent simulation draws, stochastic choices, learning updates and final learning state match the uninterrupted control exactly
- **AND** creating or inspecting the checkpoint leaves the running streams unchanged

#### Scenario: Refused admission
- **WHEN** a command or effect admission draws before a failure that rolls back the operation
- **THEN** its state and draw position return to the previous accepted boundary
- **AND** the next valid operation observes the same draws as a control without the rejected attempt

#### Scenario: Wrong stream identity
- **WHEN** the recorded random contract, required state or world binding is incompatible with the proposed continuation
- **THEN** restoration fails with a diagnostic identifying the mismatch and leaves the last valid save intact

### Requirement: Inspection names the item sequence

Inspection SHALL state that item placement and replacement timing share one random sequence for each world.

#### Scenario: An author adds a replacement rule

- **WHEN** the author inspects a level with item rules
- **THEN** the report names the shared sequence and the rules that draw from it
