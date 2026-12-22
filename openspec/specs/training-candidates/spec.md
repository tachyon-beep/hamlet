# training-candidates Specification

## Purpose

Give authors a reproducible choice of training candidate without sacrificing the latest safe point for continuation.

## Requirements

### Requirement: Score the declared candidate

Hamlet SHALL evaluate an authored VFS selection rule over eligible training results at declared boundaries. The rule SHALL specify population, comparison scope, cadence, direction, ties and missing readings. The record SHALL identify the captured parameters, work, stage, measure, evidence and reason. Training evidence SHALL be labelled in-sample.

#### Scenario: The best score and a promotion coincide

- **GIVEN** selection at every accepted batch, a common criterion across tasks and less frequent periodic publication
- **WHEN** task A earns the best eligible score between periodic saves and advances the next practice to B
- **THEN** the candidate identifies the parameters captured at that boundary and attributes the evidence to A
- **AND** training continues in B without assigning A's score to B or substituting a later model

#### Scenario: No improvement

- **GIVEN** an author who keeps the earliest best candidate and skips missing readings
- **WHEN** a later eligible score ties and the next batch has no eligible score
- **THEN** the same candidate remains selected with its original evidence

### Requirement: Preserve selection and continuation independently

Publication and cleanup SHALL protect the selected candidate and latest safe continuation independently. Recovery SHALL reconcile both roles against the retained history. An incomplete publication SHALL neither replace a verified save nor make discarded evidence authoritative.

#### Scenario: A newer save scores worse

- **WHEN** training publishes a lower-scoring continuation after selecting an earlier candidate
- **THEN** the operator can inspect the earlier model and resume the later one with its own task, replay and counters
- **AND** retention of the earlier candidate confers no permission to resume it as the latest state

#### Scenario: Rewind across a selection

- **GIVEN** a saved candidate and a subsequent accepted improvement whose publication was interrupted
- **WHEN** restart restores the earlier safe boundary
- **THEN** the surviving selection and explanation agree with that boundary
- **AND** retrying the later work applies its selection at most once to the resumed history
