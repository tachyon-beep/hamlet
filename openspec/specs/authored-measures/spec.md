# authored-measures Specification

## Purpose

Let operators describe or judge an outcome from a chosen perspective and see exactly which results contributed to a reported value.

## Requirements

### Requirement: Description does not imply ranking
Hamlet SHALL accept a descriptive measure with no preferred direction. Only a declaration that uses a measure for ranking or directed progress SHALL require an ordering. Reports SHALL distinguish elapsed transitions from a judgement of success or survival.

#### Scenario: Observe final health
- **WHEN** the author requests a final health reading without choosing a ranking
- **THEN** training, evaluation and authorised reports can display it without imposing a preferred direction, a survival label or a success rate

#### Scenario: A consumer needs direction
- **WHEN** an author selects an unordered reading for a progress calculation that requires improvement
- **THEN** compilation identifies the consumer and missing ordering at the declaration
- **AND** a separately declared lower-is-better measure can drive that calculation

#### Scenario: Two interpretations of the same event
- **WHEN** two authored VFS measures judge a saved outcome differently for two perspectives
- **THEN** both readings retain their own names, selection and values without changing the event, actions, reward or each other

### Requirement: Eligible populations are explicit
Hamlet SHALL use each world’s last committed sample including the final transition, apply the authored population filter and report the aggregation, eligible count, exclusions and declared empty result. Ineligible cuts and failures SHALL supply no progress sample.

#### Scenario: One saver in two results
- **WHEN** a worker saves on tick 10, another world reaches a 50-tick cap without saving and a third is interrupted by a budget
- **THEN** the saving rate is 1/2, the mean duration across eligible worlds is 30 and the duration among savers is 10
- **AND** the three reported sample counts are 2, 2 and 1 respectively
- **AND** the early saver’s reading stays fixed as the other worlds continue

#### Scenario: Nobody qualifies
- **WHEN** no eligible world passes the author’s filter
- **THEN** the declared empty result is shown with zero samples and cannot count as a real observation for progress or paired scoring

#### Scenario: The final step qualifies
- **WHEN** a worker saves on the last possible tick before the cap
- **THEN** the saving measure includes the worker once and duration includes that tick
