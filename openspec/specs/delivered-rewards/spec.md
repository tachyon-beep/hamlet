# delivered-rewards Specification

## Purpose

Let each brain value a transition through VFS and preserve what it received and why, even when a learner later transforms its training target.

## Requirements

### Requirement: The brain owns its reward rule
Hamlet SHALL bind the authored reward function to the selected brain independently of physical rules, stopping and measurement. Ordinary, terminal and intrinsic eligibility SHALL be explicit. Inactive worlds SHALL receive zero.

#### Scenario: Opposite incentives for the same ending
- **WHEN** two brains value the same recorded collapse at −1 and +1 respectively under identical play
- **THEN** each receives its own declared reward and the event and collapse count agree

#### Scenario: Move a stop without changing ordinary pay
- **WHEN** the same alert on turn 500 earns an ordinary payment on every live transition and only one copy ends there
- **THEN** both receive that payment without duplicating its formula as a terminal term
- **AND** an author can instead exclude ordinary pay on the final transition, declare zero or add an explicit ending payment

#### Scenario: Once or while true
- **WHEN** a shared predicate first holds at 503 and remains true at 504
- **THEN** a rising-edge term pays once and a term conditioned on the current value can pay on both turns while play continues

### Requirement: The author controls the delivered total
A VFS expression SHALL determine delivery after the declared contributions, including learner novelty and shaping. Hamlet SHALL use the same realised inputs once and report any authored adjustment separately from rounding and learner target transformations.

#### Scenario: Three ways to pay for work
- **GIVEN** work earns 2, curiosity contributes 1, shaping is zero and the target has no future term
- **WHEN** the author compares additive delivery, a delivery cap of 2 and additive delivery with a learner-only cap of 2
- **THEN** the world, replay and delivered reports agree on 3, 2 and 3 respectively
- **AND** the learning targets are 3, 2 and 2, with an authored delivery adjustment of −1 only in the second case
- **AND** no extra novelty update or random draw occurs for delivery, inspection or reporting

#### Scenario: A potential is present
- **WHEN** the author applies a final calculation that can invalidate the policy guarantee of potential shaping
- **THEN** compilation and trainer pre-run identify the affected calculation and explain the risk without preventing the deliberate experiment
- **AND** the recorded potential contribution uses the learner’s discount and zero successor potential on a true terminal while a cap retains the successor potential

#### Scenario: A cap could conceal a fault
- **WHEN** an active term, intermediate sum or delivered amount is invalid
- **THEN** the run fails at the offending calculation even if a later transformation could produce a finite value
- **AND** an invalid expression excluded by a valid eligibility guard on another lane cannot cause that failure

### Requirement: Retained evidence supports individual terms
Hamlet SHALL preserve each retained transition’s delivered value, term identity, applicability and realised inputs sufficient to distinguish and revalue contributions without sampling the world again. This SHALL hold across flat and recurrent replay, uniform and prioritised sampling, and checkpoint recovery.

#### Scenario: Same payment from different sources
- **WHEN** one transition earned 1 from work and another earned 1 from rest
- **THEN** samples before and after reload identify which term fired and retain both original payments
- **AND** the recorded inputs suffice to calculate 2 and 1 if only work’s weight doubles

#### Scenario: A weight was zero
- **WHEN** an eligible term with value 5 has a declared weight of zero and a second term is ineligible
- **THEN** both contribute zero, but only the first retains an eligible value of 5
- **AND** the recorded data can reproduce a contribution of 10 at weight 2 without changing the original payment or sampling again

#### Scenario: Old or mismatched evidence
- **WHEN** the stored term identities or required contribution data disagree with the experiment
- **THEN** loading fails before installing misleading experience or changing a valid save
