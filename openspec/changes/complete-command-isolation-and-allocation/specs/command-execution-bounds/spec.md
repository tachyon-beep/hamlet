# Spec Delta

## Purpose

Keep the work a world can do in one tick finite, and make exhaustion attributable without publishing a partial step.

## ADDED Requirements

### Requirement: Provable cycles are refused before running

Hamlet SHALL follow every immediate lifecycle edge of a command program, including spawn, interruption, removal and reapplication hooks, and SHALL refuse on compilation and on reload any cycle that runs unconditionally within one tick. The diagnostic SHALL name each hook and command on the cycle.

#### Scenario: A merge hook schedules itself at delay zero

- **GIVEN** an effect with a merge reapplication policy whose interrupt hook reapplies the same effect with a zero delay
- **WHEN** the pack is compiled, or a compiled artifact containing it is loaded
- **THEN** Hamlet refuses the program and names the effect, the hook and the command that close the cycle

#### Scenario: A guarded loop is not provable

- **GIVEN** the same hook reapplies the effect only while a VFS value is positive
- **WHEN** the pack is compiled
- **THEN** compilation succeeds and the runtime limit governs that path

### Requirement: Cumulative work is limited per world and tick

Hamlet SHALL charge command dispatch, extra creation attempts, reapplications and delivery handoffs against one limit per world and tick across both drains of a step, including work already removed from the pending queue and work whose subject was cancelled at delivery. One world's consumption SHALL NOT reduce another world's allowance.

#### Scenario: Draining does not reset the count

- **GIVEN** a data-dependent chain whose single pending job schedules its successor each time it runs
- **WHEN** the chain exceeds the limit within one tick while never holding more than one pending entry
- **THEN** Hamlet stops the step at the limit

#### Scenario: Worlds keep separate allowances

- **GIVEN** two worlds, one running the exhausting chain and one ordinary program
- **WHEN** the step is attempted with the ordinary world alone and then beside the exhausting world
- **THEN** the ordinary world's charged work is identical in both runs

### Requirement: Exhaustion is attributable and publishes nothing

When the limit is exceeded, Hamlet SHALL fail the transition with the world, tick and call path, and SHALL NOT publish the step, a training example, a recording frame or a checkpoint derived from it.

#### Scenario: Diagnosed exhaustion

- **WHEN** the exhausting chain exceeds the limit at tick 7 in world 1
- **THEN** the error names world 1, tick 7 and the chain of scheduling sites
- **AND** the replay buffer, recorder and checkpoint store hold nothing from tick 7
