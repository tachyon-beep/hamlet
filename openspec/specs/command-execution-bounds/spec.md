# command-execution-bounds Specification

## Purpose

Keep the work a world can do in one tick finite under limits the author declares, and make exhaustion attributable without publishing a partial step.

## Requirements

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

### Requirement: Execution limits are declared experiment settings

Every limit that can stop command execution SHALL be a declared setting of the experiment: the work per world and tick, the pending entries per world, the longest delay and the cascade depth. The pack SHALL supply each as a positive integer, editable without Python. Hamlet SHALL apply no undeclared value and SHALL refuse a value it cannot honour, stating the supported range and why.

#### Scenario: A missing limit

- **WHEN** a pack with command programs omits one of the execution limits
- **THEN** compilation fails at the declaration, names the missing setting and points to the documented starting values, and Hamlet supplies no value of its own

#### Scenario: Changing a limit without Python

- **GIVEN** a chain that exhausts a work limit of 1,000 at tick 7
- **WHEN** the author raises the declared limit to 5,000 and recompiles
- **THEN** the same chain runs past tick 7 under the new limit, and inspection shows 5,000 with its declaration site

#### Scenario: A value the engine cannot honour

- **WHEN** a declared limit is zero, negative, fractional or beyond the range the engine supports
- **THEN** compilation fails at the declaration and states the accepted range and the reason for it

### Requirement: Starters carry the starting values

Every starter, meaning a complete working configuration that authors copy or build from, SHALL declare the documented starting values for every execution limit as ordinary declarations. The engine SHALL NOT supply them.

#### Scenario: Building from a starter

- **GIVEN** an author copies a starter pack and adds a command program
- **WHEN** the pack is compiled without the author editing the limits
- **THEN** compilation succeeds with the starter's declared starting values, and inspection shows them as declared in the author's own pack

### Requirement: Declared limits are visible and identified

The compiled experiment, inspection and the pre-run report SHALL show each effective execution limit and where it was declared. Each value SHALL contribute to the compiled experiment's identity, the resume gate and the comparison inputs.

#### Scenario: Inspecting the limits

- **WHEN** an operator inspects a compiled level
- **THEN** each execution limit appears with its value and declaration site

#### Scenario: A limit is part of what was run

- **WHEN** two packs differ only in a declared execution limit
- **THEN** their compiled identities differ, a run from one cannot resume under the other, and a comparison between them reports the changed limit

### Requirement: Cumulative work is limited per world and tick

Hamlet SHALL charge command dispatch, extra creation attempts, reapplications and delivery handoffs against the declared work limit per world and tick across both drains of a step, including work already removed from the pending queue and work whose subject was cancelled at delivery. One world's consumption SHALL NOT reduce another world's allowance.

#### Scenario: Draining does not reset the count

- **GIVEN** a data-dependent chain whose single pending job schedules its successor each time it runs
- **WHEN** the chain exceeds the limit within one tick while never holding more than one pending entry
- **THEN** Hamlet stops the step at the declared limit

#### Scenario: Worlds keep separate allowances

- **GIVEN** two worlds, one running the exhausting chain and one ordinary program
- **WHEN** the step is attempted with the ordinary world alone and then beside the exhausting world
- **THEN** the ordinary world's charged work is identical in both runs

### Requirement: Exhaustion is attributable and publishes nothing

When the limit is exceeded, Hamlet SHALL fail the transition with the world, tick and call path, and SHALL NOT publish the step, a training example, a recording frame or a checkpoint derived from it.

#### Scenario: Diagnosed exhaustion

- **WHEN** the exhausting chain exceeds the limit at tick 7 in world 1
- **THEN** the error names world 1, tick 7, the chain of scheduling sites and the declared limit with its declaration site
- **AND** the replay buffer, recorder and checkpoint store hold nothing from tick 7
