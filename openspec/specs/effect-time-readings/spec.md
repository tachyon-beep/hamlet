# effect-time-readings Specification

## Purpose

Let a VFS hook distinguish adjacent ticks throughout the supported lifetime of an effect, including after renewal.

## Requirements

### Requirement: Exact hook counters

Hamlet SHALL expose `elapsed_ticks` and `duration_remaining` as exact integers to effect hooks. Integer-result operations and integer comparisons SHALL preserve their values throughout the supported range. An unsupported result SHALL produce a located error before committing an incorrect outcome. Hook timing, real division, intensity semantics and access restrictions SHALL remain intact.

#### Scenario: Neighbouring long durations

- **WHEN** the same hook compares remaining ticks to the integer 16,777,216 on two effects with 16,777,216 and 16,777,217 ticks remaining
- **THEN** only the first value compares equal
- **AND** the same distinction holds for elapsed ticks, both after fresh compilation and after loading the compiled experiment

#### Scenario: A renewal keeps elapsed work

- **GIVEN** an effect has elapsed for 16,777,217 ticks
- **WHEN** renewal sets its remaining duration to three ticks
- **THEN** the next tick hook reads exactly 16,777,217 elapsed and three remaining before the normal decrement
- **AND** at natural expiry the final hook reads zero remaining and executes once

#### Scenario: Arithmetic exceeds the supported range

- **WHEN** an integer operation on a hook counter exceeds the supported range
- **THEN** Hamlet identifies the effect, expression and failing context and refuses the invalid result without wrapping or silently rounding it

#### Scenario: A renewed timer reaches the supported maximum

- **GIVEN** a renewed effect has accumulated the maximum supported elapsed count
- **WHEN** the next effects tick would increment it beyond that range
- **THEN** the transition fails with the effect, world and tick before committing an invalid counter, even if no later hook reads it
