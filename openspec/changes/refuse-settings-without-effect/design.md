# Design

## Context

The rules exist beside the holes. [`uniform` and `normal_dist`](../../../src/townlet/world/expression/functions.py) refuse the literals that [`sample`](../../../src/townlet/effects/executor.py) accepts, and `initial_value_params` already needs exact names. The parameter table is written twice, in [the schema](../../../src/townlet/config/effects_config.py) and [the command compiler](../../../src/townlet/effects/compiler.py).

## Goals / Non-Goals

**Goals:** One table of distributions. The same refusal for a draw written as a command or as an expression.

**Non-Goals:** New distributions, truncated draws, and removal of the clock switches, which the [clocks decision](../../../docs/architecture/DECISIONS.md#clocks-and-dates) covers.

## Decisions

### One table for distributions

Keep names, parameter domains and target types in one place that the schema, compiler and executor read. Reuse the uniform formula from the expression function, which already handles a wide span.

### Warn about slots, do not refuse

A rule may lower a slot later, so an initial value of 0 can be deliberate. Warn only when neither the initial value, the bounds nor any write can go below zero.

### Delete the name

`metadata.name` already names the universe. Using `experiment_name` as a label would add a consumer to justify a field.

## Risks / Trade-offs

- [Packs outside the repository use the loose forms] → The refusal names the correct form, and the migration tool lists the fields to settle.
- [Draw order changes for existing seeds] → Keep the number and order of draws for every valid command. Compare values within rounding, because the shared uniform formula uses double precision.
