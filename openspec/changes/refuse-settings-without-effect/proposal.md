# Proposal

## Why

An author can write five things today that compile and then do nothing, or do something else. The [gap analysis](../../gap-analysis-0.3.0.md#defects) reproduced each one (G1, G2, G3, G4, G10, G19, G21). They break [q25](../../../docs/architecture/DECISIONS.md#q25), which refuses what parses but never runs, and the [author-diagnostics](../../specs/author-diagnostics/spec.md) requirement that no option is ignored.

## What Changes

- Refuse `active_temporal: true` on a stratum that keeps no time.
- Give `sample` one exact parameter list per distribution. Refuse extra names and impossible values, and stop on a draw that is not finite.
- Refuse a `clamp` on `claim_if_free`.
- Define an empty numeric slot as one below zero, and warn when a slot can never be empty.
- Register the missing `fraction()` diagnostic, so a mistake inside an authored function keeps its file and line.
- Remove `experiment_name`, which nothing reads.
- **BREAKING** A pack that relied on any of these is refused. `experiment.yaml` loses one field. No pack in `configs/` or `examples/` uses `sample`, either claim or the clock mismatch.

## Capabilities

### New Capabilities

- `command-sampling`: What the `sample` command draws from, and what it refuses.

### Modified Capabilities

- `author-diagnostics`: Adds the clock mismatch and the rule that every refusal keeps its place.
- `slot-claims`: Defines an empty numeric slot, warns about slots that cannot be empty and refuses an unused `clamp`.

## Impact

Command schema and compiler, command executor, transition compiler, semantic checks, error registry, experiment declaration, the migration tool and the configuration references. Declaration and compiled versions move.

**Order.** First. It has no dependency, and changes 12 and 17 build on it.
