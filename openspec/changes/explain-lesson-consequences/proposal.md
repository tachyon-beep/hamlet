# Proposal

## Why

[Practice plans](../../../docs/config-schemas/practice.md) are new in 0.3.0. An author can change what a reward is worth between lessons without a word from the compiler, the list of affected readings leaves that reward out, and a lesson change that can never happen compiles in silence (G6, G15, G27 and K1 in the [gap analysis](../../gap-analysis-0.3.0.md)).

## What Changes

- List every reader of a practice setting, including rewards, curiosity weights and movement functions.
- Warn when a setting reaches a reward, a curiosity weight or movement, and name what that does to retained examples.
- Warn when a transition's condition cannot hold for the declared window or episode count.
- Say what a lesson change does to curiosity and exploration.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `practice-progression`: Adds complete readers, a warning for a changed payment, and a warning for a transition that cannot fire.

## Impact

The practice compiler, inspection, advisories, and the practice and CAC pages. No hash or training behaviour changes.

**Order.** Sixth. Independent.
