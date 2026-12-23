# Proposal

## Why

Three tools discard something that still works, or show one fact in two ways. A compile can report failure after it succeeded, one bad save stops the viewer from playing the good one, and a meter has two colours on one screen (G7, G8, G9, G17 and G18 in the [gap analysis](../../gap-analysis-0.3.0.md#defects)).

## What Changes

- Report a successful compile as a success when only the clean-up of an old file failed.
- Keep playing the previous policy when a new save cannot be served, and say so once.
- Use one colour rule for a meter everywhere in the viewer.
- Label the entropy tag as a score statistic.
- Show in `inspect` that item placement and timing share one random sequence.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `compiled-experiment`: Adds that clean-up cannot turn a published artifact into a failure.
- `training-observation`: Adds what happens when a new save cannot be served, and one appearance per reading.
- `world-randomness`: Adds the item sequence to inspection.

## Impact

The compiler's cache step, the live server's checkpoint path, one Vue component, one TensorBoard tag and the inspection report.

**Order.** Fifth. Independent and small.
