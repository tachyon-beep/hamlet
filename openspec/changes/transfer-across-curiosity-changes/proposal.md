# Proposal

## Why

[q59](../../../docs/architecture/DECISIONS.md#q59) moved curiosity to the learner because it blocked transfer. It still does. Changing the curiosity predictor's learning rate alone refuses every action with `reward_mismatch` ([K2](../../gap-analysis-0.3.0.md#choices)), although curiosity is a training aid and says nothing about what the actions mean.

## What Changes

- Leave curiosity out of the check that decides whether a policy's scores still mean the same thing.
- Report a curiosity difference in the transfer report, with both settings.
- Treat a changed drive, reward transform, discount or day length as today.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `policy-transfer`: Adds that a curiosity change is reported and does not block.

## Impact

The reward identity used by transfer, the transfer report and the BAC and learner pages. Exact resume still checks curiosity.

**Order.** Ninth. Independent.
