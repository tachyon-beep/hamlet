# Proposal

## Why

A [candidate](../../../docs/config-schemas/candidate.md) exists so that its result can be used, and it cannot enter a comparison. Neither can a baseline. CAC §6 says that a comparison matches the candidate, and nothing does ([G14](../../gap-analysis-0.3.0.md#partly-built)). Today the operator runs two evaluations and matches them by hand.

## What Changes

- Let each side of a comparison be a save's latest learner, its candidate, or a declared baseline.
- Record which policy played on each side.
- Treat a save's candidate and its latest learner as different policies when their parameters differ.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `paired-evaluation`: Adds candidates and baselines as sides, and lets two policies from one save be compared.

## Impact

`compare_runs.py`, its report and the comparison reference. Evaluation already plays all three.

**Order.** Eighth. Independent, and useful to the open teaching investigation.
