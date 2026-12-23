# Design

## Context

[`compare_runs.py`](../../../scripts/compare_runs.py) calls `evaluate_policy` without its `candidate` and `baseline` arguments, and detects a duplicate by file.

## Goals / Non-Goals

**Goals:** One command answers whether learning helped.

**Non-Goals:** Validation worlds, and choosing between several candidates.

## Decisions

### One option per side

Use `--a-policy` and `--b-policy` with `latest`, `candidate` or `baseline:NAME`, where the pack declares the name under `evaluation.baselines`. Require them, because the choice decides what the result means.

### Compare what plays, not files

Identify a side by its parameters together with its observation and action contract. Two runs can hold equal parameters and see different things, as an existing comparison test shows. A baseline is identified by its rule.

### How a side chooses is part of the treatment

Today the comparison requires equal policy mode, epsilon and draws. A baseline has its own mode and no epsilon, so it could never pair. Report those per side when either side is a baseline, and keep requiring them between two learners.

## Risks / Trade-offs

- [A training candidate looks like a fair winner] → The report keeps the in-sample label on how it was chosen, next to a held-out score.
