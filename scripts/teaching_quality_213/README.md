# Teaching-level check for issue #213

These scripts run hand-authored policies on the real compiled worlds of `L0_5_dual_resource`
and `L1_full_observability` and compare them with always waiting. They train nothing and
load no checkpoint. Findings are in
[`docs/experiments/teaching-quality-213.md`](../../docs/experiments/teaching-quality-213.md).

All results here are **CPU-only**. Nothing was run on CUDA.

## Declared before the held-out run

This section was committed before any scripted policy ran on the held-out cohort.

- **Cohorts.** `heldout` is the study's evaluation cohort: worlds `eval0` and `eval1`,
  evaluation seed 1042, ten episodes each from episode sequence 1, the level's 1,000-step cap.
  `dev` is the level's training roster (`w0` to `w7`) with its training seed 42, two episodes
  each. The policies were written and tried on `dev` only.
- **Harness check.** Before this commit the harness ran only WAIT and the uniform baseline
  on `heldout`. Both matched the study's recorded lengths, returns, WAIT shares and
  low-energy step counts on both levels.
- **Primary policy.** `priority`, on both levels, with the thresholds in
  `policies.py` (`_BASE`). It uses only SLEEP, EAT, WORK and DOCTOR, so the two levels
  get the same policy.
- **Variants, all reported.** `priority_home`, `nearest`, `priority_low`, `priority_high`,
  `sleep_only`, `bed_camper`, and on L1 only `priority_extended`.
- **Probes, not candidates.** `probe_one_move`, `probe_walk_to_bed`,
  `probe_sleep_on_arrival`, `probe_one_timed_sleep`. Each departs from WAIT once.
- **Comparison.** Per world and episode, policy minus WAIT on the same start: steps
  (the study's `episode_length` measure) and extrinsic return (the study's return).
  Report wins, ties, losses, the mean and the median difference.
- **No changes after the first `dev` run.** The policies ran as first written. No
  threshold was tuned.

## Files

| File | Role |
| --- | --- |
| `harness.py` | Builds the evaluator's held-out world without a checkpoint, runs one policy, records each world and episode. |
| `policies.py` | The scripted policies and probes. Each reads one observation row and its legal-action mask. |
| `run.py` | Runs every policy for one level and cohort and writes one JSON file. |
