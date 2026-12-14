# Evaluation declaration

Every level requires a wrapped `evaluation:` declaration. The compiler refuses
an evaluation seed equal to `run.identity.seed` and names both declarations.

```yaml
evaluation:
  seed: 1042
  epsilon: 0.01
  policy_mode: greedy_eval
  reward_metric: extrinsic
  curiosity_initialization: fresh
  curiosity_update_policy: reward_statistics_only
```

Every field is required. `epsilon` is in [0, 1]. Policy mode is `greedy_eval`
(inference mode) or `mc_dropout` (dropout active for evaluation). Choose a
reward metric from `extrinsic`, `intrinsic`, `shaping` or `total`. Curiosity
starts `fresh` or from a `source_snapshot`. The available update policies are
`reward_statistics_only`, `read_only` and `local_learning`.
The episode cap comes from `curriculum.episode.time_limit` unless explicitly
overridden for evaluation.

> **Not held out.** An evaluation runs on the checkpoint's own training roster
> (`src/townlet/demo/policy_evaluation.py`), so it scores a policy on the worlds it trained
> on. Ruling q56: each experiment declares one held-out world set, disjoint from training, that
> scores every run in it. That set is ruled but not built; nothing in this declaration names
> one.
>
> The `curriculum.episode.time_limit` above is the level's `curriculum` declaration, which
> ruling q46 folds into one `level.yaml` per level (not built yet).

The compiled `evaluation_hash` identifies the declaration and is not a learner
resume gate. Evaluation reports include the authored evaluation hash and the
identity of the actual settings used, including overrides. A report's `degraded` lists what the
evaluated level's brain cannot bind (the `degraded:` lines `compile` prints; `[]` when nothing),
and `scripts/evaluate_policy.py` repeats each line on stderr.

## Episode results

In `policy-evaluation-v8`, each entry in `worlds` covers one episode for one
world. `survival_steps` counts the steps it took, including the final step.
The first terminal to win in that world determines its result, even if other
worlds keep running or the terminal fires on the last permitted step.

| Ending | `end_reason` | `terminal_id` | `terminal_outcome` | `success` |
| --- | --- | --- | --- | --- |
| Authored success | `done` | Winning id | `success` | 1 |
| Authored failure | `done` | Winning id | `failure` | 0 |
| Time cap | `max_steps` | `null` | `null` | 0 |

`summary.success_rate` and `summary.failure_rate` each divide the number of
matching terminal outcomes by **all** world episodes. With one success, one
failure and two caps, both rates are 0.25. A cap counts in the denominator
without inventing a failure terminal.

During training, `get_stage_info` reports the latest committed episode's
`completion_reason`, `survival_time` in steps, `terminal_id`, `terminal_outcome`
and `success`. A recorded budget, checkpoint or shutdown cut has a duration
and a null score. On a clean mid-episode shutdown the runner discards the
open episode for replay, so the previous committed result stays in place.

TensorBoard's `Episode/Success` includes a zero for a cap and skips external
cuts. The duration fields `survival_rate`, `survival_baseline` and
`learning_progress` still describe counted episodes. Use `success` to
distinguish a win from a loss at the same step.
