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
> (`src/townlet/demo/policy_evaluation.py:109`), so it scores a policy on the worlds it trained
> on. Ruling q56: each experiment declares one held-out world set, disjoint from training, that
> scores every run in it. That set is ruled but not built; nothing in this declaration names
> one. An episode record also says only `done` or `max_steps`
> (`src/townlet/demo/policy_evaluation.py:91`), not which terminal fired (part of the step B
> gate, q53).
>
> The `curriculum.episode.time_limit` above is the level's `curriculum` declaration, which
> ruling q46 folds into one `level.yaml` per level (not built yet).

The compiled `evaluation_hash` identifies the declaration and is not a learner
resume gate. Evaluation reports include the authored evaluation hash and the
identity of the actual settings used, including overrides. A report's `degraded` lists what the
evaluated level's brain cannot bind (the `degraded:` lines `compile` prints; `[]` when nothing),
and `scripts/evaluate_policy.py` repeats each line on stderr.
