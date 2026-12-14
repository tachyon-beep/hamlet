# Learner declaration

Every level requires one wrapped `learner:` declaration. It controls how the
selected [brain](brain.md) learns, without changing its network or weight layout.
This example uses flat, uniform replay.

```yaml
learner:
  algorithm: {type: dqn, gamma: 0.99, double: true, target_sync_updates: 1000}
  optimizer:
    type: adam
    learning_rate: 0.0001
    adam_beta1: 0.9
    adam_beta2: 0.999
    adam_eps: 1.0e-8
    weight_decay: 0.0
    schedule: {type: constant}
  loss: {type: smooth_l1}
  replay: {type: uniform, capacity: 100000, batch_size: 256, min_size: 1000}
  update: {train_frequency: 4, max_grad_norm: 10.0, sequence_length: null}
  behaviour: {type: epsilon_greedy, start: 1.0, end: 0.01, decay: 0.995}
```

- `algorithm`: DQN is the only member. `double` selects the online network for
  successor action selection. Target synchronization counts optimizer updates, not episodes.
  `gamma` is also the discount of the level drive's potential shaping terms
  ([drive](drive.md) §6.6), which the compiler binds from here.
- `optimizer`: every branch requires `learning_rate`, `weight_decay` and
  `schedule`. `adam` and `adamw` take `adam_beta1`, `adam_beta2`, `adam_eps`.
  `sgd` takes `sgd_momentum`, `sgd_nesterov`. `rmsprop` takes
  `rmsprop_alpha`, `rmsprop_eps`. Schedules advance once per optimizer update.
  Choose `constant`, `step_decay` with `step_size` and `gamma`, `cosine` with
  `t_max` and `eta_min`, or `exponential` with `gamma`. A cosine schedule's
  floor cannot exceed the initial learning rate.
- `loss`: `mse`, `smooth_l1`, or `huber` with `huber_delta`.
- `update`: train every `train_frequency` vector ticks, clip gradients to
  `max_grad_norm`, and declare a positive `sequence_length` for recurrent
  replay or explicit null for a flat brain.
- `behaviour`: `epsilon_greedy` multiplies epsilon by `decay` at each completed
  batch episode and floors at `end`, which cannot exceed `start`.

## Replay

| `type` | Additional fields |
| --- | --- |
| `uniform` | None |
| `prioritized` | `priority_alpha`, `priority_beta`, `priority_beta_annealing`, `sampling_mode` |
| `sequential_uniform` | `sequence_mode`, `retention_mode`, `sequence_objective` as a string |
| `sequential_prioritized` | The priority fields, `sequence_mode`, `retention_mode`, and a tagged `sequence_objective` |

Every variant requires `capacity`, `batch_size` and `min_size`. Warmup
(`min_size`) must fit within capacity. Flat uniform replay draws without
replacement, while sequential uniform replay draws with replacement.
Prioritized sampling declares `successive_without_replacement` or
`independent_with_replacement`. A without-replacement batch needs at least
`batch_size` sampleable units. With replacement it may exceed capacity. Recurrent
sequence mode is `fixed_full` or `adaptive_prefix`. Retention is
`whole_episode` or `transition_tail`. The sequence objective is `window_mean`
or `anchor_transition`. In sequential prioritized replay, declare the
objective as a mapping with `type`. Only `window_mean` also takes
`priority_reduction` (`max_abs` or `mean_abs`).

Flat prioritized replay uses the run seed for its own NumPy generator. Direct
Python callers of `PrioritizedReplayBuffer` supply both `sampling_mode` and
`rng` (a `numpy.random.Generator`). The buffer copies the generator state.
Both `sample` and `sample_batch` advance that copy, which the checkpoint
stores so the next draw is reproducible on resume.

Extra fields, including fields from other branches, are refused. Flat capacity
must retain one vector tick's worlds. Compile checks the declared horizon,
episode time limit, update cadence and replay geometry for a possible learner
update. Completed recurrent lanes enter replay **after** learning on the
ending tick, so that tick cannot train on their rows.

The full declaration contributes to `learner_hash`, a resume gate. See [run](run.md)
for runtime bounds and [evaluation](evaluation.md) for measurement (meant to be held out,
q56; not built yet: evaluation reuses the training roster).
