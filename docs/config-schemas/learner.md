# Learner declaration

Every level requires one wrapped `learner:` declaration. It controls how the
selected [brain](brain.md) learns, without changing its network or weight layout.
This example uses flat, uniform replay.

```yaml
learner:
  intrinsic: {strategy: none}
  reward_transform: {type: none}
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

## When can the first update happen?

`train_frequency` counts vector ticks across batch boundaries. One tick
contributes one transition per live world. The learner needs a scheduled
tick with enough eligible rows for `min_size` and enough sampleable units
for the declared sampling method. The flat buffer admits the current tick
before that check. Sequential replay admits completed lanes afterwards.
Fixed-length windows must fit inside one recorded episode.

For example, four live worlds with a minimum and batch size of eight and an
update every four ticks collect eight rows by tick two. The first update can
run at tick four. A budget of five live transitions retains one tick and
four rows. It leaves one transition unused. Read the
[launch receipt](run.md#what-a-save-represents) to distinguish warm-up, a
missed update tick, a short episode and a discarded attempt. See also
[impossible training objectives](../compiler-diagnostics.md#training-feasibility).

## Curiosity

Set `learner.intrinsic` to `{strategy: none}` to disable curiosity. Otherwise
declare all of the fields below, plus only the blocks for the chosen strategy.
Each level inherits a whole pack learner or supplies a complete replacement.

| Field | Meaning |
| --- | --- |
| `base_weight` | Fixed coefficient in [0, 1] |
| `weight` | Numeric expression over the successor, such as `'1.0'` or `'where(energy >= 0.2, 1.0, 0.0)'` |
| `initial_weight` | Nonnegative initial runtime multiplier |
| `scope` | `shared` for one provider across worlds or `per_world` for one per world |

| `strategy` | Required blocks |
| --- | --- |
| `rnd` | `rnd_config: {feature_dim, learning_rate, predictor_batch_size}` |
| `adaptive_rnd` | `rnd_config` and `adaptive_config` as below |
| `icm` | `icm_config: {feature_dim, hidden_dim, learning_rate, inverse_weight, forward_weight, predictor_batch_size}` |
| `count_based` | `count_config: {quantization_width, max_entries}` |

All three fixed weight fields (`base_weight`, `initial_weight` and any
`min_weight`) must be finite in float32. Explicit zero is allowed. Tiny
positive settings that would become zero are refused.

The [reward program](drive.md#2-semantics) checks the weight expression
against each level. Set `drive.novelty: live` to include novelty on every
live transition or `drive.novelty: continuing` to exclude a selected stop.
The provider output is multiplied by runtime scale, `base_weight` and
`weight`. Final `drive.delivery` consumes that realised payment once. The
[brain](brain.md#bind-a-reward) names the effective drive by ID.

### Changing curiosity

A [transfer](brain.md#read-the-plan-before-installation) accepts any change
to these settings and reports it. The new run's curiosity starts untrained.
To resume a run, keep the settings as they are.

### Curiosity under partial vision

Providers read the whole observation, including which rows are present. Under partial vision, an object
entering or leaving view changes many inputs at once and can look novel. A worker might earn curiosity by
stepping back and forth across the edge of its sight. This has not been measured.
`Brain/Token/Presence_Flips_Mean` counts these changes for token-set brains, but nothing yet relates them to
the bonus.

### Annealing

For an adaptive learner, select a [progress measure](measures.md#measure-progress)
on the level. For example, to reduce exploration after sustained success, use
a success rate with `better: higher` and the following learner fields.

```yaml
intrinsic:
  strategy: adaptive_rnd
  scope: per_world
  base_weight: 0.1
  weight: '1.0'
  initial_weight: 1.0
  rnd_config: {feature_dim: 128, learning_rate: 0.0001, predictor_batch_size: 32}
  adaptive_config:
    measure_window: 20
    target: 0.8
    threshold: 0.1
    decay_rate: 0.995
    min_weight: 0.01
```

Each eligible world completion contributes one sample. A shared provider
consumes samples in accepted lane order at batch completion, even when
worlds finish on different ticks. A private provider sees only its own world. Once the
last `measure_window` samples fill the window (at least two), anneal if both
conditions hold.

- The sample variance, using divisor `n − 1`, is strictly below the positive
  `threshold`.
- The mean strictly beats `target` in the measure's direction. A lower-is-better
  measure such as fuel consumed requires a mean below the target.

Each qualifying sample multiplies the runtime weight by `decay_rate` (strictly
between 0 and 1), with a floor of `min_weight` in [0, 1] no greater than
`initial_weight`. The target is in the units of the individual samples.
The episode cap does not rescale it. A checkpoint carries each provider's
window and current weight. On resume the loader replays the latest completion
in accepted world order from the saved pre-completion window and weight.
It verifies the resulting window and weight before training continues.

### Provider scaling

Choosing a provider also chooses its novelty scale. ICM returns half the
mean squared forward prediction error in feature space. RND returns the mean
squared prediction error divided by its running root mean square (RMS) plus
`1e-8`. Training includes the current observations in that RMS. With frozen
statistics and no earlier samples, RND returns its raw error. Adaptive RND
uses the same provider scale and also changes the runtime weight.

On four fixed CPU transitions with seed 87, four features and no predictor
updates, the same `0.25 × 0.5 × 0.5` multiplier produced these means.

| Provider | Raw novelty | Provider output | Delivered bonus |
| --- | ---: | ---: | ---: |
| ICM | 0.12179136 | 0.12179136 | 0.00761196 |
| RND | 0.01002615 | 0.94195616 | 0.05887226 |

These numbers describe the fixture. The ratio changes with observations,
network weights and RND history. The ledger's `provider_intrinsic_raw` is
the **provider output** before the three weights. Reproduce the comparison
and its frozen restore checks with

```sh
uv run pytest -n 0 --no-cov -s tests/test_townlet/regressions/bac/test_novelty_scaling.py
```

## Reward transforms

`learner.reward_transform` is required. It changes the immediate reward
used to build each DQN or Double DQN target, before the discounted successor
value is added. Replay, per-term ledgers, training returns, live views and
evaluation retain the delivered reward. For example, clipping 3 to 2
here still records 3. Setting `drive.delivery: "clamp(combined, -2.0, 2.0)"`
on a combined amount of 3 records 2 and shows an adjustment of −1.
See the [worked comparison](drive.md#67-cap-delivery-or-the-training-target).

| Declaration | Target reward for delivered reward `r` |
| --- | --- |
| `{type: none}` | `r` |
| `{type: clip, min: -2.0, max: 2.0}` | Clamp `r` to the ordered finite float32 bounds |
| `{type: running_scale, min_scale: 1.0e-8}` | `r / max(min_scale, sqrt(sum_squares / count))` with a positive floor |

For running scaling, one learner accumulates the uncentred sum of squares
in float64 and the sample count. All targets in one optimizer update use
one scale including that batch. Count each sampled reward, including repeated
draws and real recurrent prefix rows. Exclude padding. Importance weights and
loss masks do not alter the scale. A successful update commits the statistics.
Exact resume restores them. A practice plan declares whether each stage change
keeps the scale or restarts it. After a restart, the next update's own rewards
begin the new scale. Only `retain_compatible` keeps the receiver’s
scale across transfer. `fresh_target` and direct token-weight transfers
start a new scale. The donor’s statistics stay with the donor.

A [transfer](brain.md#transfer-a-trainable-policy-inside-hamlet) refuses a
changed target transform. It also refuses a changed discount where the drive
pays a potential, and a changed day length where a drive term depends on it.
The donor checkpoint must agree with its compiled transform.

For example, a first batch containing only `−7` gives target rewards of `−7`,
`−2` and `−1` under the three policies above. Nonlinear clipping can change the
incentives of a potential-shaped task. Use `none` to preserve the original
target semantics.

## Replay

Every retained transition keeps its original delivered reward. Sampling
also returns the eligible value, realised weight, contribution and firing
flag for each named term, plus potential entries and the novelty and
delivery inputs. The learner still trains on the original delivery with
its declared learner transform. To investigate a different weighting, use
the saved eligible value. A term worth 5 at weight 0 keeps its value and
can be assessed at weight 2. An ineligible term stays distinguishable.

Each row also carries the delivered amount with the original components.
On restore Hamlet compares it with the learning row, including for a cap.
Two ordered float32 additions recover the subtotal. Subtract that from
delivery at float64 precision to read the authored adjustment. No new
world step, novelty update or evaluation of the delivery expression is needed.

The extra payload is `4 × (4T + P + 9)` bytes per real transition for
`T` terms including `P` potentials. For three ordinary terms, 10,000
rows reserve 840,000 extra bytes. A recurrent sample pads these columns
alongside the other inputs. Use the sequence lengths to identify real
rows. The loss mask can select fewer rows than the sequence contains.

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

### Examples from earlier practice stages

Every retained example records the practice stage it was collected in, and
keeps it with its payment and evidence until capacity evicts it. Without a
practice plan the stage is always 0 and replay draws from everything.

With a plan, the author's eligibility rule decides which collection stages
the active stage may learn from. A change of stage applies from the next batch.
Excluded examples stay in replay and still count towards capacity. A later
stage, including a retreat, can admit them again. `min_size` and batch
readiness count eligible examples. A draw treats the eligible examples as
the whole population, so its probabilities and weights ignore the rest.
Recurrent windows stay inside one episode and take that episode's stage.

If nothing retained is eligible, Hamlet makes no update and spends no random
draw. The learning rate schedule and target synchronisation wait with it.
Prioritized beta follows completed episodes and keeps annealing. The missed
training ticks are not repeated. A run that ends without an update names the
eligibility rule when that is the cause.

For prioritized replay the author's priority rule runs once per stage change
over every retained priority, eligible or not. It also maps the running
maximum, as an example of the new stage. The new maximum is the larger of that
result and the mapped priorities. A rule that gives a priority that is not
finite and positive is refused, and replay stays as it was. Flat prioritized
replay stores float32 priorities, so there the result must also be positive
and finite in float32.

Recurrent replay gives a window its own priority when its sequence length is
first drawn, or when eviction shortens its context. Each retained episode
therefore also keeps a starting priority, the running maximum when it was
collected, and the rule maps that too. Once a rule has moved any priority, a
window that enters late starts at its episode's value. A change made before
the first draw then counts as much as one made after it. Until a rule moves
something, a late window starts at the current maximum, as it does without a
plan.

Curiosity trains from its own recent observations. The replay rule does not
restrict them.

The stage costs 4 bytes per flat row, or one integer per recurrent episode.
Flat uniform draws find the eligible rows from the retained runs of one stage
without scanning the rows. Flat prioritized draws copy only the eligible
priorities. Recurrent draws visit the retained episodes, as they do without a
plan. A priority rule visits each retained priority once per stage change,
and one starting priority per recurrent episode.

Extra fields, including fields from other branches, are refused. Flat capacity
must retain one vector tick's worlds. Compile checks the declared horizon,
episode time limit, update cadence and replay geometry for a possible learner
update. Completed recurrent lanes enter replay **after** learning on the
ending tick, so that tick cannot train on their rows.

The full declaration contributes to `learner_hash`, a resume gate. See [run](run.md)
for runtime bounds and [evaluation](evaluation.md) for measuring a policy on
the experiment's held-out worlds.
