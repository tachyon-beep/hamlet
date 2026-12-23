# Zyjkl, file by file

[Zyjkl](../../configs/reference/zyjkl/) is the small pack that [Write a pack](README.md) starts from. This page
shows each file as it ships and explains each part. The pack has four files.

| File | Declares |
| --- | --- |
| [`groups.yaml`](../../configs/reference/zyjkl/groups.yaml) | The agent and what it carries |
| [`world.yaml`](../../configs/reference/zyjkl/world.yaml) | The name, the space, the actions, the ending, the reward and the scores |
| [`machinery.yaml`](../../configs/reference/zyjkl/machinery.yaml) | The brain, the learner and the evaluation |
| [`levels/L0/level.yaml`](../../configs/reference/zyjkl/levels/L0/level.yaml) | The settings and the run for the one level, `L0` |

## `groups.yaml`: who is in the world

```yaml
groups:
  version: "1.0"
  traits: {}
  member_traits: {}
  groups:
    - name: agent
      kind: agent
      capacity: 1
      identity: observed
      members:
        - id: zyjkl
          type: scalar
          lifetime: episode
          expression: null
          initial_value: 0.0
          bounds: [0.0, 10.0]
          readable_by: [engine, agent]
          writable_by: [engine]
          exposed_to: [agent]
          semantic_type: custom
          normalization: {kind: minmax, clip: true, min: 0.0, max: 10.0}
```

The agent starts each episode with `zyjkl` at 0, and the engine holds it between 0 and 10. `exposed_to: [agent]`
lets the brain see it, and `normalization` scales what the brain sees to a range of 0 to 1. See
[groups](groups.md) and [variables](variables.md).

## `world.yaml`: the rules of the game

The first part names the experiment and says that there is no space. `affordances` (places to interact with)
and `variables` (state that belongs to the world, such as a clock) are required, so this pack
declares them empty.

```yaml
experiment:
  version: "1.0"
  experiment_name: zyjkl
  metadata: {name: Zyjkl, description: Push the only meter to ten.}

stratum:
  substrate: {type: aspatial, aspatial: {}}
  temporal_support: disabled
affordances: {version: "1.0", traits: {}, affordances: []}

variables:
  version: "1.0"
  traits: {}
  declarations: []
```

See [experiment](README.md#experiment) and [stratum](README.md#stratum) for their fields.

```yaml
actions:
  version: "1.0"
  labels: {preset: gaming}
  custom_actions:
  - name: PUSH
    description: Add one to zyjkl
    when: "true"
    source_affordance: null
    commands: []
    writes:
    - {variable_id: zyjkl, expression: "zyjkl + 1.0", condition: null, composition: overwrite,
       phase: after_interactions, priority: 0, clamp: null, telemetry_label: push}
```

`when` decides whether the action is legal. Each write names a variable and the expression that gives its new value.
See [enabled actions](enabled_actions.md) for the action fields, [rules](rules.md#field-reference) for the
write fields and [expressions](expressions.md) for what you can put in the quotes. An action that does nothing,
such as waiting, has `commands: []` and `writes: []`.

```yaml
terminals:
  stops: [reached_ten]
  conditions:
  - {id: reached_ten, when: "zyjkl >= 10.0"}
drive:
  id: reward
  novelty: continuing
  delivery: "combined"
  extrinsic:
  - {id: goal, kind: terminal, weight: "1.0", terminal: reached_ten, when: "true", value: "1.0"}
  shaping: []
```

`terminals` names the event and says that it ends the episode. [`drive`](drive.md) pays for it. An
[ending](terminals.md) pays nothing unless the drive has a term for it.

```yaml
measures:
  reached:
    source: {terminal: reached_ten, stat: rate}
    aggregate: {over: worlds, by: mean}
    perspective: actor
    select: "true"
    better: higher
    empty: null
  ticks:
    source: {episode: live_transitions, stat: final}
    aggregate: {over: worlds, by: mean}
    perspective: actor
    select: "true"
    better: lower
    empty: null
```

[Measures](measures.md) are your questions about the result. Here `reached` is the fraction of worlds that got to
ten and `ticks` is how many actions an episode took. The agent never observes them. See
[what each part is for](README.md#what-each-part-is-for) for how a measure can affect training.

## `machinery.yaml`: how it learns

```yaml
brain:
  reward: reward
  description: Small feedforward policy for a single decision maker
  encoder: {type: flat_mlp, hidden: [16], activation: relu, dropout: 0.0, layer_norm: false}
  memory: {type: none}
  head: {type: q, hidden: [], activation: relu, layer_norm: false, dropout: 0.0}
learner:
  intrinsic: {strategy: none}
  reward_transform: {type: none}
  algorithm: {type: dqn, gamma: 0.95, double: true, target_sync_updates: 10}
  optimizer:
    type: adam
    learning_rate: 0.02
    weight_decay: 0.0
    schedule: {type: constant}
    adam_beta1: 0.9
    adam_beta2: 0.999
    adam_eps: 1.0e-08
  loss: {type: smooth_l1}
  replay: {type: uniform, capacity: 256, batch_size: 8, min_size: 8}
  update: {train_frequency: 1, max_grad_norm: 5.0, sequence_length: null}
  behaviour: {type: epsilon_greedy, start: 1.0, end: 0.2, decay: 0.95}
```

The [brain](brain.md) is a small network. Its `reward` must match `drive.id`. The [learner](learner.md) trains it.
You can copy both into your own pack and tune them later.

```yaml
evaluation_worlds:
  world_ids: [eval0, eval1]
evaluation:
  baselines:
    random: {kind: uniform_legal}
  seed: 1042
  epsilon: 0.0
  policy_mode: greedy_eval
  reward_metric: extrinsic
  curiosity_initialization: fresh
  curiosity_update_policy: read_only

effects:
  version: "1.0"
  traits: {}
  # Starting values for what one world may run before the step fails. Change them to suit your pack.
  execution_limits:
    max_work_per_world_tick: 100000
    max_pending_per_world: 10000
    max_delay_ticks: 1000
    max_cascade_depth: 10
  effect_definitions: []
```

[Evaluation](evaluation.md) uses worlds and a seed that training never sees. A pack needs
[`effects`](effects.md) when it runs commands, because that declaration carries the
[execution limits](effects.md#execution-limits). Zyjkl runs none, so the declaration is there for you to build on.

## `levels/L0/level.yaml`: one level

```yaml
level:
  progress_measure: reached
  active_vision: global
  vision_range: null
  active_temporal: false
  day_length: null
  episode: {time_limit: 50}
  enabled_affordances: []
  enabled_actions: {custom: [PUSH]}

run:
  identity: {seed: 42, worlds: 1, episodes: 2}
  envelope: {checkpoint_interval: 2, recording: null, output_subdir: L0}
```

[`level`](declarations.md#level-settings) turns on the PUSH action, stops an episode after 50 ticks and tracks
progress with `reached`.
[`run`](run.md) asks for one world and two episodes with seed 42.

## What a training run shows

If you train the pack without changing it, the log shows `Live transitions: 10` and `Reward: 1.00` for the first
episode. The learner waits for eight transitions (`replay.min_size`), then updates on every tick, so the
`Training receipt` line reports 13 `optimizer_updates` for the 20 ticks of the two episodes.

The agent has one legal action, so this shows that the pack and the learner run. It shows nothing about learning a
preference. [Add a choice](README.md#add-a-choice) for that.
