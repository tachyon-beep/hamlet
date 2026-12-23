# Write a pack

A pack is a folder of YAML files that describes an experiment: the world, the choices, the reward,
the brain and how it learns. You write no Python. This page goes through one small complete pack, runs it,
then changes it. The other pages in this folder are the reference for each part, listed in
the [index](#index-of-declarations) at the end.

Three rules apply to every file.

- **The top-level key says what a declaration is.** `drive:` is always the reward, whatever the file is
  called. One file can hold several declarations.
- **The folder says who it belongs to.** Files in `levels/<name>/` belong to that level. Everything else
  belongs to the whole pack.
- **Write out every setting.** Leaving out a required field is an error with a file and line, and so is a
  misspelled one. When a setting does not apply, its page says whether to write `null`, `[]` or `{}`, or to
  leave the field out.

## Copy the smallest pack

[Install Hamlet](../../CONTRIBUTING.md#setting-up) first, then run these commands from the repository root.

```bash
mkdir -p packs
cp -R configs/reference/zyjkl packs/first
```

Zyjkl has one agent, one number called `zyjkl` and one action, PUSH, which adds one. At ten the
episode ends and pays a reward of 1. The pack has four files.

| File | Declares |
| --- | --- |
| [`groups.yaml`](../../configs/reference/zyjkl/groups.yaml) | The agent and what it carries |
| [`world.yaml`](../../configs/reference/zyjkl/world.yaml) | The name, the space, the actions, the ending, the reward and the scores |
| [`machinery.yaml`](../../configs/reference/zyjkl/machinery.yaml) | The brain, the learner and the evaluation |
| [`levels/L0/level.yaml`](../../configs/reference/zyjkl/levels/L0/level.yaml) | The settings and the run for the one level, `L0` |

### `groups.yaml`: who is in the world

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

### `world.yaml`: the rules of the game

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

[`experiment`](#experiment) and [`stratum`](#stratum) have their field lists below.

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
write fields and [expressions](expressions.md) for what you can put in the quotes.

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

[Measures](measures.md) are your questions about the result. The agent never sees them, though
a level can use one to track training progress. Here `reached` is the fraction of worlds that got to ten and
`ticks` is how many actions that took.

### `machinery.yaml`: how it learns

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

### `levels/L0/level.yaml`: one level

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

[`level`](declarations.md#level-settings) turns on the PUSH action and stops an episode after 50 ticks.
[`run`](run.md) asks for one world and two episodes with seed 42.

## Check it

```bash
uv run python -m townlet.universe validate packs/first
uv run python -m townlet.universe compile packs/first
uv run python -m townlet.universe inspect packs/first --level L0
uv run python -m townlet.universe check packs/first --level L0 --ticks 16 --seed 7
```

| Command | What it does | What to look for |
| --- | --- | --- |
| `validate` | Compiles the pack and writes nothing | `Validation succeeded` |
| `compile` | Saves the compiled pack in `packs/first/.compiled/` | `Compilation succeeded` |
| `inspect` | Shows the compiled level | `PUSH (enabled, custom, interaction)` under `Action slots` |
| `check` | Plays random legal actions and reports anything odd | `Measure reached=1.0` and `Measure ticks=10.0` |

After any change, run `compile` before `inspect`. `check` also says `Never legal: INTERACT`. That
is expected, because this pack has nothing to interact with.

A mistake looks like this. Here `initial_value` was misspelled in `groups.yaml`.

```text
Compilation failed: Stage 1: Parse pack declarations failed:
  - [LOAD_ERROR] /path/to/packs/first/groups.yaml:15 - Invalid groups declaration (groups[0].members[0].inital_value): Extra inputs are not permitted
```

See [compiler diagnostics](../compiler-diagnostics.md) for the messages, warnings and hints.

## Train it

```bash
uv run scripts/run_demo.py --config packs/first --level L0 --inference-port 8766
```

This trains for the two declared episodes, then stops by itself. It takes a few seconds. The log shows
`Live transitions: 10` and `Reward: 1.00` for the first episode. The learner waits for eight transitions
(`replay.min_size`), then updates on every tick, so the `Training receipt` line reports 13 `optimizer_updates`
for 20 ticks. The checkpoints, the metrics and a copy of the pack are in `runs/L0/<date and time>/`.

To watch a longer run, use the [live viewer](../manual/UNIFIED_SERVER_USAGE.md).

## What this pack does not teach

- **Learning.** The agent has one legal action, so there is nothing to choose and the brain cannot do better or
  worse. The next section adds a choice. [Dispatch](comparison.md#try-the-dispatch-experiment) trains two
  agents that end up behaving differently.
- **Space, objects and time.** There is no map, place, item, clock or timed effect. The
  [reference packs](../../configs/reference/README.md) show a lunchbox, a workshop and a small economy.
- **Several levels.** A level can share the pack's declarations or
  [replace one whole](declarations.md#scope-and-discovery).

## Change it

### Add a choice

Add this entry to `custom_actions` in `world.yaml`.

```yaml
  - name: HOLD
    description: Leave zyjkl alone
    when: "true"
    source_affordance: null
    commands: []
    writes: []
```

Then enable it in `level.yaml`.

```yaml
  enabled_actions: {custom: [PUSH, HOLD]}
```

Run `validate` and `check` again. With a random mix of the two actions, `ticks` is usually above 10. Two episodes are
too few to learn from. Raise `run.identity.episodes`, then
[compare the trained policy with random play](evaluation.md#running-a-policy).

### Add space

A pack with space needs four declarations: [`stratum`](#stratum) for the kind of space, [`arena`](declarations.md#level-arenas) for
its size and layout, [`movement`](movement.md) for how actions move the agent, and the
[function](functions.md) that `movement` names. Replace the `substrate` line in `world.yaml`.

```yaml
  substrate: {type: grid, grid: {topology: square, distance_metric: manhattan, diagonals: false}}
```

Then save this as `packs/first/space.yaml`.

```yaml
arena:
  structure_disclosure: whole_region
  max_structure_regions: 0
  axes: [{size: 3, boundary: clamp}, {size: 3, boundary: clamp}]
  blocked: []
  zones: {}
  placement: {resample: never, affordances: {}}
  spawn: {type: fixed, at: [1, 1]}
---
functions:
  version: "1.0"
  functions:
  - {name: standard_move, parameters: {move: vector}, returns: vector, writes: [], body: [{return: "move"}]}
---
movement:
  version: "1.0"
  attachments:
  - {commands: all, move: standard_move, after_move: null}
```

The agent now stands in the middle of a 3 by 3 grid and can also choose `UP`, `DOWN`, `LEFT` and `RIGHT`.

## Experiment

`experiment` names the pack. Every field is required and the declaration belongs to the whole pack.

| Field | Meaning |
| --- | --- |
| `version` | `"1.0"` |
| `experiment_name` | A name for this pack's runs, not empty |
| `metadata.name` | The title that `compile` and `inspect` print as `Universe` |
| `metadata.description` | What the experiment is for |

## Stratum

`stratum` says what kind of space the pack has. It belongs to the whole pack. The size, edges and walls go
in each level's [`arena`](declarations.md#level-arenas).

| Field | Meaning |
| --- | --- |
| `temporal_support` | `enabled` or `disabled`. A pack needs `enabled` to use a [`delay`](effects.md#delayed-work) or a calendar function such as `time_in_window`. For the calendar, a level also sets `active_temporal: true` and a `day_length`. |
| `substrate.type` | `aspatial`, `grid`, `gridnd`, `continuous` or `continuousnd` |
| `substrate.<block>` | The one settings block for that type, listed below |

| `type` | Space | Block | Fields in the block |
| --- | --- | --- | --- |
| `aspatial` | None | `aspatial` | None. Write `{}`. |
| `grid` | 2 or 3 axes of cells | `grid` | `topology` (`square` for 2 axes, `cubic` for 3), `distance_metric`, `diagonals` (`true` adds diagonal moves) |
| `gridnd` | 4 or more axes of cells | `gridnd` | `rank` (the number of axes), `topology: hypercube`, `distance_metric` |
| `continuous` | 1 to 3 axes without cells | `continuous` | `dimensions`, `movement_delta`, `interaction_radius`, `distance_metric` and, with 2 dimensions only, `action_discretization` |
| `continuousnd` | 4 or more axes without cells | `continuous` | The same, without `action_discretization` |

`distance_metric` is `manhattan`, `euclidean` or `chebyshev`. `movement_delta` is the length of one move and
`interaction_radius` is how close the agent must be to use something. Both are positive decimals such as `0.5`.
`action_discretization` has `num_directions` (at least 1) and `num_magnitudes` (at least 2, because the count includes
standing still). See [how they become actions](declarations.md#resource-estimates).

```yaml
stratum:
  substrate:
    type: continuous
    continuous:
      dimensions: 2
      movement_delta: 0.5
      interaction_radius: 0.8
      distance_metric: euclidean
      action_discretization: {num_directions: 8, num_magnitudes: 2}
  temporal_support: disabled
```

## Index of declarations

[Declaration discovery](declarations.md#closed-declaration-families) says where each one can go, how fragments
merge and which ones a resumed run must match.

| Declaration | Needed | What it describes | Page |
| --- | --- | --- | --- |
| `experiment` | Always | The pack's name | [Above](#experiment) |
| `stratum` | Always | The kind of space | [Above](#stratum) |
| `arena` | With space | Size, edges, walls, zones, placement and starting position | [Level arenas](declarations.md#level-arenas) |
| `movement` | With space | How each action moves the agent | [Movement](movement.md) |
| `groups` | Always | The agent, affordances and items, and what each carries | [Groups](groups.md) |
| `variables` | Always | State that belongs to the world, and the fields every variable has | [Variables](variables.md) |
| `functions` | Optional | Calculations that several places can use | [Functions](functions.md) |
| `actions` | Always | The pack's own actions | [Enabled actions](enabled_actions.md) |
| `action_labels` | Optional | Display names for actions, as `custom: {<action number>: <name>}` with the numbers that `inspect` lists under `Action slots` | This row |
| `affordances` | Always | What happens at each place the agent can use | [Affordances](affordances.md) |
| `items` | Optional | Objects that can be created, held and removed | [Items](items.md) |
| `items_appearance` | Optional | When and where items appear | [Items appearance](items.md#items-appearance-schema) |
| `effects` | With commands | Timed effects, the command language and its limits | [Effects](effects.md) |
| `rules` | Optional | What changes by itself on each tick | [Rules](rules.md) |
| `terminals` | Optional | Events, and which of them end an episode | [Events and stops](terminals.md) |
| `drive` | Always | The reward | [Drive](drive.md) |
| `measures` | Optional | The scores you read afterwards | [Measures](measures.md) |
| `brain` | Always | The network | [Brain](brain.md) |
| `learner` | Always | How the network trains, and curiosity | [Learner](learner.md) |
| `practice` | Optional | Stages that change with training results | [Practice](practice.md) |
| `candidate` | Optional | Which trained model to keep | [Candidate](candidate.md) |
| `evaluation_worlds`, `evaluation` | Always | Held-out worlds and how to score a policy | [Evaluation](evaluation.md) |
| `level` | In each level | The level's actions, places, vision, clock and time limit | [Level settings](declarations.md#level-settings) |
| `run` | In each level | Seed, worlds, episodes, checkpoints and recording | [Run](run.md) |
| `presentation` | Optional | How the viewer and videos show the pack | [Presentation](presentation.md) |

These pages are not about one declaration.

- [Expressions](expressions.md): the language inside quoted fields, with a table of every function
- [Compare two runs](comparison.md)
- [Query the compiler from Python](authoring.md), for editors and tools
- [Compiler diagnostics](../compiler-diagnostics.md)
- [Concept index](../concepts-index.md): how to write what an older version called something else
