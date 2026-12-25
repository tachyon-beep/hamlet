# Write a pack

A pack is a folder of YAML files that describes an experiment: the world, the choices, the reward,
the brain and how it learns. You write no Python. On this page you copy a small pack, change it, give its
agent a choice and train it.

The other pages in this folder are the reference for each part, listed in the [index](#index-of-declarations).

## Copy a small pack

[Install Hamlet](../../CONTRIBUTING.md#setting-up) first, then run every command from the repository root.

```bash
mkdir -p packs
cp -R configs/reference/zyjkl packs/first
```

Zyjkl has one agent, one number called `zyjkl` and one action, PUSH, which adds one. At ten the
episode ends and pays a reward of 1.

## Check it

```bash
uv run python -m townlet.universe validate packs/first
uv run python -m townlet.universe check packs/first --level L0 --ticks 16 --seed 7
```

`validate` reads the whole pack and ends with `Validation succeeded`. `check` then plays random legal actions
for 16 ticks, one action per tick, and reports what happened. Look for these two lines.

```text
Measure reached=1.0 (last complete episode in 16 ticks from seed 7)
Measure ticks=10.0 (last complete episode in 16 ticks from seed 7)
```

The agent reached ten, and it took ten pushes. `check` also says `Never legal: INTERACT`. That is expected,
because this pack has nothing to interact with.

## Change one amount

Open `packs/first/world.yaml` and find this rule under `PUSH`. It makes the number grow.

```yaml
    - {variable_id: zyjkl, expression: "zyjkl + 1.0", condition: null, composition: overwrite,
       phase: after_interactions, priority: 0, clamp: null, telemetry_label: push}
```

`variable_id` names what changes and `expression` gives its new value. Replace `1.0` with `2.0`, so that each
push adds two. Save the file and run `validate` and `check` again. The number now reaches ten in half the time.

```text
Measure ticks=5.0 (last complete episode in 16 ticks from seed 7)
```

You can put any [expression](expressions.md) in the quotes. The other fields say when the change happens and how
it combines with other changes. The [rules reference](rules.md#field-reference) explains each one.

Once you have trained a pack, start a new run after you change a rule. A saved run continues only under the rules it
was trained on. The **Identity** column in
[declaration families](declarations.md#closed-declaration-families) shows which declarations must stay the same to
resume.

## Add a choice

With one legal action there is nothing to choose. The brain cannot do better or worse, so training this pack
would show nothing about what an agent learns to prefer.

Add a second action to `custom_actions` in `world.yaml`, straight after the last line of `PUSH`. Keep the spaces
at the start of each line.

```yaml
  - name: TRIPLE
    description: Multiply zyjkl by three
    when: "true"
    source_affordance: null
    commands: []
    writes:
    - {variable_id: zyjkl, expression: "zyjkl * 3.0", condition: null, composition: overwrite,
       phase: after_interactions, priority: 0, clamp: null, telemetry_label: triple}
```

`when` decides whether the action is legal, and `"true"` means always. `null` and `[]` say that the action belongs
to no place and runs no commands. See [enabled actions](enabled_actions.md) for every field.

A level chooses which actions its agent may use. If you run `check` now, it says `Never legal: TRIPLE`. Turn the
action on in `packs/first/levels/L0/level.yaml`.

```yaml
  enabled_actions: {custom: [PUSH, TRIPLE]}
```

Run `validate`, then `check` with two different seeds.

```bash
uv run python -m townlet.universe validate packs/first
uv run python -m townlet.universe check packs/first --level L0 --ticks 16 --seed 7
uv run python -m townlet.universe check packs/first --level L0 --ticks 16 --seed 2
```

Seed 7 gives `Measure ticks=3.0` and seed 2 gives `Measure ticks=4.0`. The actions are random, so the score now
depends on which ones come up.

The better action depends on the number. At 0, TRIPLE does nothing. At 6, it reaches ten at once and PUSH does
not. The quickest way takes three ticks. For example, PUSH, TRIPLE, TRIPLE goes to 2, 6 and 10, because the number
stops at its upper bound. An agent that only pushes needs five. An agent that only triples stays at 0 until the
level's limit of 50 ticks.

The reward is 1 however long it takes. The learner still has a reason to hurry, because `gamma: 0.95` in
`machinery.yaml` makes a later reward worth less to it.

## Fix a mistake

If you leave out `source_affordance`, `validate` names the file, the line and the field.

```text
Compilation failed: Stage 1: Parse pack declarations failed:
  - [LOAD_ERROR] /path/to/packs/first/world.yaml:28 - Invalid actions declaration (custom_actions[1].source_affordance): Field required
```

This is what you see if you misspell `initial_value` in `groups.yaml`.

```text
Compilation failed: Stage 1: Parse pack declarations failed:
  - [LOAD_ERROR] /path/to/packs/first/groups.yaml:15 - Invalid groups declaration (groups[0].members[0].inital_value): Extra inputs are not permitted
```

See [compiler diagnostics](../compiler-diagnostics.md) for the messages, warnings and hints.

## Train it

The pack ships with a run of two episodes, which only shows that it trains at all. Ask for more in the `run` block of
`levels/L0/level.yaml`.

```yaml
run:
  identity: {seed: 42, worlds: 1, episodes: 200}
  envelope: {checkpoint_interval: 200, recording: null, output_subdir: L0}
```

`checkpoint_interval` is the number of episodes between saves. See [run](run.md) for the other fields. Then train the pack.

```bash
uv run scripts/run_demo.py --config packs/first --level L0 --inference-port 8766
```

Training stops by itself after 200 episodes, usually in under a minute. The log shows the `Live transitions` (actions
taken) and the `Reward` of every tenth episode. The checkpoints, the metrics and a copy of the pack are in
`runs/L0/<date and time>/`. Each time you run this command, it starts a new run in a new folder.

If you leave the run at two episodes, Hamlet stops with an error that mentions `zero optimizer updates`. The learner waits
for eight actions before it learns anything (`replay.min_size` in `machinery.yaml`), and two short episodes may not supply
them.

The agent keeps trying random actions while it trains, so the log alone does not show what it learned. To find out,
compare the trained policy with random play in worlds it never trained in. Set `CHECKPOINT` to the newest `.pt` file in
your run's `checkpoints` folder.

```bash
evaluate=(uv run scripts/evaluate_policy.py --config packs/first --level L0 --checkpoint "$CHECKPOINT" --episodes 20)
"${evaluate[@]}" --output trained.json
"${evaluate[@]}" --baseline random --output random.json
```

Look for `ticks` in each file. In one trial with these settings on a CPU, the trained agent took the quickest route, 3 ticks, in
every episode. Random play averaged 4.6. No number of episodes guarantees that an agent learns, so make this
comparison for every pack you train. See [running a policy](evaluation.md#running-a-policy).

To watch a run, use the [live viewer](../manual/UNIFIED_SERVER_USAGE.md).

## What each part is for

| Part | What it is | Where you declare it | Who reads it |
| --- | --- | --- | --- |
| World state | What is true now, such as `zyjkl` | [`groups`](groups.md) and [`variables`](variables.md) | Rules, endings, rewards and measures. The agent observes only what `exposed_to: [agent]` shows it. |
| Reward | What the agent is paid for | [`drive`](drive.md) | The learner |
| Measure | Your question about the result, such as `reached` | [`measures`](measures.md) | You, a level's `progress_measure` and a `candidate` |
| Training choice | How the network learns and for how long | [`brain`](brain.md), [`learner`](learner.md), [`run`](run.md) and optional [`practice`](practice.md) | The trainer |
| Report | What happened in a check, a training run or an evaluation | Nowhere. The commands write it. [`evaluation`](evaluation.md) sets how a policy is scored. | You |

The agent never observes a measure. A level can name one as its progress measure, which can adjust
[curiosity](learner.md#annealing) and move a [practice plan](practice.md), and so change later training. A
[`candidate`](candidate.md) uses one to choose which model to keep, without changing training.

This level names `reached`. It has no curiosity, practice plan or candidate, so here the measures only report.

## Rules for every file

- **The top-level key says what a declaration is.** `drive:` is always the reward, whatever the file is
  called. One file can hold several declarations.
- **The folder says who it belongs to.** Files in `levels/<name>/` belong to that level. Everything else
  belongs to the whole pack.
- **Write out every setting that applies.** A missing required field is an error with a file and line, and so is
  a misspelled one. You may leave out optional declarations, some descriptions and fields that do not apply. Each
  page says whether an unused field is `null`, `[]`, `{}` or left out.

[Zyjkl, file by file](first-pack.md) explains every part of the pack you copied.

## Look inside the compiled pack

```bash
uv run python -m townlet.universe compile packs/first
uv run python -m townlet.universe inspect packs/first --level L0
```

| Command | What it does | What to look for |
| --- | --- | --- |
| `validate` | Compiles the pack and writes nothing | `Validation succeeded` |
| `compile` | Saves the compiled pack in `packs/first/.compiled/` | `Compilation succeeded` |
| `inspect` | Shows the compiled level | `PUSH (enabled, custom, interaction)` under `Action slots` |
| `check` | Plays random legal actions and reports anything odd | The `Measure` lines |

After any change, run `compile` before `inspect`.

## Add space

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

Validate, compile and inspect the pack.

```bash
uv run python -m townlet.universe validate packs/first
uv run python -m townlet.universe compile packs/first
uv run python -m townlet.universe inspect packs/first --level L0
```

The agent now stands in the middle of a 3 by 3 grid. `Action slots` lists `UP`, `DOWN`, `LEFT` and `RIGHT` as well
as your two actions. Moving uses a tick and leaves `zyjkl` alone, so random play takes longer to reach ten and may not
get there in the ticks you allow. For example, `check` with `--ticks 16 --seed 1` prints these lines.

```text
Terminal never fired: reached_ten (not observed in 16 ticks from seed 1)
Measure reached validated (no complete episode in 16 ticks from seed 1)
Measure ticks validated (no complete episode in 16 ticks from seed 1)
```

That is expected. It means that random play did not finish an episode. If an episode runs into the level's limit of
50 ticks first, `check` reports `Measure reached=0.0` and `Measure ticks=50.0`. Use a larger `--ticks` or another
seed to see more.

## Where to go next

- **Compare two rewards.** [Dispatch](comparison.md#try-the-dispatch-experiment) trains two agents that end up
  behaving differently.
- **Add places, objects and time.** The [reference packs](../../configs/reference/README.md) show a lunchbox, a
  workshop and a small economy. Zyjkl has no place, item, clock or timed effect.
- **Add levels.** A level can share the pack's declarations or
  [replace one whole](declarations.md#scope-and-discovery).

## Experiment

`experiment` names the pack. Every field is required and the declaration belongs to the whole pack.

| Field | Meaning |
| --- | --- |
| `version` | `"1.0"` |
| `metadata.name` | The title that `compile` and `inspect` print as `Universe` |
| `metadata.description` | What the experiment is for |

## Stratum

`stratum` says what kind of space the pack has. It belongs to the whole pack. The size, edges and walls go
in each level's [`arena`](declarations.md#level-arenas).

| Field | Meaning |
| --- | --- |
| `temporal_support` | `enabled` or `disabled`. A pack needs `enabled` to use a [`delay`](effects.md#delayed-work) or a calendar function such as `time_in_window`. For the calendar, a level also sets `active_temporal: true` and a `day_length`. With `disabled`, a level that sets `active_temporal: true` is refused. |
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
- [Compare two policies](comparison.md)
- [Query the compiler from Python](authoring.md), for editors and tools
- [Compiler diagnostics](../compiler-diagnostics.md)
- [Concept index](../concepts-index.md): how to write what an older version called something else
