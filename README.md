# Townlet

[![Lint](https://github.com/tachyon-beep/hamlet/actions/workflows/lint.yml/badge.svg?branch=main)](https://github.com/tachyon-beep/hamlet/actions/workflows/lint.yml)
[![Tests](https://github.com/tachyon-beep/hamlet/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/tachyon-beep/hamlet/actions/workflows/tests.yml)
[![Config Validation](https://github.com/tachyon-beep/hamlet/actions/workflows/config-validation.yml/badge.svg?branch=main)](https://github.com/tachyon-beep/hamlet/actions/workflows/config-validation.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Deep reinforcement-learning environments written as configuration.**

Townlet turns an idea for a game mechanic into a trainable, reproducible RL environment without
any Python. You describe the world in YAML: its state, its space, what the agent can do, what
happens each tick, how an episode ends and what the agent is paid. The compiler checks that
description and freezes it into one hash-stamped `CompiledUniverse`. A vectorized PyTorch
runtime then trains agents on it, on CUDA when available and on CPU otherwise.

The product is the authoring. If a mechanic can only be expressed by editing Python, that is a
gap in the framework, and this README lists the known ones. The survival world in
`configs/default_curriculum` is a demonstration of what can be authored, not the thing being
built. It is written through the same door as any other pack.

> The repository is called `hamlet`; the Python package it ships is `townlet`. They are the same
> project.

## Project status

Townlet is **pre-release alpha**. The package version is still 0.2.0. This branch uses
the 0.2.1 configuration schema. The compiler and checkpoint loader reject
old formats. Use the [migration tool](scripts/README.md#migrate-020-packs-to-the-021-integration-schema)
to convert a copy of an older pack. Validate and recompile it, then start a fresh training run.

Every capability below carries one of four statuses:

| Status | Meaning |
| --- | --- |
| **Shipped** | In `src/townlet/`, covered by tests, and usable from a config pack. |
| **Partial** | In `src/townlet/`, with a stated limit. |
| **Intended** | Designed or part of the [vision](docs/vision.md), but not in the code. |
| **Unmeasured** | The mechanism exists, but the claim about its outcome has never been measured. |

The short version: the world half is broadly shipped, the brain is declarable as a network and
a learner, and checkpoints support resume and held-out evaluation. The live viewer draws
2-D grids and aspatial worlds only, and video export 2-D grids only. Several agents sharing one world, action filters for the
brain and model export are not built.

### Intent and actual

The design decisions are recorded in
[OPEN_QUESTIONS](docs/architecture/OPEN_QUESTIONS.md) (each ruling by number, q1 to q66) and
[CHANGES](docs/architecture/CHANGES.md). The table compares those decisions with the code
on this branch. The capability descriptions below also flag gaps.

| Intent (ruling) | Current behavior |
| --- | --- |
| Evaluation scores a run on a held-out world set, declared once per experiment and disjoint from training (q56) | The compiler checks [evaluation worlds](docs/config-schemas/evaluation.md) against every level's training roster. The evaluator uses the same IDs for checkpoints and named baselines. |
| Curiosity annealing and curriculum progress use an authored score (q19) | A [level selects a measure](docs/config-schemas/measures.md#measure-progress) or explicit `null`. Adaptive RND requires a selection. |
| Curiosity belongs to the learner (q59) | [`learner.intrinsic`](docs/config-schemas/learner.md#curiosity) declares the provider, scope, weights and any adaptive settings. |
| A training run derives its roster from its world count (q58) | [Run identity](docs/config-schemas/run.md) assigns `w0` through `wN-1` in order. Inspect the compiled roster and check the saved run record. |
| World aggregates filter the agents in each world (q27) | [Filtered reductions](docs/config-schemas/expressions.md) require `where:` and `empty:`. Today each world has one agent. Named groups come with multiple agents per world. |
| `time_in_window` uses the level's `day_length` (q32) | The three-argument call requires an active clock. |
| One `level.yaml` per level, with vision and clock facts as defines (q46, q62) | Built. Each level declares its own [settings](docs/config-schemas/declarations.md#level-settings), which gate resume. |
| The compiler enforces no hidden defaults (q18) | Action writes and bindings, item behavior, rule overrides and variable expressions are explicit. The [source lint](scripts/README-no-defaults-lint.md) checks common patterns. Reporting the source of every value is still planned. |
| Config that parses but never runs is refused or cut (q25) | The loader rejects item tags, redundant write modes and separate rule effect labels. Write bounds and diagnostic labels remain. Use `check` for token advisories. |
| Several agents per world (step B, q1) | [Approved to start](docs/architecture/OPEN_QUESTIONS.md#16-dec-2026). Each world still holds one agent. |

### Held-out learning check

On 16 December 2026 we trained each arm on eight worlds with seeds 42, 43 and 44.
Each run used 499,993 to 500,000 live transitions. We evaluated the final checkpoint
and two declared baselines for ten episodes apiece on each of `eval0` and `eval1`
with evaluation seed 1042. The primary measure is **mean episode length** in live
transitions. Higher is better. Each entry averages three training seeds.

| Level | Trained | Uniform legal | Always WAIT | Trained minus WAIT | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| `L0_0_minimal` | 1,000.00 | 48.45 | 101.00 | +899.00 | Reached the cap every time |
| `L0_5_dual_resource` | 100.18 | 39.90 | 99.00 | +1.18 | Small gain on the primary measure |
| `L1_full_observability` | 96.85 | 36.00 | 99.00 | −2.15 | Below WAIT |

L0_5 cleared the [predeclared check](scripts/learning_check/PROTOCOL.md) for length.
Its extrinsic return of 65.95 versus WAIT's 64.99 fell short of that check for return.
The policies on L0_5 and L1 chose WAIT on 96.1% and 98.7% of live decisions respectively.
Every trained episode on those levels ended at the energy threshold.

The [follow-up checks](docs/experiments/learning-0.2.1.md#follow-up-checks) show why the
L0_5 gain needs care. Each seed beat WAIT in the same one of 20 cases, tied six times
and lost 13 times. With evaluation exploration turned off, every L0_5 and L1 checkpoint
chose WAIT throughout. L0_0 reached the cap on familiar layouts. Its held-out world IDs
used 18 distinct layouts, all of which occurred in training.

**Low Energy Delirium.** We held the L0_0 world fixed and changed three reward settings
together. Both trained arms reached the 1,000-step cap throughout. Neither encountered
energy below 0.2 before choosing an action in 60,000 live decisions per arm. The predicted
response to low energy remains untested.

We track [teaching-level quality](https://github.com/tachyon-beep/hamlet/issues/213) separately from step B.
See the [study report](docs/experiments/learning-0.2.1.md) and
[per-seed results](docs/experiments/learning-0.2.1.json). The earlier check used
the training roster and extrinsic return. It cannot isolate the effect of changing
the evaluation worlds.

The [concept index](docs/concepts-index.md) maps each mechanic that once had its own name to how it is written now.

## Quick start

Townlet needs Python 3.14 or newer and [uv](https://github.com/astral-sh/uv). The viewer also
needs Node.js 20.19+ or 22.12+.

```bash
git clone https://github.com/tachyon-beep/hamlet
cd hamlet
uv sync --all-extras --locked
```

### Check and compile a pack

```bash
# Compile every level and report errors, one row per level, without writing a cache
uv run python -m townlet.universe validate configs/default_curriculum

# Compile and cache the pack's one artifact, then summarize it (add --level <name> for one
# level's token layout, --format json for the full layout)
uv run python -m townlet.universe compile configs/default_curriculum
uv run python -m townlet.universe inspect configs/default_curriculum

# Step sampled worlds and report actions that are never legal, actions with identical
# outcomes, terminals that never fire, possible float32 rounding near a terminal threshold,
# states with no legal action, and rules, variables and requires that never did anything
uv run python -m townlet.universe check configs/default_curriculum \
    --level L0_5_dual_resource --ticks 20 --seed 0
```

Compile errors name the file, the line and the field, and give a stable error code. `check`
reports only what it saw in the sampled ticks; a clean result is not a proof.

### Ask the compiled artifact

Observation width, token counts and the action list differ per level and change as you edit a
pack. Do not copy them from documentation. Ask the artifact:

```python
from pathlib import Path
from townlet.universe.compiler import UniverseCompiler

universe = UniverseCompiler().compile(Path("configs/default_curriculum"))  # every level
level = universe.get_level("L1_full_observability")
spec = level.token_spec
print(spec.total_dims)               # width of the flat observation
print(spec.census)                   # token type -> slot count
print(level.token_type_schema_hash)  # the transfer contract
print(level.layout_hash)             # the flat-network contract
print([a.name for a in level.action_metadata.actions])  # the composed action space
```

### Train

A run trains independent worlds in one batch. The level's `run.identity.worlds` fixes their
number and order. With eight worlds the IDs are `w0` through `w7`. Inspect the compiled pack to
see the [roster](docs/config-schemas/run.md), then launch training.

```bash
uv run python -m townlet.universe inspect configs/default_curriculum --level L0_0_minimal
uv run scripts/run_demo.py --config configs/default_curriculum --level L0_0_minimal \
    --episodes 20 --inference-port 8766
```

`L0_0_minimal` is the smallest level: a 3×3 room with one bed, where only energy moves. Twenty
episodes take about a minute on CPU and run several hundred optimizer updates. The run exits
when it reaches the episode count. Without `--episodes`, a run uses the level's declared
`run.identity.episodes` (10,000 for `L0_0_minimal`). `--run-seed S` trains on another seed than
the declared `run.identity.seed` without editing the pack. The run records both
[launch overrides](docs/config-schemas/run.md#launch-overrides).

Outputs go under `runs/<output_subdir>/<timestamp>/`: `checkpoints/` (each checkpoint with a
SHA-256 sidecar), `metrics.db`, its roster record `metrics.db.run.json`, `tensorboard/`, `training.log` and
a `config_snapshot/` of the pack. Ctrl+C stops gracefully and writes a checkpoint.

Each [checkpoint name](docs/config-schemas/run.md#checkpoints-and-recordings)
shows both its save sequence and the next zero-based batch episode.
For example, `checkpoint_save00002_next00040.pt` is save 2 after 40
episodes. Use the save number for `--rewind-to-sequence`. Keep its
matching `.pt.sha256` file beside it.

### Transfer a policy

Use `scripts/run_demo.py` to start a **new run** with the learned weights from a
trusted local checkpoint. The receiving pack and level come from `--config` and
`--level`. This example uses two shipped test packs and fresh output directories.

```bash
source_run=runs/transfer-source
uv run scripts/run_demo.py --config configs/test/token_transfer_a --level L0_transfer \
    --episodes 1 --inference-port 8766 --checkpoint-dir "$source_run/checkpoints"

uv run scripts/run_demo.py --config configs/test/token_transfer_c --level L0_transfer \
    --episodes 1 --inference-port 8766 --checkpoint-dir runs/transfer-target/checkpoints \
    --transfer-checkpoint "$source_run"/checkpoints/run-*/checkpoint_save00001_next00001.pt \
    --source-db "$source_run/metrics.db" --source-config "$source_run/config_snapshot" \
    --source-level L0_transfer --parameter-policy partial --state-policy fresh_target
```

For an existing source, pass the exact checkpoint path. Keep the digest beside it
and the `.run.json` declaration beside the source metrics database. Use the pack
snapshot and level that produced the checkpoint. Supply all six transfer options
together and choose both policies explicitly. A source trained with `--run-seed` needs
no extra option: transfer reads the source run's seed from the checkpoint.

| Option | Choices |
| --- | --- |
| `--parameter-policy` | `strict_complete` requires a complete match. `partial` carries compatible parameters, matches learned rows by declaration and traits by name, and leaves unmatched receiving weights at their initial values. |
| `--state-policy` | `fresh_target` resets the receiving learner, including replay, optimizer and curiosity state. `retain_compatible` keeps the receiver's initial learner state. Neither imports the source's training history. |

Both packs need compatible token-set brains, token schemas and action and reward
meanings. For a custom action, transfer checks its legality expression, commands
and writes along with the action slot. Changing what WAIT does can invalidate a
transfer even if its name is unchanged. Editing its description preserves the
match. Even `partial` refuses a mismatch before opening training outputs.
Check the JSON `Transfer report` in the console or the receiver's `training.log`.
It identifies the source publication, both levels, action heads, parameter and
state decisions. In this example `parameters.dropped_types` includes `structure`.

The receiver needs an unused metrics database. By default this is `metrics.db`
beside its checkpoint directory. Transfer cannot rewind or resume a run.
The receiver saves the installed weights at episode zero, before training starts.
Keep the receiver's `<metrics-db>.transfer.json` with its run declaration and
database. It records the source and transfer decisions. If startup fails before
the first receiver checkpoint is published, resume refuses to substitute random
weights. Repeat the transfer with a new metrics database in that case.
To continue the receiver later, omit all six transfer options and [resume](#resume).

### Resume

`--episodes` is the **total** episode count for the run, not the number to add. To continue,
point at the run and raise the total:

```bash
uv run scripts/run_demo.py --config configs/default_curriculum --level L0_0_minimal \
    --episodes 40 --inference-port 8766 \
    --checkpoint-dir runs/L0_0_minimal/<timestamp>/checkpoints \
    --metrics-db runs/L0_0_minimal/<timestamp>/metrics.db
```

Repeating the same total loads the checkpoint, trains nothing and exits. Omitting `--episodes`
on resume continues towards the declared `run.identity.episodes`. A run started with
[`--run-seed`](docs/config-schemas/run.md#launch-overrides) resumes with the same `--run-seed`. Resume refuses if anything
that defines the world, the reward or the brain has changed; see [Reproducibility](#reproducibility).
`--rewind-to-sequence N` resumes from an earlier checkpoint and discards everything after it.

### Watch and evaluate

`run_demo.py` also serves the live viewer's WebSocket on `--inference-port`. The viewer
connects to port 8766. In a second terminal:

```bash
cd frontend
npm ci
npm run dev    # then open http://127.0.0.1:5173
```

To serve a saved run's checkpoints without training:

```bash
uv run python -m townlet.demo.live_inference \
    --checkpoint-dir runs/L0_0_minimal/<timestamp>/checkpoints \
    --source-db runs/L0_0_minimal/<timestamp>/metrics.db \
    --config configs/default_curriculum --level L0_0_minimal
```

For a run trained with `--run-seed S`, add the same `--run-seed S`.

To measure one checkpoint on the experiment's held-out worlds, run the evaluator.
Use the run directory and filename from your own checkpoint store. The evaluator reads the
run seed from the checkpoint, so a run trained with `--run-seed` needs no extra flag.
It writes each world's actions, duration, terminal outcome and reward components to JSON.

```bash
uv run scripts/evaluate_policy.py --config configs/default_curriculum --level L0_0_minimal \
    --checkpoint runs/L0_0_minimal/<timestamp>/checkpoints/run-<id>/checkpoint_save00002_next00040.pt \
    --episodes 2 --output eval.json
```

Replace `--output eval.json` with `--baseline random --output random.json` for uniformly
sampled legal actions or `--baseline wait --output wait.json` for WAIT. All three
policies start at episode sequence 1 in `eval0` and `eval1`. The
[evaluation report](docs/config-schemas/evaluation.md) records both rosters and
counts each cap as zero in the success rate.

To track a goal separately from reward, add a [`measures` declaration](docs/config-schemas/measures.md).
For example, the [terminal goal pack](configs/test/terminal_goal) can report the fraction
of worlds that reached the goal and their mean remaining fuel. The
[example declaration](docs/config-schemas/examples/terminal_goal/measures.yaml) is optional.
Run `check` to validate it and sample a score. Training and evaluation record each world's
reading and the aggregate for each completed batch episode.

## What you can declare

A config pack is a directory of YAML declarations. The compiler identifies each one by its
top-level key, not its filename, and searches nested directories. Declarations under
`levels/<level>/` apply to that level; the rest apply to the whole pack. A level that declares a
family replaces the pack's version whole; keys are never merged. Every behavioural parameter is
stated explicitly, and unknown keys are refused. See
[declarations](docs/config-schemas/declarations.md).

```text
configs/default_curriculum/
  experiment.yaml   stratum.yaml   environment.yaml   actions.yaml   variables.yaml
  brain.yaml        items.yaml     effects.yaml       arena.yaml     rules.yaml
  affordances.yaml  drive.yaml     learner.yaml       evaluation.yaml terminals.yaml
  presentation.yaml
  levels/<level>/
    level.yaml        # time limit, actions, affordances, vision, clock, progress measure
    measures.yaml     # declared scores, including episode length in this pack
    run.yaml          # seed, world count, episode horizon, checkpoints, recording
    ...               # any family this level replaces (arena, rules, drive, terminals, ...)
```

Each level declares its own `level:` and `run:`. Its [level settings](docs/config-schemas/declarations.md#level-settings)
include the vision and clock defines (q46, q62). To enable no custom actions, write
`enabled_actions: {custom: []}`. The compiler refuses `null`.

### The compiler

| Capability | Status | What it does |
| --- | --- | --- |
| `validate`, `compile`, `inspect` | Shipped | Discover, check and compile a pack; cache and summarize the artifact. CI runs `validate` over every shipped pack. |
| [Authoring queries](docs/config-schemas/authoring.md) | Shipped | Retrieve structured diagnostics, look up declarations by family and list legal expression symbols for a level and context. |
| One artifact per pack | Shipped | A pack compiles once, to one artifact that serves every level; the cache is `.compiled/universe-<provenance>.msgpack`. Consumers name the level they run. |
| `check` | Shipped | Sample worlds and report never-legal actions, indistinguishable actions, never-fired terminals and dead ends. Sampling only. |

### Space

| Capability | Status | What it does |
| --- | --- | --- |
| Substrates | Shipped | `grid` (2-D square, or 3-D with `topology: cubic`), `gridnd` (4 to 8 dimensions), `continuous` (1 to 3), `continuousnd` (4 to 8) and `aspatial`. Manhattan, Euclidean or Chebyshev distance. The pack's `stratum` fixes the kind of space and the movement vocabulary. |
| Arenas | Shipped | Each spatial level declares its extent, `clamp`/`wrap`/`bounce`/`sticky` boundaries, blocked cells or a character map, zones, affordance placement (random or fixed, resampled per episode or not) and spawn. |
| Walls in the observation | Shipped | Each orthogonally connected blocked region publishes one `structure` token (q30). Grids require [`arena.max_structure_regions`](docs/config-schemas/declarations.md). A region outside vision range is absent. A partly visible one reports only the cells in range. |
| Mixed discrete and continuous axes | Intended | Every axis of a substrate is the same kind. Ruled q63: refused until a reference experiment needs one. |
| Authored position writes | Intended | No action or effect can move an agent to a declared position (a lift, a teleport). *(ruled q31: location is substrate state keyed by instance and exposed as a read-only variable; rules can read it but cannot teleport around the stratum's movement costs, so a rule write to position is not the design)* |

Changing the kind of space is a config edit: `configs/test/gridnd_4d_pack` runs meters and
affordances on a four-dimensional grid, and its movement actions (`DIM0_NEG` to `DIM3_POS`)
follow from the declared dimensionality. See [Strata](docs/architecture/STRATA.md).

### State, expressions and dynamics

| Capability | Status | What it does |
| --- | --- | --- |
| Variables | Shipped | Typed state (`scalar`, [`int`](docs/config-schemas/variables.md#integer-indices), `bool`, integer and float vectors, references) with a scope (`global`, `agent`, `item`, `affordance`), lifetime, initial value or defining expression, required `bounds` (`[low, high]` on a stored scalar of any scope, which the engine clamps it to, or `null`), normalization and an access policy: `readable_by`, `writable_by`, `exposed_to`. |
| Expressions | Shipped | One checked language for every expression in a pack: math, statistics, masks, history (`lag`, `delta`, `ema`, edge detectors), reproducible random draws, `is_null` for references, spatial functions and [interaction progress](docs/config-schemas/variables.md#observe-an-unfinished-interaction). |
| Transition rules | Shipped | Per-tick writes to variables or meters at a declared phase. The demonstration pack's meter drains, recoveries, action costs and cascades are rules (`configs/default_curriculum/rules.yaml`). |
| Several agents in one world | Intended | A batch is N independent single-agent worlds, so `global` means one value per world. Agents per world is not declarable, and nor is communication. `configs/L5_multi_agent` runs as independent worlds. |
| Variables created at run time | Intended | Every variable is fixed at compile time. *(ruled q6: instance capacity is a maximum fixed at compile, so a world cannot grow past its declaration; the ruling withdraws this promise)* |

Each name has one spelling: a bare `x` is a registry variable (a meter is one) and `item.x` is
the bound item's state. Any other spelling is refused at compile time, naming the accepted one.
A variable reaches the observation only if it declares `exposed_to: [agent]`. This one, from the
demonstration pack, is a day clock the agent sees as a sine/cosine pair:

```yaml
# doc-guard: skip
- id: day_phase
  scope: global
  type: scalar
  lifetime: episode
  semantic_type: temporal
  readable_by: [engine, agent]
  writable_by: [engine]
  exposed_to: [agent]
  expression: tick
  normalization: {kind: cyclical_sin_cos, period: 24}
  initial_value: 0.0
  bounds: null
```

Access policies decide what the agent reads and observes. They do not make hidden state secret: a
reward that depends on a hidden value can still leak it. See
[variables](docs/config-schemas/variables.md), [expressions](docs/config-schemas/expressions.md)
and [transition rules](docs/config-schemas/rules.md).

### World content

| Capability | Status | What it does |
| --- | --- | --- |
| Meters | Shipped | A meter is an ordinary bounded variable, read and written by its bare id. Depletion, recovery and cascades between meters are transition rules, and a lethal bound is an authored failure terminal. Meters publish as `variable_element` tokens. |
| Affordances | Shipped | Things to interact with: instant and multi-tick interactions, an `available_when` gate (opening hours are a `time_in_window` conjunct), a `requires` gate (a price is a `requires` conjunct and a leading command) and the writes each interaction makes. |
| Effects | Shipped | Timed effects attached to an agent, an item, an affordance or the world, with commands on spawn, on each tick, on despawn and on interruption, and a declared cap on active instances per scope. The [duration](docs/config-schemas/effects.md#duration) can be an expression. The [Lunchbox example](configs/reference/lunchbox/meal.yaml) grants a timed boost each time an agent eats a serving. |
| Items | Shipped | Items have their own state, inventory slots and actions to pick up, use and drop. The [`item_slot` field](docs/config-schemas/items.md#actions) joins an item to its exposed state rows on the ground and while carried (q53a). The separate `owner_slot` identifies its inventory slot when held. |
| Actions and legality | Shipped | Custom actions with writes. Every action declares a boolean `when` and every affordance an `available_when`; illegal actions are masked and their writes never run. |
| Terminals | Shipped | Authored `success` and `failure` conditions that end an episode. The demonstration levels declare two failure terminals, at zero energy and zero health; otherwise an episode ends at the level time limit. |

The action space is composed: substrate movement, then `INTERACT`, then the pack's custom
actions in authored order, then item actions when the pack has items. A terminal looks like
this (from `configs/test/terminal_goal`):

```yaml
# doc-guard: in configs/test/terminal_goal
terminals:
  conditions:
  - {id: goal, when: "progress >= 3.0", outcome: success}
  - {id: out_of_fuel, when: "fuel <= 0.0", outcome: failure}
```

[Affordances](docs/config-schemas/affordances.md) has a current reference page. The pages for
[effects](docs/config-schemas/effects.md) and [items](docs/config-schemas/items.md) carry banners
listing where they are out of date; the DTOs in `src/townlet/config/` and the packs under
`configs/test/` (`effects_smoke`, `items_smoke`) are the working reference. A meter is a bounded
variable ([variables](docs/config-schemas/variables.md)); its rates and cascades are
[rules](docs/config-schemas/rules.md) and its lethal bounds are
[terminals](docs/config-schemas/terminals.md).

### Rewards

| Capability | Status | What it does |
| --- | --- | --- |
| Reward terms | Shipped | Ordered `extrinsic` and `shaping` lists of terms. Each term is a `when` gate and a `value` expression. A `kind: step` term pays on every transition no terminal ended; a `kind: terminal` term pays when its named terminal fires. |
| Weighted curiosity | Shipped | The [learner](docs/config-schemas/learner.md#curiosity) selects novelty and its runtime and base weights. A successor-state expression can suppress the bonus, for example when energy is low. |
| Potential-based shaping | Shipped | A `kind: potential` shaping term declares Φ as a `value` expression and pays γ·Φ(s′) − Φ(s) on every live transition, and −Φ(s) on any terminal, lethal included, so over a terminated episode the discounted shaping sums to −Φ(s₀) whatever the policy did. γ is the level learner's `learner.algorithm.gamma`. A potential has no `when` and may not read draws or this tick's interactions. |

The delivered reward is `extrinsic + intrinsic + shaping`, and each component is logged. Every
term is type-checked at its authored line, and a non-finite reward fails the run naming the term.
The demonstration pack declares this drive. Its [learner](configs/default_curriculum/learner.yaml)
sets the curiosity bonus separately.

```yaml
drive:
  extrinsic:
  - {id: alive, kind: step, when: 'true', value: '0.01 + 0.5 * energy + 0.5 * health'}
  shaping:
  - id: approach_eat
    kind: step
    when: 'true'
    value: 'clamp(0.01 * (1.0 - distance_to_affordance("EAT") / 5.0), 0.0, 0.01)'
  - {id: completed_sleep, kind: step, when: 'completed("SLEEP")', value: '0.1'}
```

There is no menu of reward types. Multiplicative, weighted-sum, threshold and other classic
formulas are recipes written as terms; [drive](docs/config-schemas/drive.md) lists them, and
`configs/test/drive_recipes` authors every one.

### Observation and brain

| Capability | Status | What it does |
| --- | --- | --- |
| Token observations | Shipped | The observation is a fixed set of typed tokens (`self`, `affordance`, `agent`, `item`, `effect`, `variable_element`, `structure`), each with a fixed payload schema and a per-level capacity. Absence is a token's own presence flag. |
| Partial observability | Shipped | `active_vision: partial` hides tokens outside `vision_range` without changing the observation width. Every spatial substrate supports it; aspatial levels refuse it. |
| Declared observation gates | Intended | Visibility is a fixed range, not an authored per-observer expression. |
| Brain slots | Shipped | `brain.yaml` declares an encoder (`flat_mlp`, or `token_set` with `mean` or `attention` pooling), memory (`none` or `lstm`) and a head (`q` or `dueling_q`). The [Q head](docs/config-schemas/brain.md) requires `activation`, `layer_norm` and `dropout` for its hidden layers. |
| Action filters and a decision trace | Intended | The brain is to be a fixed pipeline (perceive, remember, evaluate, filter, act) whose overrides and vetoes are declared filters. None are built. |
| Learner | Shipped | `learner.yaml` declares DQN or Double DQN, the optimizer and schedule, the loss, uniform, prioritized or sequential replay, the update cadence and epsilon-greedy behaviour. DQN is the only algorithm family. |
| Curiosity | Shipped | `learner.intrinsic` selects `rnd`, `adaptive_rnd`, `icm`, `count_based` or `none`. Active providers can be shared or private to each world. See [provider scales](docs/config-schemas/learner.md#provider-scaling). |
| [Declared measures](docs/config-schemas/measures.md) | Shipped | Record terminal or outcome rates, final scalar values and live transition counts. |
| Measuring progress | Shipped | `level.progress_measure` selects a measure or explicit `null`. The static clock and adaptive curiosity use the same individual world scores. Annealing requires a selection. |
| [Learner reward transform](docs/config-schemas/learner.md#reward-transforms) | Shipped | Keep, clip or scale the immediate reward for DQN targets. Logs, evaluation and replay keep the delivered reward. |
| Transfer between levels | Shipped | [Start a new run from a checkpoint](#transfer-a-policy) with `scripts/run_demo.py`. The command uses the same compatibility checks as `townlet.training.transfer` and reports which parameters and state carried over. |

The token type schema is the transfer contract: every compilable shipped level, across 2-D and
3-D grids, N-dimensional grids, continuous and aspatial worlds, has the same
`token_type_schema_hash`, while the observation width differs per level. See
[BAC](docs/architecture/BAC.md), [brain](docs/config-schemas/brain.md),
[learner](docs/config-schemas/learner.md) and the
[token observation design](docs/design/2026-08-22-token-observation-representation-design.md).

### Runs and tools

| Capability | Status | What it does |
| --- | --- | --- |
| Checkpoints and exact resume | Shipped | A run stopped by Ctrl+C or killed outright resumes to the same results as an uninterrupted run (tested on CPU for each brain family). Checkpoints carry SHA-256 sidecars and are refused on any identity mismatch. |
| Determinism | Shipped | The same seed on the same device gives a bit-identical observation and reward trace. Equality between CPU and CUDA is not claimed. A checkpoint can be evaluated and served under `fresh` curiosity on another device (results are not bitwise equal across devices); resume and `source_snapshot` need the training device. |
| Evaluator | Shipped | `scripts/evaluate_policy.py` measures a checkpoint or named baseline on the same held-out worlds. Each record includes actions, winning terminal, declared outcome and duration. |
| Run comparison | Shipped | [Compare two published policies](docs/config-schemas/comparison.md) on one declared measure. The report pairs the same held-out worlds and shows each episode's readings. |
| Reference experiments | Shipped | [Six examples](configs/reference/README.md) cover a counter, two dispatch incentives, a lunchbox, a workshop and one empire per galaxy. |
| Metrics | Shipped | A SQLite metrics database and TensorBoard logs per run, with reward components logged separately. |
| Recording | Partial | `run.envelope.recording` records selected episodes for replay. Video export (`python -m townlet.recording export`) draws 2-D grids only. No shipped level enables recording. |
| Live viewer | Partial | A Vue app that follows training or a saved run over WebSocket. It draws 2-D grids and aspatial worlds; for 3-D, N-dimensional and continuous worlds it shows no map. |
| Model export | Intended | No path exports a trained policy to another host. |

## Intended, not built

These are designed, or part of the [vision](docs/vision.md), and are not in the code:

| Capability | The gap |
| --- | --- |
| Several agents per world, and communication | Not declarable; a batch is N independent single-agent worlds. |
| Brain action filters and decision trace | No filter or trace exists; a brain is a network and a learner. |
| Model export | No export path. |
| Mixed discrete/continuous substrates, authored position writes, declared observation gates | Proposals without a design. Mixed axes are refused until a reference experiment needs one (q63); rules read location but do not write it (q31). |
| Variables created at run time | Every variable is fixed at compile time. Ruling q6 fixes instance capacity at compile, which withdraws this promise. |
| Entry paths for learners, gamers and researchers | A direction in the vision; nothing is designed. |

## Unmeasured

| Claim | State |
| --- | --- |
| Behavior in an energy crisis | The [Delirium test](docs/experiments/learning-0.2.1.md#delirium-in-the-l0_0-world) had no trained decisions below 0.2 energy in either L0_0 arm. An experiment with actual low-energy choices would be needed to test the prediction. |
| Economic balance of WORK | WORK pays a fixed amount of money per interaction. Whether that sustains an agent is unmeasured. |
| Token networks match the earlier baseline | Unmeasured. The [vision](docs/vision.md) records a single-seed regression gate from September 2026 that does not discriminate: a policy that only waits survives as long as the baseline. It has not been re-run since its brain templates changed, and it is not a convergence study. |
| How often an idea can be authored without Python | The [mechanics catalogue](configs/reference/README.md) exercises eight examples with fixed sequences of declared operations. It does not estimate a success rate for other ideas. |

The pedagogical stance applies: reward hacking and other emergent failures are documented as
teaching material rather than patched out. An engine defect is fixed even when the fix changes
results.

## Reproducibility

Every compiled level and checkpoint carries content hashes. Before it loads weights, a training
resume or a checkpoint server compares the checkpoint format, the selected level, the run
identity, the drive, the effective brain and learner, the variable layout, the
observation contract and the hash of every pack and level declaration that defines the world.
It refuses on any mismatch: changing an arena's `boundary: clamp` to `wrap` stops a run from
resuming. The held-out roster, evaluation protocol and run envelope (checkpoint interval, recording, output
folder) do not gate resume.

The same seed gives a bit-identical observation and reward trace on the same device
(`tests/test_townlet/integration/test_determinism.py`; the CUDA case runs only where a GPU is
present). A checkpoint can be evaluated and served under `fresh` curiosity on another device (results are not bitwise equal across devices); resume and `source_snapshot` need the training device.

## Development

```bash
uv run ruff check .
uv run black --check src tests scripts
uv run mypy src/townlet --show-error-codes
uv run python scripts/no_defaults_lint.py src/townlet/ --whitelist .defaults-whitelist.txt \
    --ratchet .defaults-ratchet
uv run python scripts/gen_expression_functions_doc.py --check
uv run python scripts/validate_compiler_cli.py
uv run pytest -n auto
```

The no-defaults ratchet pins the number of whitelisted defaults: it fails if the count rises or
falls, so removing a default means lowering `.defaults-ratchet` in the same change. Pytest
deselects the wall-clock `perf` tests by default.

GitHub Actions runs lint, config validation and the test suite on every pull request, plus a
nightly full run. CI has no GPU. The frontend has its own `npm test` and `npm run build`, which
CI does not run yet. See [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow.

## Documentation

- [Vision](docs/vision.md): what Townlet is for, who it serves, what it refuses to be, and
  [known gaps](docs/vision.md#known-gaps).
- Try the [reference packs](configs/reference/README.md) or [compare two trained policies](docs/config-schemas/comparison.md)
  on the same held-out worlds using a declared measure.
- [Architecture overview](docs/architecture/HLD.md), with companion documents on
  [the compiler](docs/architecture/COMPILER.md), [universe as code](docs/architecture/UAC.md),
  [spatial substrates](docs/architecture/STRATA.md), [variables](docs/architecture/VFS.md),
  [brain as code](docs/architecture/BAC.md), [agents](docs/architecture/AGENTS.md),
  [the runtime](docs/architecture/RUNTIME.md), [curriculum as code](docs/architecture/CAC.md),
  [experiments](docs/architecture/EXPERIMENTS.md),
  [reference experiments](docs/architecture/REFERENCE_EXPERIMENTS.md),
  [primitives and templates](docs/architecture/PRIMITIVES.md) and
  [model export](docs/architecture/EXPORT.md). These are the decided design (John's rulings,
  11-13 Dec 2026) and mark what is not built yet. The decisions log is
  [OPEN_QUESTIONS](docs/architecture/OPEN_QUESTIONS.md) (every ruling by number) with
  [CHANGES](docs/architecture/CHANGES.md). Where they and this README disagree about what the
  code does today, the README is right, and the code decides both.
- [Token identity v3](docs/design/token-identity-v3.md), the build spec for per-level slot
  identity, run-record stamps, learned identity and traits.
- [Config reference](docs/config-schemas/), one page per declaration family, starting with
  [declarations](docs/config-schemas/declarations.md) and [variables](docs/config-schemas/variables.md).
- [Training and the live viewer](docs/manual/UNIFIED_SERVER_USAGE.md),
  [TensorBoard](docs/manual/TENSORBOARD_INTEGRATION.md), [replay](docs/manual/REPLAY_USAGE.md),
  [video export](docs/manual/VIDEO_EXPORT_USAGE.md) and
  [partial observability by substrate](docs/manual/pomdp_compatibility_matrix.md).
- [Documentation map](docs/README.md), which says how far each part of `docs/` can be trusted.

## License

MIT. See [LICENSE](LICENSE).
