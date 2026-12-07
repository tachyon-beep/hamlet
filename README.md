# Townlet

[![Lint](https://github.com/tachyon-beep/hamlet/actions/workflows/lint.yml/badge.svg?branch=main)](https://github.com/tachyon-beep/hamlet/actions/workflows/lint.yml)
[![Tests](https://github.com/tachyon-beep/hamlet/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/tachyon-beep/hamlet/actions/workflows/tests.yml)
[![Config Validation](https://github.com/tachyon-beep/hamlet/actions/workflows/config-validation.yml/badge.svg?branch=main)](https://github.com/tachyon-beep/hamlet/actions/workflows/config-validation.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Deep reinforcement-learning environments written as configuration.**

Townlet lets you describe an RL environment in YAML (its world variables, spatial topology,
meters, actions, affordances, effects, items and reward function), compile it into a single
hash-stamped `CompiledUniverse`, and train agents on it with a vectorized PyTorch runtime. It
runs on CUDA when available and falls back to CPU.

The aim is authoring. If you have an idea for a game mechanic, you should be able to turn it
into a running, trainable and reproducible experiment without writing an environment subclass,
observation-tensor plumbing or reward-function code. Anything that can only be expressed by
editing Python is treated as a gap in the framework.

> The repository is called `hamlet`; the Python package it ships is `townlet`. They are the same
> project.

## Project status

Townlet is **pre-release alpha** (version 0.2.0). There is no backwards-compatibility contract:
removed configuration keys and old artifact versions fail loudly rather than being migrated.

What works today:

- A compiler that discovers, validates and compiles a config pack into one artifact, with a CLI.
- Grid (2-D square and 3-D cubic), N-dimensional grid, continuous and aspatial worlds.
- Declarative meters, affordances, effects, items, typed variables with read/write/exposure
  policies, and reward functions.
- Authored episode endings: success and failure terminals with their own terminal rewards.
- Token-based observations that keep the same type schema across very different worlds, and a
  brain declared as encoder (`flat_mlp` or `token_set`), optional LSTM memory and a `q` or
  `dueling_q` head, with a separate learner declaration (DQN or Double DQN, flat or sequential
  replay).
- Training with checkpointing and exact resume, a WebSocket inference server and a Vue live viewer.

What is not finished:

- Brain-as-code beyond network selection (cognitive topology, goals, execution graphs) is design
  only.
- The live viewer supports fewer spatial modes than the compiler and has known gaps around
  model readiness, controls and reconnects.
- A training batch is N independent single-agent worlds. Several agents sharing one world (and
  the agent, pair and message state that needs) waits on a declarable agents-per-world count.
- No multi-seed convergence study of the current default scenarios has been published.

See [Vision](docs/vision.md#known-gaps) for the larger gaps.

## Quick start

Townlet needs Python 3.14 or newer and [uv](https://github.com/astral-sh/uv). The viewer also
needs Node.js 20.19 or newer (Vite 7).

```bash
git clone https://github.com/tachyon-beep/hamlet
cd hamlet
uv sync --all-extras --locked
```

Validate the demonstration pack without writing a compiled cache:

```bash
uv run python -m townlet.universe validate configs/default_curriculum \
    --primary-level L1_full_observability
```

Compile it and inspect the result:

```bash
uv run python -m townlet.universe compile configs/default_curriculum \
    --primary-level L1_full_observability
uv run python -m townlet.universe inspect configs/default_curriculum \
    --primary-level L1_full_observability --format json
```

Train an agent. A run trains several independent worlds in one batch, and you name them in a
world roster: one ID per world, as many as the level's `run.identity.worlds` (eight for every
shipped level):

```bash
cat > world-roster.json <<'EOF'
{"schema": "world-roster-v1", "world_ids": ["w0", "w1", "w2", "w3", "w4", "w5", "w6", "w7"]}
EOF
uv run scripts/run_demo.py --config configs/default_curriculum --level L0_0_minimal \
    --world-roster world-roster.json --episodes 200 --inference-port 8766
```

This also starts the WebSocket backend for the viewer on port 8766, the port the viewer connects
to. `L0_0_minimal` is the smallest level (a 3×3 room with one bed); `L1_full_observability` is the
full 8×8 survival world. Training runs on CPU when no GPU is present. Without `--episodes`, a run
uses the level's declared `run.identity.episodes`.

Run outputs (checkpoints with SHA-256 sidecars, a metrics database, TensorBoard logs and a config
snapshot) go under `runs/<output_subdir>/<timestamp>/`, for example
`runs/L0_0_minimal/2026-12-07_213045/`. To resume, repeat the command with
`--checkpoint-dir <run>/checkpoints --metrics-db <run>/metrics.db` and the same roster.

To watch, start the viewer in a second terminal and open <http://localhost:5173>:

```bash
cd frontend
npm ci
npm run dev
```

To serve a saved run's checkpoints without training:

```bash
uv run python -m townlet.demo.live_inference \
    --checkpoint-dir runs/L0_0_minimal/<timestamp>/checkpoints \
    --source-db runs/L0_0_minimal/<timestamp>/metrics.db \
    --config configs/default_curriculum --level L0_0_minimal
```

`--port` (default 8766), `--step-delay` and `--episodes` are optional.

## Writing a universe

A config pack is a directory of YAML declarations. The compiler identifies each declaration by
its content, not its filename, and searches nested directories, so the layout below is a
convention rather than a rule. Declarations under `levels/<level>/` apply to that level; the rest
apply to the whole pack. A level family declared at pack scope applies to every level that does
not declare its own, and a level's own declaration replaces it whole: keys are never merged.

```text
configs/default_curriculum/
  experiment.yaml       # declared levels and experiment identity
  stratum.yaml          # kind of space and movement, shared by every level
  environment.yaml      # meter types and affordance vocabulary
  actions.yaml          # custom actions, writes and labels
  brain.yaml            # network: encoder, memory and head
  variables.yaml        # typed state, access policies and item profiles
  items.yaml            # optional item catalog
  effects.yaml          # optional effect catalog
  transition_rules.yaml # optional per-tick transition rules
  arena.yaml            # extent, boundaries, affordance placement and spawn (spatial levels)
  bars.yaml             # meters, bounds and cascades
  affordances.yaml      # costs, interactions, opening hours and availability
  drive.yaml            # reward function
  learner.yaml          # algorithm, optimizer, loss, replay, update and behaviour
  evaluation.yaml       # held-out evaluation protocol
  levels/<level>/
    curriculum.yaml     # episode time limit, enabled actions/affordances, vision and clock
    run.yaml            # seed, world count, episode horizon and output settings
    arena.yaml, bars.yaml, drive.yaml, ...   # only where this level differs from the pack
```

A pack must declare experiment, stratum, environment, actions, brain and variables. Every level
needs curriculum, bars, affordances, drive, learner, run and evaluation, and a spatial level also
needs an arena, each either declared by the level or inherited whole from pack scope. `run` is
always the level's own, because it names the level's launch identity and output. Every
behavioural parameter has to be stated explicitly: there are no hidden defaults, and unknown keys
are rejected. See [declarations](docs/config-schemas/declarations.md).

The demonstration pack in `configs/default_curriculum` is a small survival world with eight
meters and fourteen affordances, in five levels: `L0_0_minimal` (3×3, one bed, only energy
moves), `L0_5_dual_resource` (7×7, four affordances), `L1_full_observability` (8×8, everything),
`L2_partial_observability` (the agent sees only nearby cells) and `L3_temporal_mechanics` (a
24-tick day/night cycle). It is an example of what can be built, not a limit on it.

### Space

The pack's `stratum.yaml` fixes the kind of space and how agents move:

```yaml
stratum:
  substrate:
    type: grid
    grid:
      topology: square
      distance_metric: manhattan
      diagonals: true
  temporal_support: enabled
```

Each spatial level then declares its geometry in `arena.yaml`. An excerpt from
`L0_5_dual_resource`:

```yaml
arena:
  blocked: []
  axes: [{size: 7, boundary: clamp}, {size: 7, boundary: clamp}]
  zones: {}
  placement:
    resample: every_episode
    affordances:
      EAT: {type: random, zone: null}
      SLEEP: {type: random, zone: null}
      # …
  spawn: {type: random, zone: null, avoid_affordances: true}
```

Other substrate types are `gridnd` (4 to 8 dimensions), `continuous`, `continuousnd` and
`aspatial`. Boundaries can clamp, wrap, bounce or stick, and distances can be Manhattan,
Euclidean or Chebyshev. In August 2026 the survival rules were moved onto a six-dimensional
grid by editing configuration alone; `configs/test/gridnd_4d_pack` is a shipped four-dimensional
example. See [Strata](docs/architecture/STRATA.md).

### State

Variables are declared with a scope (`global`, `agent`, `item` or `affordance`), type, lifetime,
initial value and explicit access policy. A training batch is N independent single-agent worlds,
so `global` means one value per world. This variable is readable and writable only by the engine
and is never shown to the agent:

```yaml
- id: hidden_score
  scope: agent
  type: scalar
  lifetime: episode
  semantic_type: custom
  readable_by: [engine]
  writable_by: [engine]
  exposed_to: []
  initial_value: 2.0
```

Reading and observing are separate: a variable is only in the observation when it declares
`exposed_to: [agent]`. These policies control what the agent can read and observe, but they do not
make hidden state secret. A reward that depends on a hidden value can still leak information about
it. See [variables](docs/config-schemas/variables.md).

### Expressions and transition rules

Variable expressions, action writes, transition rules, effects and item spawn rules share one
expression language with one way to name each thing: a bare `x` is a registry variable, `bar.m`
is a meter and `item.x` is the state of the bound item. Any other spelling is refused at compile
time with the accepted one named. Expressions can read history (`lag`, `delta`, `ema`,
`moving_average`, edge detectors), draw reproducible randomness (`uniform`, `normal_dist`, a pure
function of seed, episode, tick, site and world) and measure distances to affordances.
Pack-level `transition_rules` write variables or meters at a declared phase each tick. See
[expressions](docs/config-schemas/expressions.md) and
[transition rules](docs/config-schemas/transition_rules.md).

### Rewards

Rewards are declared in `drive.yaml` and combined as
`extrinsic + intrinsic × effective_intrinsic_weight + shaping`, then passed through the optional
`composition` (tanh normalization, then clipping). This is `L1_full_observability`'s drive:

```yaml
drive:
  modifiers:
    energy_crisis:
      bar: energy
      ranges:
      - name: range_0
        min: 0.0
        max: 0.2
        multiplier: 0.0
      - name: range_1
        min: 0.2
        max: 1.0
        multiplier: 1.0
  extrinsic:
    type: constant_base_with_shaped_bonus
    base_reward: 0.01
    bar_bonuses:
    - bar: energy
      center: 0.0
      scale: 0.5
    - bar: health
      center: 0.0
      scale: 0.5
    variable_bonuses: []
    apply_modifiers: []
  intrinsic:
    strategy: adaptive_rnd
    base_weight: 0.1
    apply_modifiers:
    - energy_crisis
    scope: per_world
    initial_weight: 1.0
    rnd_config:
      feature_dim: 128
      learning_rate: 0.0001
      predictor_batch_size: 256
    adaptive_config:
      threshold: 100.0
      decay_rate: 0.995
      min_weight: 0.01
      min_survival_fraction: 0.4
      survival_window: 100
  shaping:
  - type: approach_reward
    weight: 0.01
    target_affordance: EAT
    max_distance: 5.0
  - type: completion_bonus
    weight: 0.1
    affordance: SLEEP
  composition:
    normalize: false
    clip: null
```

See [Drive as Code](docs/config-schemas/drive_as_code.md) for the full vocabulary.

## Reproducibility

Every compiled universe and checkpoint carries content hashes. Before it loads weights, a
training resume or a checkpoint server compares the checkpoint format, the selected level, the
reward function, the effective brain, the variable layout, the observation contract and the
content hashes of every pack and level declaration, and refuses on any mismatch. Changing an
arena's `boundary: clamp` to `wrap`, for example, stops a run from resuming.

Observations are typed tokens, and the token type schema is the transfer contract. Every
compilable shipped level, across 2-D and 3-D grids, N-dimensional grids, continuous and aspatial
worlds, has the same `token_type_schema_hash`, while the observation width differs per world.

Runs are reproducible: the same seed gives bit-identical observation and reward traces, on CPU
and CUDA (`tests/test_townlet/integration/test_determinism.py`).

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

The ratchet pins the number of whitelisted defaults: removing one means lowering
`.defaults-ratchet` in the same change. Pytest deselects the wall-clock `perf` tests by default.

GitHub Actions runs lint, config validation and the test suite on every pull request, plus a
nightly full run. The frontend has its own `npm test` and `npm run build`, which CI does not run
yet. See [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow.

## Documentation

- [Vision](docs/vision.md): what Townlet is for, who it serves, what it refuses to be, and what
  has been demonstrated so far.
- [Architecture overview](docs/architecture/HLD.md), with companion documents on
  [the compiler](docs/architecture/COMPILER.md), [spatial substrates](docs/architecture/STRATA.md),
  [variables](docs/architecture/VFS.md) and [agent networks](docs/architecture/BAC.md).
- [Config reference](docs/config-schemas/), one page per declaration family.
- [Documentation map](docs/README.md), which says how far each part of `docs/` can be trusted.

## License

MIT. See [LICENSE](LICENSE).
