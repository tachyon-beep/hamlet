# Changelog

Notable changes to Townlet are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Townlet is pre-release and makes no
compatibility promises between versions; see the [README](README.md#project-status).

## [Unreleased]

Pre-release, version 0.2.0.

- A universe compiler that turns a YAML config pack (variables, meters, affordances, effects,
  items, actions, arena, drive, terminals, brain and learner) into one frozen, hash-carrying
  `CompiledUniverse`.
- A vectorized PyTorch runtime: N independent worlds per batch, token observations, grid,
  N-dimensional, continuous and aspatial substrates, and partial observability.
- Declarative rewards (drive as code) with extrinsic, intrinsic and shaping terms.
- DQN-family learners with feedforward, token-set and recurrent brains, checkpointing with
  exact resume, and a live Vue viewer.
- Requires Python 3.14 or newer; built against PyTorch 2.15.
- `python -m townlet.universe check` steps a level with random legal actions, branches every legal
  action from the same state, and reports actions that always behave identically, actions never legal
  and terminals never fired.
- Configs that declare something the engine never uses are refused: an item arena with an empty
  catalog, and opening hours on a level without a clock. `environment.cascade_graph`,
  `environment.modulation_graph`, `enabled_by_default` and the `on_early_exit` and `on_failure`
  interaction stages are removed. The survival curriculum drops the REST and MEDITATE actions, which
  did exactly what WAIT does.
- Actions and affordances declare when they are legal: every custom action has a boolean `when`
  and every affordance an `available_when`, written in the expression language and evaluated per
  world. Illegal actions are masked out and their writes never run; a level with no possibly legal
  action is refused at compile, and a world that reaches one raises `NoLegalActionError`.
- A level family (curriculum, bars, affordances, terminals, drive, arena, learner, evaluation and
  item appearance) may be declared once at pack scope, as the brain already could. A level that
  declares its own replaces it whole. `run` stays per level.
- Training runs on CUDA when a GPU is present, and seeded runs repeat bit for bit on CPU and on CUDA.

Development before this release is recorded in git history.
