# Changelog

Notable changes to Townlet are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Townlet is pre-release and makes no
compatibility promises between versions; see the [README](README.md#project-status).

## [Unreleased]

Hamlet now refuses six kinds of setting that compiled and then did nothing, or did something else. It also refuses a
write to a protected object member that used to stop the run when it was reached. Effects now tick in the order they
were created. Opening a save no longer runs code from it, and the viewer keeps playing the policy it has when a new
save cannot be served.

### Breaking changes

**Every 0.3.0 pack needs an edit, and many need two.** The
[migration tool](scripts/migration_0_2_1/README.md#what-changes-in-a-030-pack) makes both in a copy.

- Remove `experiment_name` from `experiment`. Nothing read it, and `metadata.name` names the pack.
- Remove `activation`, `layer_norm` and `dropout` from a `q` [head](docs/config-schemas/brain.md#head) or `flat_mlp`
  encoder with `hidden: []`. No layer used them. They stay required when there are hidden layers, and on a `dueling_q`
  head.

```bash
uv run python -m scripts.migration_0_2_1 path/to/old-pack path/to/new-pack
uv run python -m townlet.universe validate path/to/new-pack
```

No 0.3.0 pack in `configs/` or `examples/` needs any of the edits below. The tool leaves them to you, and `validate`
names the file and line of each.

| Refused | Write instead |
| --- | --- |
| A [`sample`](docs/config-schemas/effects.md#sample-command) parameter that its distribution does not read, such as `min` and `max` on `normal` | Remove it. To limit a `normal` draw, clamp the stored value in the next command. |
| A `sample` parameter with an impossible value, such as a `rate` of 0, a negative `std`, a `p` of 3 or a `min` above `max` | A value that the distribution allows |
| A `clamp` on [`claim_if_free`](docs/config-schemas/enabled_actions.md#occupancy-writes-affordance-contention), which was ignored | `clamp: null`. Limit the value in the write's `expression` if you need to. |
| [`active_temporal: true`](docs/config-schemas/declarations.md#level-settings) on a stratum with `temporal_support: disabled` | `temporal_support: enabled` for a clock, or `active_temporal: false` and `day_length: null` for none |
| A write to `item.<member>` in a `for_each` loop or an item effect, when a group it can reach has [`writable_by: []`](docs/config-schemas/effects.md#modify-command) | A collection without that group, or `writable_by: [engine]` in the group |

- A `sample` parameter that is calculated during play stops the run when it leaves its range, and so does a draw that
  is not finite. A `rate` of 0 used to become 0.00000001.
- A valid `sample` command keeps its place in the random sequence. A `uniform` draw can differ in its last digits.
- The current formats are configuration schema `9.0.0` and compiled schema `1.106`. In 0.3.0 they were `8.0.0` and
  `1.105`. Compile your packs again. Checkpoint format `43` replaces `42`, and viewer protocol `7.1.0` replaces `7.0.0`.
  Recording format `11` and metrics database `12` stay.
- **Start new training runs.** Checkpoints from 0.3.0 are refused, and the message names both formats. To evaluate, serve
  or transfer one, use 0.3.0.
- Every command now [reads a checkpoint as data](SECURITY.md#trust-boundaries) and runs no code from it. Checkpoints that
  hold anything else are refused, and the message names the content. In Python, `safe_torch_load` and its
  `allow_unsafe_pickle` argument are gone. Use `read_checkpoint`.
- The viewer protocol adds the message [`save_refused`](docs/manual/REPLAY_USAGE.md#websocket-protocol-710). Update the
  server and the page together.
- The TensorBoard tag `<agent>/Episode/Policy_Entropy` is now
  [`<agent>/Episode/Normalised_Score_Entropy`](docs/manual/TENSORBOARD_INTEGRATION.md#per-lane-per-batch-episode), which
  is what it measures. The values stay.
- Training, evaluation and the live server [refuse any system but Linux](docs/architecture/DECISIONS.md#where-hamlet-runs)
  at once, with one plain message. They used to fail with an import error, or on macOS after the first save. Checking a
  pack with `python -m townlet.universe` still works there.
- [Effects tick oldest first](docs/config-schemas/effects.md#tick-order) within each scope of a world, across all its
  targets. They used to tick newest first on one target, and the target that first had an effect went first. Results
  change only where the order of two effects matters. No shipped pack gives a different result.
- `compare_runs.py` needs `--a-policy` and `--b-policy`. Pass `latest` to both for the comparison that 0.3.0 made.
- `compare_runs.py` refuses two sides that play the same policy, even from two runs. It used to look for a copied save,
  or one learner saved twice, and reported a difference of 0 for two runs that ended with the same model. Reports are
  now `run-comparison-v6` and `policy-evaluation-v16`.
- `experiment_hash` moves in every pack, and `effects_hash` in packs that define effects. `brain_hash` moves in packs
  with a `q` head or `flat_mlp` encoder that has no hidden layers. The network, its first weights and its random draws
  stay the same.
- `inspect --level` no longer prints `Identity only` settings, and its JSON has no `brain.identity_only`. Every layer
  setting that a `q` head or `flat_mlp` encoder still accepts is used.
- The transfer report is now [`policy-transfer-v3`](docs/config-schemas/brain.md#read-the-plan-before-installation). Its
  `reward_identity` values no longer cover curiosity, so do not compare them with those in older reports. The
  `reward_identity` that evaluation reports is a different value and stays.
- A transfer to another day length is refused when a drive term depends on it through a named formula or a terminal
  condition. Only a direct call to `time_in_window` was found before.

### Added

- [Policy transfer](docs/config-schemas/brain.md#transfer-a-trainable-policy-inside-hamlet) accepts a donor with any replay
  type. It used to refuse flat `prioritized` replay.
- [Policy transfer](docs/config-schemas/learner.md#changing-curiosity) accepts any change of curiosity, from one setting to the
  whole kind. It used to refuse with `reward_mismatch`. The report names each changed setting with both values, says when
  the inherited scores include past novelty payments, and shows both day lengths.
- Saves, the metrics database and evaluation reports record the [execution profile](docs/architecture/RUNTIME.md#81-what-is-promised):
  the versions of Hamlet and its libraries, the device and the CPU threads that identical results depend on.
- A resume [names each part of the profile that changed](docs/config-schemas/run.md#continue-with-another-version-or-machine)
  since the save, marks the change in the run's record and continues. A metrics database from 0.3.0 has no profile. Its
  format is the same, so it still opens.
- Every error that stops training ends with the run, the level, the batch and the
  [last safe save](docs/config-schemas/run.md#find-where-a-run-stopped). Only four kinds of error did before.
- A [recording that fails](docs/config-schemas/run.md#recording-settings) says so. The error names the cause and the setting,
  such as `max_queue_size` when the queue is full, even when training has already finished.
- The compiler warns about a claim on a numeric slot that can never be empty. A slot is empty only while its value is
  below zero, so start it at `-1`.
- The compiler and the launch warn when a change of [practice](docs/config-schemas/practice.md) stage can change a
  reward, the curiosity weight or movement. The warning shows the path and says that examples already in replay keep
  their original payments.
- They also warn about a practice transition whose condition can never hold, such as ten samples from a window of five.
- `inspect --level` says that [item placement and timing share one random sequence](docs/config-schemas/items.md#placement-and-substrates)
  in each world, and lists the rules, item programs and effects that draw from it.
- [`compare_runs.py`](docs/config-schemas/comparison.md#choose-what-each-side-plays) compares any two of a save's latest
  learner, its [candidate](docs/config-schemas/candidate.md) and the declared baselines. One save can supply both sides.
  The report says what each side played, the training behind it and how it chose its actions.

### Fixed

- The standalone viewer starts with `--step-delay 0`, which plays without a wait. It refuses a negative delay.
- `HAMLET_DEBUG_ITEMS` lines name the item and its world. They used to give only the event.
- A mistake in `fraction()` inside one of your own [`functions`](docs/config-schemas/functions.md) is reported at its line
  in the function. It used to be an unclassified error at the pack folder.
- A mistake in a command inside an effect is reported at the command's own line. It used to point at the start of the list.
- `inspect` lists every reader of a practice setting. Rewards, the curiosity weight, movement functions and measures
  that name a variable used to be missing.
- A new save that is damaged, incomplete, in another format or from another experiment no longer stops policy play. The
  viewer says once which save it is and why, and loads the next good one. A manual refresh checks the save before it
  ends the open episode.
- A compile no longer fails because an old artifact could not be removed. It warns and names the file, and `inspect PACK`
  reads the artifact that matches the pack.
- The dashboard of a world without space colours a meter as the side panel does. It used another rule.

## [0.3.0] - 2026-12-23

You can now decide what every move does, move one learner between lessons, keep its best model
and watch a world while it trains.

### Breaking changes

**Every 0.2.1 pack needs edits.** The [migration tool](scripts/migration_0_2_1/README.md) makes most of them in a copy.
Run it without `--from-schema`.

```bash
uv run python -m scripts.migration_0_2_1 path/to/old-pack path/to/new-pack
# Settle the fields that it lists, then
uv run python -m townlet.universe validate path/to/new-pack
```

The old path can also be a directory of packs. The new path must not exist yet and must be outside the old one.
The values that the tool writes keep a pack working as it did in 0.2.1. It lists the fields that need your
decision by file and line.

| Declaration | The tool writes | You settle |
| --- | --- | --- |
| `movement`, `functions` | [The standard pair](docs/config-schemas/movement.md), in a pack with space that declares neither | |
| `arena` | [`structure_disclosure: whole_region`](docs/config-schemas/declarations.md#level-arenas) on a grid | |
| `effects` | `subject_disclosure: null` on each agent, global or unobservable effect | [`execution_limits`](docs/config-schemas/effects.md#execution-limits) if the pack runs any command. Add an `effects` declaration if it has none. [`subject_disclosure`](docs/config-schemas/effects.md#subject_disclosure-required) on each observable effect on an item or affordance. |
| `drive` | `novelty: continuing` and `delivery: combined`, `weight: "1.0"` on each `step` and `terminal` term, and `eligibility: continuing` on each `step` term | [`id`](docs/config-schemas/drive.md#1-shape) |
| `brain` | | [`reward`](docs/config-schemas/brain.md#bind-a-reward), the `id` of its drive |
| `terminals` | [`stops`](docs/config-schemas/terminals.md), listing every condition in order | Remove each `outcome`. |
| `measures` | | [`select` and `perspective`](docs/config-schemas/measures.md#choose-what-to-count). `select: "true"` counts every world, as before. An `outcome` rate becomes a terminal rate or an expression. |
| `presentation` | | [`color`](docs/config-schemas/presentation.md#schema), which can be `null`, on each affordance |
| `variables` | `type: int` and a whole `initial_value` (`0`, not `0.0`) for the [clock](docs/config-schemas/declarations.md#clock-period-reference) that `day_length` names | Rename anything called `stride`, now a reserved name. |
| Lists split across files | | [`fragment_order`](docs/config-schemas/declarations.md#identity-fragments-and-order) in each file |

The tool does not check expressions. `validate` does, and each refusal names the file and line.

- [Number fields](docs/config-schemas/declarations.md#numbers) refuse `true`, `false` and quoted numbers, and integer
  fields refuse `64.0`. Write `1e-4` as `1.0e-4`.
- `agent_id` is a [reference](docs/config-schemas/variables.md#references), not a number. You cannot calculate with it or
  compare it with a number, and [`for_each`](docs/config-schemas/effects.md#for_each-command) no longer takes a number as an agent.
- `tick`, `elapsed_ticks` and `duration_remaining` are [integers](docs/config-schemas/effects.md#effect-counters).
  Write `1.0 * tick` when a command stores one in a `scalar`.
- The same seed can play differently. Branches of [`parallel`](docs/config-schemas/effects.md#independent-branches) no
  longer see each other's changes, and random draws in commands and [item replacements](docs/config-schemas/items.md) fall differently.
- [Replacement items](docs/config-schemas/items.md#spawning) arrive differently. A `poisson` schedule spends one
  double precision draw on each due tick and can refuse at any rate. A refused `periodic` replacement waits a whole
  period, and a `random` one tries one position whatever `spawn_count` says
  ([evidence](https://github.com/tachyon-beep/hamlet/blob/b40f5aa2206/openspec/changes/archive/2026-12-23-correct-vfs-lifecycle-outcomes/design.md#what-the-evidence-established)).
- Three of the [execution limits](docs/config-schemas/effects.md#execution-limits) were engine constants in 0.2.1: a delay
  of 1,000 ticks, 10,000 pending blocks per world and a cascade depth of 10. There was no limit on work per tick. Most
  shipped packs declare those values and 100,000 for the work limit.
- Start new training runs. Compiled packs, checkpoints, metrics databases and recordings from 0.2.1 are refused.
- The current formats are configuration schema `8.0.0`, compiled schema `1.105`, checkpoint format `42`, recording
  format `11`, metrics database `12` and viewer protocol `7.0.0`. In 0.2.1 they were `5.0.0`, `1.96`, `37`, `7`, `10` and `4.0.0`.
- Files from development builds of 0.3.0 are refused too.
- Hashes move. `effects_hash` covers the execution limits, `items_appearance_hash` the spawn attempt
  rules, and action and transition identities the source of each read.
- Update `frontend/` together with the engine. The viewer refuses a server that speaks another
  [protocol version](docs/manual/REPLAY_USAGE.md).
- [Evaluation reports](docs/config-schemas/evaluation.md) replace `survival_steps` with `live_transitions`, and success
  and failure rates with the measures you declare.

### Added

- [Movement functions](docs/config-schemas/movement.md), for [falling and gliding](examples/side_view/README.md) or moves of several cells.
  Every pack in `configs/` that has space attaches one that returns its input.
- [`practice`](docs/config-schemas/practice.md) moves a learner between lessons, forward and back.
- [`candidate`](docs/config-schemas/candidate.md) keeps the model with the best training result.
  [`evaluate_policy.py --candidate`](docs/config-schemas/candidate.md#play-the-candidate) plays it.
  A run that declares neither `practice` nor `candidate` learns as it would without them
  ([evidence](https://github.com/tachyon-beep/hamlet/blob/b40f5aa2206/openspec/changes/archive/2026-12-23-connect-training-controls-and-observation/design.md#what-the-evidence-established)).
- [`--watch-world`](docs/manual/UNIFIED_SERVER_USAGE.md#choose-what-the-viewer-shows) shows a world while it trains,
  what the agent saw at each decision and which work was discarded.
- [`--inference-view participant`](docs/manual/REPLAY_USAGE.md#choose-who-is-watching) sends viewers only what the agent itself may know.
- [`--max-world-steps`](docs/config-schemas/run.md#launch-overrides) stops a launch after a number of live transitions.
- [`compare_runs.py --treatment information`](docs/config-schemas/comparison.md#compare-what-a-policy-sees) compares
  two runs that differ only in what the agent observes.
- [Measures](docs/config-schemas/measures.md#choose-what-to-count) can score an expression, choose which worlds count and be left unranked.
- The [`interrupt_effect`](docs/config-schemas/effects.md#interrupt_effect-command) command stops running effects.
  [`interrupted("NAME")`](docs/config-schemas/affordances.md#restarting-a-three-tick-interaction) tells a rule that unfinished work was abandoned.
- [Video export `--config`](docs/manual/VIDEO_EXPORT_USAGE.md) takes labels and colours from a pack.
- Expressions gain your own [`functions`](docs/config-schemas/functions.md), [vector arithmetic](docs/config-schemas/expressions.md#vector-arithmetic)
  and [`one_of`](docs/config-schemas/expressions.md#logic-and-masks).

### Changed

- The [training preflight](docs/config-schemas/run.md#training-preflight) prints what a launch will do before it opens any output.
- Most fixed size limits are now [one memory check](docs/config-schemas/declarations.md#resource-estimates) at launch.
- Spaces of ten or more axes no longer raise a Python `UserWarning`. The compiler's
  [`RESOURCE_WARNING`](docs/config-schemas/declarations.md#resource-estimates) starts above eight axes.
- The `recording` extra no longer installs the unused `ffmpeg-python` package.
  [Video export](docs/manual/VIDEO_EXPORT_USAGE.md) still needs the `ffmpeg` program.

### Fixed

- Renaming a file or naming a calculation no longer changes an experiment.
- What happens in one world no longer changes another world's state or random draws. Worlds still
  train one shared learner. A world checks an item rule's `when` only for its own attempt.
- Training reports count completed and interrupted interactions from the recorded decisions. They used to divide ticks
  by a duration.

## [0.2.1] - 2026-12-20

Use the [migration tool](scripts/migration_0_2_1/README.md)
to copy 0.2.0 configurations to a new directory. The loader does not upgrade old files.
The tool ends by listing the fields you still have to settle in each pack. Settle them,
validate each converted pack, recompile it and start a new training run.

### Breaking changes

- Declare [groups](docs/config-schemas/groups.md) for the agent, items and
  affordances. Each group defines its members, capacity and identity. Move
  world variables to `variables.declarations`. The groups replace the old
  `environment` roster and `variables.item_profiles`. This release keeps one
  agent per independent world.
- Every `token_set` encoder declares `item_join: coordinates` or `item_join: members`.
  Both retain the slot coordinates. The latter also projects member values into
  the owning item. Observed item groups have distinct catalog entries. A mixed
  catalog shares one entry across interchangeable groups.
- Each level now declares `level:` in `levels/<id>/level.yaml`. Move the former
  `curriculum:` fields there, including any pack defaults, and replace `enabled_actions: null`
  with `enabled_actions: {custom: []}`. Artifacts and checkpoints use `level_hash` in place of
  `curriculum_hash`. Set `level.progress_measure` to a measure name or `null`.
  The static clock and adaptive RND consume eligible per-world samples, with
  cuts excluded. A selected measure's declaration now gates exact resume.
- Move `drive.intrinsic` to `learner.intrinsic`. For `adaptive_rnd` declare a
  progress measure, `measure_window` and an absolute `target`. The migrator
  preserves the old duration rule as an explicit live-transition measure.
  See [annealing and provider scaling](docs/config-schemas/learner.md#annealing).
- Declare `learner.reward_transform`. The migration writes `{type: none}`.
  Optional `clip` and `running_scale` affect DQN targets. Replay and evaluation
  retain the original reward. Checkpoints carry the running scale.
- A `q` head must declare `activation`, `layer_norm` and `dropout`, even when its hidden layer
  list is empty. The migration uses `relu`, `true` and `0.0` to retain the former behavior.
  The brain identity changes. The `dueling_q` fields stay the same.
- Every grid arena, including a character map, requires `max_structure_regions`. Use `0` on
  an open grid. The compiler refuses a count above the cap. Each orthogonally connected
  blocked region publishes one `structure` token. Partial vision reports the position,
  extent and count of visible cells only.
- The `item` token gains `item_slot` for joining the item's exposed `variable_element` rows,
  including on the ground. The chosen collection supplies `owner_slot`. The new encoding
  `token-2.1` moves `token_type_schema_hash` from `1bfd0b775e0034eb…` to `5381c6505095d490…`.
- In-world reductions now require a filter and an empty value. Replace the six `*_agents`
  calls with `*_over(value, where: predicate, empty: fallback)`. A filter can exclude the
  world's only agent. A reduction never pools worlds.
- Inlined scalar variables now keep their float32 storage type. A delay that read a
  scalar with an integer formula must supply an [integer expression](docs/config-schemas/effects.md#delayed-work).
- `time_in_window(time, start, end)` uses the active level's `day_length`. Reconcile any
  conflicting fourth argument before migration. Use `perlin_noise` for the gradient field
  previously also named `simplex_noise`. Clock periods and integer literals must fit in
  signed 64 bits. The clock capability enters the identity of checked expressions, so
  action and rule hashes can change even where no window is used.
- Training derives world IDs in order from the positive integer `run.identity.worlds`.
  Strings, floats and booleans are refused. Remove `--world-roster`
  from launch and resume commands. See the roster in `inspect` and `<metrics-db>.run.json`.
- The declaration schema is now `5.0.0`, the compiled schema is `1.96` and the checkpoint
  format is `37`. Effective telemetry v6 records `settings.level_name` and the resolved
  `settings.level`. TensorBoard HParams v6 uses `level_hash`.
- Each pack now requires [`evaluation_worlds.world_ids`](docs/config-schemas/evaluation.md)
  disjoint from every training roster. Each evaluation protocol requires `baselines`.
  Use `--baseline NAME` to score a declared uniform legal or constant action policy
  against the same held-out worlds as a checkpoint.
- Policy evaluation writes `policy-evaluation-v9`. Reports include both rosters, the
  chosen policy, action counts, the winning terminal, outcome and success score.
  A cap counts as zero on the success curve.
- Declare `source_affordance` and `writes` on actions, `expression` on
  variables, and `priority` on rules. Rule writes require `phase`,
  `priority` and `telemetry_label`. Use `null` to select the documented
  derivation. Priorities, including derived ones, must be nonnegative signed
  64-bit integers. Remove the old `effect` label. Replace `composition: clamp`
  and `composition: last_write_wins` with `overwrite` and keep any `clamp`
  bounds. Changing a diagnostic label preserves exact resume.
- Declare `items.arena_capacity`, `max_items_in_world`, `projection` and
  `actions` explicitly. Each item type declares `duration`, `cooldown` and
  named `programs`. Fixed inventory fields and implicit verbs have been removed.
  Review migrated shared pickups. A reference alone leaves the object in
  place, including its position for observation and spawning.
- `items_appearance` requires `items` and each spawn needs `max_total` and
  `when`. Use `[]` for no entries and `null` for no limit or predicate.
  The compiler owns `when_ast`. Give `spawn_item` a `do` list to run for
  each successful creation. Use `[]` when there is no follow-up work.
- Omit `semantic_type` on hidden variables, even if its value was `null`.
  Exposed variables, including clocks, still need `semantic_type` and
  `normalization`. Their labels contribute to observation and resume identity.
- Remove `run.envelope.recording.enabled`. A recording block turns recording
  on. To turn it off, replace the entire block with `recording: null`.
- [Checkpoint names](docs/config-schemas/run.md#checkpoints-and-recordings)
  now identify the save sequence and the next zero-based batch episode.
  For example, `checkpoint_save00001_next00014.pt` is save 1 after 14
  completed episodes. Use the save number for `--rewind-to-sequence`.
  Keep the matching `.pt.sha256` file. Old `checkpoint_ep*.pt` files
  require a fresh training run.

### Constructing interactions

- [Named collections](docs/config-schemas/groups.md#declare-a-collection) hold
  same-world references. Authors choose action names, sources, predicates
  and programs. Selection binds the object before tick values reset. Programs
  can edit membership, move or attach objects, and end their lifetimes.
- Try the [editable YAML examples](examples/collections/README.md). Carry a box,
  monitor it from a distance or apply a per-tick change to every current member.
  Each example uses ordinary declarations.
- [Policy transfer](docs/architecture/BAC.md#210-transfer) checks the source,
  predicate and program requested by each object action. Changing what a provider
  does can preserve the action's meaning for transfer while preventing exact resume.

### Episode measures

- Packs can declare [measures](docs/config-schemas/measures.md) for terminal and outcome
  rates, final scalar values and live transition counts. Training and evaluation record
  the declaration, its hash, each world's reading and the aggregate over eligible worlds.
  A level can replace the whole declaration. The migration writes an explicit duration
  measure for adaptive learners.
- `python -m townlet.universe check` validates sources and prints the latest completed
  sample. Reporting-only edits preserve rewards, observations and resume compatibility.
  The selected progress measure also controls the clock and any adaptive annealing.

### Diagnostics

- Run `python -m townlet.universe check` for token census advice. Compilation
  and text inspection no longer emit the advisory lines.
- `python -m townlet.universe check` warns when a sampled scalar change leaves a value
  close to a literal terminal threshold. The advisory leaves float32 comparisons, episode
  timing and the command's exit status unchanged.
- `python -m townlet.universe check` reports types whose programs, duration
  or cooldown differ while their observations look alike. It accounts for the
  group selector, traits and exposed members. See
  [what the brain sees of an item type](docs/config-schemas/items.md#what-the-brain-sees-of-an-item-type).

### Comparisons and examples

- [Compare two checkpoints](docs/config-schemas/comparison.md) on the same declared
  measure, evaluation seed and held-out worlds. The report includes paired scores,
  terminal outcomes and the configuration families that differ.
- Try the [reference packs](configs/reference/README.md) for a one-meter experiment,
  two dispatch rewards, a solitaire economy and eight mechanics written in YAML.

### Compiler and recording fixes

- Spawning an object leaves other worlds' stored references unchanged.
  Each world has its own allowance for [delayed work](docs/config-schemas/effects.md#delayed-work).
  A replaced effect loses pending work even when due that tick. Finished
  worlds stop advancing effects and drawing random numbers from their hooks.
- [Query the compiler](docs/config-schemas/authoring.md) for structured diagnostics,
  authored schemas and the legal names in an expression. Diagnostics identify the
  reporting stage and the YAML field. Some include suggested edits.
- A cache hit checks the stored declarations against the current pack, including
  order and level overrides. The fingerprint uses the same source snapshot as
  parsing and tracks the versions of libraries that affect compiled values.
- Zero-count grid and random item rules no longer cause unreachable-cell errors.
  [Random placement](docs/config-schemas/items.md) permits overlap with existing
  items and other items from the same batch.
- Frame capture rejects incorrect coordinate types before queueing. The viewer
  shows recording progress during replay and restores checkpoint progress on return
  to live inference.

### Expression capabilities

- Test references with `is_null`, use [integer indices](docs/config-schemas/variables.md#integer-indices)
  for `gather` and `scatter`, and catch known vector width mismatches during compilation.
  Integer storage is exact. Use a separate scalar expression for observations.
- Supply a fallback for a declared affordance's position in levels without that
  deployment. Read [unfinished interactions](docs/config-schemas/variables.md#observe-an-unfinished-interaction)
  with `interaction_progress`.
- [Effect duration](docs/config-schemas/effects.md#duration) accepts an expression
  evaluated at spawn and renewal. The result must be a positive integer tick count.
  The [reference](docs/config-schemas/effects.md) covers capacity for all four scopes.

### Learning study

- The [A44 encoder comparison](docs/experiments/a44-encoder-join.md) found a
  member join that passed all 40 production fits on the training slots. Error
  remained high on unseen slots. This measures representation on a supervised
  task. It does not establish that an agent learns the intended strategy.
- In [six further L0_5 training runs](docs/experiments/teaching-quality-213-training.md#results),
  slower exploration decay raised the count of recorded low-energy sleep episodes
  in each seed. One seed stayed below the declared threshold. All six greedy
  policies waited on every decision in the fresh cohort. Teaching quality remains open.
- The [held-out study](docs/experiments/learning-0.2.1.md) compares checkpoint,
  uniform legal and WAIT policies across three training seeds. It also changes
  the reward settings in a fixed L0_0 world to test low-energy behavior.
- The harness verifies training clocks, final checkpoints and per-world samples
  before combining results. [The protocol](scripts/learning_check/PROTOCOL.md)
  explains the training budgets, paired decision rules and recovery checks.

### Transfer, checking and observations

- [Transfer a published policy](README.md#transfer-a-policy) into a new training run.
  The command checks the source checkpoint, action meanings and transfer policies
  before opening the receiver's training outputs. Keep the `.transfer.json` report
  alongside the receiving metrics database.
- `check` explores alternatives from a snapshot and checks its chosen steps against
  independent replay. Observation publishers reuse visibility masks for each entity
  and its state within one publication.
- Remove the unused checkpoint ending. Recovery validates each committed world's
  recorded ending and can still discard an incomplete suffix.

### Launch overrides

- `scripts/run_demo.py --run-seed S` trains a level on another seed than its declared
  `run.identity.seed` without a pack copy. The run equals that of a pack declaring `S`:
  the level's `run_hash` and each checkpoint's run identity take `S`, and the pack, its
  `config_hash` and its artifact are unchanged. Resume must repeat `--run-seed`.
  A different or missing seed is refused before any output changes. The standalone viewer
  (`python -m townlet.demo.live_inference`) takes the same `--run-seed`, and each checkpoint
  it loads verifies it.
- `scripts/evaluate_policy.py` and policy transfer read the run seed from the checkpoint they
  hold, so a run trained with `--run-seed` needs no flag and no pack copy. They no longer
  compare a checkpoint with the pack's declared seed: an override to `S` and a pack declaring
  `S` are the same run. The run's worlds and episodes and every other identity hash still
  gate against the pack. The seed is used only after the checkpoint's digest, `run_hash`,
  saved world seed and world execution identity agree. When the seed differs from the
  declared one, the tool says so once on stderr. Reports for runs on the declared seed are
  unchanged, and `evaluate_policy.py --seed` is still the evaluation seed.
  `scripts/compare_runs.py` therefore reads a checkpoint on its own seed when the pack
  given for it differs only in the declared seed. Because the declared seed no longer tells
  two runs apart, it refuses one checkpoint given for both sides. See
  [which tools are told the seed](docs/config-schemas/run.md#which-tools-are-told-the-seed).
- Every launch records its seed and episode bound as declared, overridden and effective:
  the `launch_overrides` key of the metrics database's `system_state`, the TensorBoard text
  `Training/Launch_Overrides` and `training.log`. `--episodes` stays a per-launch stop
  bound, and raising it on resume still extends the run. See
  [launch overrides](docs/config-schemas/run.md#launch-overrides). No checkpoint,
  run declaration, evaluation report or telemetry format changes.
- Python callers: `DemoRunner.select_run_seed`, `UnifiedServer.select_run_seed` and
  `LiveInferenceServer.select_run_seed` select the seed before start.
  `UnifiedServer(total_episodes=None)` now means no episode override. `InferenceSession`,
  `serve_live_viewer` and `live_inference.run_server` take a required `run_seed`.

### Python API cleanup

- The parser now returns `ParsedPack` and `ParsedLevel`. Use `AffordancesConfig`
  for the current declaration type. Typed family accessors preserve the effective
  per-level overrides and the on-disk identity of existing 0.2.1 artifacts.
- Remove obsolete action-label helpers, unused effect cancellation and unreachable
  validation paths.
- `load_v21_configs`, the `raw_configs_v21` and `affordances_v2_config` modules and
  the `validate_v21_*` functions are gone. The `ErrorCode` members
  `TEMPORAL_DAY_LENGTH_MISSING`, `LEVEL_DRIVE_MISSING` and
  `LEVEL_DRIVE_EXTRINSIC_MISSING` are removed; the parser already refuses those cases.
- Stage 1 diagnostics now read "Parse pack declarations", and the limits messages
  no longer mention v2.1. `family_schema("affordances")` titles the schema
  `AffordancesConfig`. No hash or artifact changes.

### Item declarations and the group table

- The compiler refuses, naming the declaration to change, a negative item capacity, item
  types declared for an empty item arena, a repeated item type or affordance, and an item
  type whose profile is not declared.
- Each compiled level stores a [group table](docs/config-schemas/groups.md)
  with the agent count, arena size, affordance slots and item rosters.
  Loading checks this table against the declarations. Inspecting the table
  gives a detached copy. Edits to that copy cannot change a running world.
- The [A44 design](docs/design/a44-groups-and-capacity.md) records the
  capacity, identity and encoder decisions. Group declarations contribute
  to `groups_hash`. The token and observation layouts also depend on the
  selected identities, member exposure and traits.

## 0.2.0 pre-release

- Added the learning-check harness and reproducibility protocol in `scripts/learning_check/`.
- A universe compiler that turns a YAML config pack (variables, rules, affordances, effects,
  items, actions, arena, drive, terminals, brain and learner) into one frozen, hash-carrying
  `CompiledUniverse`.
- Meters are ordinary bounded variables, read and written by their bare id. Depletion, recovery and
  cascades are transition rules, and a lethal bound is an authored failure terminal. The `bars`
  family, the `meter` token, cascades, modulations and an affordance's `costs`, `costs_per_tick`
  and `opening_hours` are removed: a price is a `requires` conjunct and a leading command, and
  opening hours are an `available_when` conjunct. Meters publish as `variable_element` tokens, and a
  token-set brain declares `encoder.slot_identity`. The viewer's meter labels, formats, colours and
  critical thresholds are declared in the observer-only `presentation` family.
- A pack compiles to one artifact that serves every level; there is no primary level. The cache is
  `.compiled/universe-<provenance>.msgpack`, one per pack. `compile`, `validate` and `inspect` print
  one row per level, `inspect --level` shows one level, and every consumer (environment, checkpoint,
  transfer, runner) names the level it runs. `--primary-level` and the `primary_level` argument are
  removed.
- Whether a token-set brain can tell two tokens apart is decided per level at compile. A
  feedforward brain that binds tokens refuses two declarations identical in every declared
  parameter and trait under `slot_identity: none`; a recurrent one compiles them, stamped
  `history_only`; a linear row encoder under mean pooling is stamped `sums_only` wherever a token
  type has two or more slots, and still refuses twins whose presence varies. The stamps are
  written to every run record a comparison reads. `slot_identity: learned` gives each declaration
  its own embedding, keyed by its id, and effects their own table. Designers may name shared roles
  as `traits` at the root of variables, effects and affordances. Transfer carries learned identity
  by declaration id and traits by name.
- A vectorized PyTorch runtime: N independent worlds per batch, token observations, grid,
  N-dimensional, continuous and aspatial substrates, and partial observability.
- Declarative rewards: a level's drive is authored as expression terms (extrinsic, shaping and a
  weighted intrinsic term), compiled to a reward program.
- DQN-family learners with feedforward, token-set and recurrent brains, checkpointing with
  exact resume, and a live Vue viewer.
- Requires Python 3.14 or newer; built against PyTorch 2.15.
- `python -m townlet.universe check` steps a level with random legal actions, branches every legal
  action from the same state, and reports actions that always behave identically, actions never legal
  and terminals never fired. It also reports rule conditions that never held, variables that never
  changed or sat on one bound, `requires` that never held or never failed, observations that saturate
  inside their declared bounds, actions writing one variable through both `commands` and `writes`, and
  the structure token count.
- Configs that declare something the engine never uses are refused, such as an item arena with an
  empty catalog. `environment.cascade_graph`,
  `environment.modulation_graph`, `enabled_by_default` and the `on_early_exit` and `on_failure`
  interaction stages are removed. The survival curriculum drops the REST and MEDITATE actions, which
  did exactly what WAIT does.
- Actions and affordances declare when they are legal: every custom action has a boolean `when`
  and every affordance an `available_when`, written in the expression language and evaluated per
  world. Illegal actions are masked out and their writes never run; a level with no possibly legal
  action is refused at compile, and a world that reaches one raises `NoLegalActionError`.
- A level family (curriculum, rules, affordances, terminals, drive, arena, learner, evaluation and
  item appearance) may be declared once at pack scope, as the brain already could. A level that
  declares its own replaces it whole. `run` stays per level.
- The drive's `composition` block (normalize and clip) is removed; no shipped pack used it. The
  reward ledger's composition component remains and carries only the float32 rounding of the
  delivered reward.
- Agent reductions: `sum_agents`, `min_agents`, `max_agents`, `mean_agents`, `any_agents` and
  `all_agents` give a world value computed from its agents' variables, in a global expression
  variable or a transition rule with a global or affordance target. Membership is the world's agent
  roster (one agent per world today). A global containing a reduction is always stored, never
  inlined. A rule with an affordance target refuses `completed()`, `interacted()`, `acted()` and
  `acted_movement()`, which are served only to rules on global and agent targets.
- New expression functions: `completed("NAME")` and `interacted("NAME")` read this step's
  interactions per world, and `fraction(x)` normalises a bounded variable by its declared bounds.
  `distance_to_affordance`, `in_range` and `direction_to_affordance` measure with the substrate's
  declared metric and boundary (shortest path across a `wrap` axis); their metric argument is gone.
- Each level's drive compiles to a reward program carried in the compiled universe and checked on
  load; the runtime evaluates it once per step. A non-finite reward names the term that produced it.
- The drive is authored as reward terms. `extrinsic` and `shaping` are lists of terms, each with an
  `id`, a `kind` (`step` pays on live non-ending steps, `terminal` on the step its named terminal
  wins), a boolean `when` and a numeric `value`, all written in the expression language. The
  intrinsic term declares its curiosity provider, a `base_weight` and a `weight` expression. The
  extrinsic strategies, shaping types, modifier tables and `terminal_rewards` are removed: each is
  now a recipe written as terms (see `docs/config-schemas/drive.md`). Old-shape drives are refused
  where they are declared.
- Potential-based shaping: a `kind: potential` shaping term declares Φ as an expression and pays
  γ·Φ(s′) − Φ(s), with Φ(s′) taken as 0 on any terminal (lethal included), so the shaping leaves the
  optimal policy unchanged. γ is the level learner's `learner.algorithm.gamma`, bound at compile.
- Dependencies raised to their latest stable releases. Frontend npm overrides take `glob` 15 and
  `minimatch` 11, clearing two moderate advisories; CI uses `astral-sh/setup-uv` v10.4.2.
- The live viewer receives canonical action names beside the display labels, so a pack that renames an
  action (INTERACT included) keeps the aspatial view's affordance column.
- `docs/concepts-index.md` maps each mechanic that folded into the general language to how it is
  written now and the test that proves it.
- Training runs on CUDA when a GPU is present, and seeded runs repeat bit for bit on CPU and on CUDA.
- A world's expression results no longer depend on how many worlds share its batch or where its
  row sits. On CPU, `sigmoid` and every float `**` used to round differently in torch's
  vectorised and scalar code paths. `sigmoid` is now `1 / (1 + exp(-x))`, and float `**`
  multiplies out whole exponents up to 64 in float64 and otherwise uses `exp(b · log|a|)` in
  float64, rounded once to float32, with `pow`'s special values. Their bits change on CPU and on CUDA.
- When a phase writes a meter, only the worlds whose write fired are held to its bounds. A world
  that did not write used to be clamped as well, so its meter could change because another world
  wrote the same meter.

Development before this release is recorded in git history.
