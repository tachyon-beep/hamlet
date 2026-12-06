# Townlet

The repository directory is named `hamlet`; the Python distribution and live source tree are
`townlet`. Same project.

Townlet is a deep reinforcement-learning substrate expressed as configuration. World variables,
spatial topology, meters, actions, affordances, effects, items and rewards are authored in YAML,
compiled into a hash-carrying `CompiledUniverse`, and executed through a torch-tensor runtime.
The training runner chooses CUDA when it is available and otherwise uses CPU.

The point is authoring: *from game as experience to writing a game as experience*. The
[product vision](docs/product/vision.md) is that an author can turn an idea for a mechanic into a
running, trainable experiment without writing an environment subclass, observation plumbing or
reward-function class. The currently supported declarations implement part of that vision;
broader cognition, world modeling and authoring experiences remain unfinished.

The survival worlds in `configs/default_curriculum` — eight meters, fourteen declared
affordances, and 3×3, 7×7 or 8×8 grids — illustrate the framework's authoring model.

## Status and verification

Townlet is pre-release: version 0.1.0, classified Alpha, with no general backwards-compatibility
promise. Unsupported declarations and artifact versions fail loudly. Explicitly approved
historical replay adapters retain old artifacts/history for inspection and export and restore
compatible available learned state/clocks; old maskless rows do not enter qualified learning.

**Source review:** `fix/vfs-compiler-remediation-2` at
`6475cc5b377a6f876afad92de48fe221710e96e7`, 2026-11-01 Australia/Canberra, by the
[`PDR-0039`](docs/product/decisions/0039-the-readme-ships-and-its-claims-expire-at-the-merge-to-main.md)
method: a ground-truth sweep against source, a draft from verified facts only, and a separate
adversarial pass. At that commit the compiler-fleet script and the no-defaults linter with its
ratchet passed locally, and all 33 levels of the 28 packs carrying `levels/` (the three negative
VFS fixtures aside) compiled. Hosted CI at that exact head (pull-request runs): Lint and Config
Validation succeeded (runs `41203711050`, `41203710923`); Tests succeeded with 5,531 passed,
16 skipped and 1 deselected (run `41203710897`).

At this review `origin/main` was `11c74398` (PR #54, merged 2026-10-24 UTC). Its per-push Lint,
Config Validation and Tests succeeded, and the nightly Full Test Suite succeeded on each scheduled
run from 2026-10-25 to 2026-10-31 UTC. Local success and historical hosted success are not
results for a new published head. The [current-state record](docs/product/current-state.md) is
dated 2026-10-02 and predates PRs #49, #51, #53 and #54.

The previous review (`project-recovery-4` at `ea9fc5fa`, 2026-10-01) rested on the static-access
qualification at `b70fda104e5061ed2735e8b31b7f8f9caaf99f19`: full local tests, Ruff, Black, mypy,
no-defaults, compiler-fleet validation, direct-parent comparison and frozen CPU qualification
passed at that source. Commands, terminal outcomes and scope are retained in the
[static-access evidence](docs/product/evidence/static-epistemic-access/acceptance.md) and
[local integration receipt](docs/product/evidence/static-epistemic-access/local-integration.json).
They are records for that source, not for later commits. No fresh browser, CUDA, oracle-matrix or
learned-policy convergence campaign is claimed by this source review.

The project remains a rewrite behind a pinned oracle. `oracle-2026-08-17` at
`4222a9176e68e232a0e46c7004183440e27f22c3` is the preserved-behavior reference;
`oracle-2026-08-13` remains history. Frozen source, tags and fixtures do not change to make a
comparison pass. Intended differences belong in the
[divergence register](docs/oracle/known-divergences.md). See [Oracle rules](docs/oracle/ORACLE.md).

## Author a universe

Declarations are identified by content, including nested YAML files. Filenames are transport:
renaming a file does not select a different declaration family. Pack declarations live outside
`levels/`; declarations under `levels/<id>/` belong to that level. Unknown and conflicting
families refuse. See the [declaration contract](docs/config-schemas/declarations.md).

A conventional pack layout is:

```text
configs/default_curriculum/
  experiment.yaml       # declared levels and experiment identity
  stratum.yaml          # pack-wide space kind and movement
  environment.yaml      # meter types, cascade/modulation graphs, affordance vocabulary
  actions.yaml          # custom actions, writes and labels
  brain.yaml            # encoder, memory and head only
  variables.yaml        # canonical state, policies and item profiles
  items.yaml            # optional item catalog
  effects.yaml          # optional effect catalog
  transition_rules.yaml # optional per-tick transition rules
  presentation.yaml     # optional display metadata (discovered by content)
  levels/<level>/
    arena.yaml          # geometry, affordance placement and spawn (spatial only)
    curriculum.yaml     # episode time limit, enabled world features, vision and clock
    bars.yaml           # meters, bounds and cascades
    affordances.yaml    # costs, interactions and hours
    drive.yaml          # reward declarations
    terminals.yaml      # optional episode-ending predicates
    learner.yaml        # algorithm, optimizer, loss, replay, update, behaviour
    run.yaml            # identity and output envelope
    evaluation.yaml     # held-out evaluation protocol
    brain.yaml          # optional COMPLETE replacement brain
    items_appearance.yaml # optional level spawn rules
```

This tree is a convention, not the compiler's discovery rule. The required pack families are
experiment, stratum, environment, actions, brain and variables; the required level families are
curriculum, bars, affordances, drive, learner, run and evaluation. Levels can also declare
[terminals](docs/config-schemas/terminals.md), with per-terminal payments in the drive. Spatial levels
require an arena. Aspatial levels refuse it. Pack catalogs cannot be moved to level scope.
A level brain replaces the complete pack brain; partial patches are not supported. Gamma,
target-update frequency, Double DQN, learning rate and replay capacity are declared in the
level's [learner declaration](docs/config-schemas/learner.md) only.

### Spatial configuration

The pack's `stratum.yaml` fixes what kind of space it uses and how agents move.
For example, `configs/default_curriculum/stratum.yaml` declares:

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

Each spatial level declares its extent, boundaries, affordance placement and
spawn in `levels/<level>/arena.yaml`. For example, `configs/test/items_smoke` uses
this 5×5 arena with one enabled affordance:

```yaml
arena:
  axes: [{size: 5, boundary: clamp}, {size: 5, boundary: clamp}]
  placement:
    resample: every_episode
    affordances:
      energy_station: {type: fixed, at: [1, 1]}
  spawn: {type: random, avoid_affordances: false}
```

A grid can declare a different size or boundary on each axis. A continuous
arena declares one `[low, high]` pair per axis in `bounds` and a `boundary` mode.
Placement must cover exactly the affordances in `curriculum.enabled_affordances`.
See [arena declarations](docs/config-schemas/declarations.md#level-arenas) for the
random placement form.
Changing an arena affects only its level and does not change the pack's movement
vocabulary. Coordinate and egocentric normalization follow the selected arena.
The live viewer supports fewer spatial families than the compiler.

Trial 001 records a historical substrate-swap witness: the survival rules were moved to a
six-dimensional grid through configuration, without source changes. That establishes a specific
compile/reset/step witness, not full support for every topology or a learning result. See
[metrics](docs/product/metrics.md) and [Strata](docs/architecture/STRATA.md).

### Canonical variables and static access

Cut B replaced the separate environment/profile/overlay authoring surfaces with one canonical
variable roster. Each declaration specifies scope, lifetime, initialization, semantic type and
exposure. Scopes are `global`, `agent`, `item` and `affordance`; the batch is N independent
single-agent worlds, so `global` holds one value per world, there is no pair or message scope
(and no `agent_private` scope: privacy is `readable_by`/`exposed_to`), and no scope takes an
authored extent;
item state uses the same contract, qualified by its declared item profile. The authored day
clock is derived from engine `tick`, and a curriculum can refer to its period with
`day_length: {period_of: day_phase}`. See [variables](docs/config-schemas/variables.md).

Read and write policies are required. This is a declaration from the committed
`configs/static_epistemic_access/variables.yaml` witness:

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

Readers are exactly `engine` and optional `agent`, with engine read required. Writers are
`[engine]` or `[]`; an empty writer policy makes the state runtime-immutable. Exposure is
independent: agent-readable state is not directly observed unless `exposed_to: [agent]` is also
declared. Exposure without read permission, missing policies, duplicate roles and unknown actors
refuse. Initialization/reset can initialize immutable storage according to its declared lifetime.

The engine executes actions, effects, expressions, rewards and spawn predicates. Choosing an
action does not grant the policy an agent-write role. Accessors and observation publishers use
one registry-owned immutable policy snapshot; permission changes require a new runtime instance.
Known denied authored targets refuse at compilation, and dynamic operations retain checked
write paths. VTC carries attempted write targets independently of value equality: writing the
old value is still a write. Each VTC commit authorizes its complete VFS target set before publishing
transition bars, dones and state; spawn overrides authorize before allocation/registration.

The witness's actual ADVANCE action changes both public and hidden state. Its named hidden-state
reward remains usable by the engine while direct agent access denies, through direct and
cache-loaded artifacts, two rows and two episodes. Qualified item probes are separately retained.
Static roles do not implement ownership or spatial privacy, engine confidentiality, a Python
sandbox or information-theoretic noninterference: rewards and public derived values can reveal
hidden inputs. See [static-access acceptance](docs/product/evidence/static-epistemic-access/acceptance.md).

### Expressions and transition rules

Variable expressions, action writes, transition rules, effect and interaction pipelines and item
spawn predicates share one expression language and one reference grammar. A bare `x` is a
registry variable read in this world by its declared scope (engine names such as `tick` are also
bare), `bar.m` is a meter of this world's agent, and `item.x` is the state of the item the
context is bound to. Other spellings (`vfs.x`, `self.…`, `target.…`, a bare meter name) refuse
at compile with the accepted spelling named.

Variable expressions can read history (`lag`, `delta`, `moving_average`, `ema`,
`rate_of_change`, `rising_edge`, `falling_edge`; depths and windows are integer literals up to
256), draw randomness (`uniform`, `normal_dist`) and read affordance positions
(`distance_to_affordance`, `in_range`, `direction_to_affordance`; refused in a global
expression, which has no agent row). A draw is a pure function of run seed, episode, tick,
declaration site, world and element: it does not depend on batch size or on unrelated
declarations, and the seed and episode counter travel in the checkpoint. The effects engine
keeps its own generators.

Pack-scope `transition_rules` write VFS variables or meters (`bar.<name>`) at a declared phase.
A meter write commits through the meter path with its declared bounds; one scheduled after
`clamp_and_validate` refuses at compile. See [expressions](docs/config-schemas/expressions.md)
and [transition rules](docs/config-schemas/transition_rules.md).

### Rewards

The current L1 `drive.yaml` is:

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
    adaptive_config:
      threshold: 100.0
      decay_rate: 0.995
      min_weight: 0.01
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

Rewards are configured rather than supplied through a `RewardStrategy` subclass. This declared
surface is not fully implemented: intrinsic strategy selection has unfinished integration. A parsed declaration is
not proof that every field affects execution. See [DAC](docs/config-schemas/drive_as_code.md).

The five default levels share the meter and affordance vocabularies, but differ in what they
deploy and how they play. L0_0 deploys only SLEEP and pins every meter except energy.
Its 3×3 arena ships the multiplicative drive for the Low Energy Delirium lesson. L0_5
deploys SLEEP, EAT, WORK and DOCTOR on 7×7 with L1's meter dynamics, and its drive suppresses
intrinsic reward below 0.2 energy. The clean A/B uses L0_0's world with L0_5's
`drive.yaml` as the treatment, a one-file swap. The behavioural contrast is unmeasured,
pending the lean learning check (#8). See [Low Energy Delirium](docs/teachable_moments/low_energy_delerium.md).

Partial visibility in L2 and active time in L3 change runtime behavior while preserving
the compiled token layout.

## Install

The package requires Python 3.13 or newer; `.python-version` pins 3.13. The retained qualification
used Python 3.13.1, Torch 2.11.0+cu130 and Pydantic 2.13.4. Those are actual execution versions,
not a cross-platform or CUDA qualification claim.

```bash
git clone https://github.com/foundryside-dev/hamlet
cd hamlet
uv sync --all-extras --locked
```

Use `--all-extras` for the development tools: pytest, Ruff, Black and mypy are in the `dev` extra.
The installed project provides `townlet`; no `PYTHONPATH` export is needed. There are no declared
console-script entry points, so use Python modules and repository scripts.

## Compile, train and inspect

Validate without reading or writing a compiled cache:

```bash
uv run python -m townlet.universe validate configs/default_curriculum \
    --primary-level L1_full_observability
```

Compile and inspect:

```bash
uv run python -m townlet.universe compile configs/default_curriculum \
    --primary-level L1_full_observability
uv run python -m townlet.universe inspect configs/default_curriculum \
    --primary-level L1_full_observability --format json
```

`inspect` reports whether the artifact is still fresh against its source pack and, under
`--format json`, where every token row lands (`token_rows`: type, slot, `filler_ref`, offsets).
`--primary-level` is required for compile/validate and directory inspection. Compilation builds
all world levels, with one cache artifact per selected primary level:
`<pack>/.compiled/universe-<level>.msgpack`. The top-level effective brain is primary-level scoped.
Compiled artifacts and training checkpoints have independently versioned contracts. Stale formats refuse.

Set `WORLD_ROSTER` to the authored world-roster-v1 JSON file for the run, then train using the pack root.

```bash
uv run scripts/run_demo.py --config configs/default_curriculum \
    --world-roster "$WORLD_ROSTER" --level L1_full_observability --episodes 10000 --inference-port 8766
```

`--world-roster`, `--config`, `--level` and `--inference-port` are required. The unified launcher runs training and a WebSocket
viewer backend in one process. Artifacts go under
`runs/<run.envelope.output_subdir>/<timestamp>/`: checkpoints with digest sidecars, a metrics
database, TensorBoard data, logs and a config snapshot. This command is a wired entry point;
the current checkpoint did not run a new end-to-end training/browser campaign.

### Resume training at a completed batch

Use the original config pack, selected level and ordered roster. Set `CHECKPOINT_ROOT` to the original checkpoint directory and `METRICS_DB` to the original metrics database. Verify both paths belong to the intended run before launching. Omitting the existing database can select a fresh run.

```bash
uv run scripts/run_demo.py --config "$PACK" --level "$LEVEL" \
    --world-roster "$WORLD_ROSTER" --checkpoint-dir "$CHECKPOINT_ROOT" \
    --metrics-db "$METRICS_DB" --inference-port 8766
```

The metrics database's run sidecar identifies the run. The highest numbered checkpoint in that
run's namespace determines the resume boundary. If that file is corrupt or missing according
to the database's checkpoint frontier, the runner refuses instead of falling back. Resume
removes database rows, recordings and TensorBoard event segments past the checkpoint before
training continues. Each half can move independently. Keep the metrics database with its run
sidecar, recording index and TensorBoard directory, and keep the checkpoint store with its
digest sidecars and recording files. The seven pack and eight level resume hashes cover
network, learner, drive, curriculum, run identity and the existing world declarations.
`run.identity.episodes` sets the declared horizon. `--episodes` only sets the launch
stop bound. Checkpoint cadence and recording settings can change on resume. Truncation uses
the saved recording settings and files on disk before the new envelope takes effect.
`output_subdir` only names a new server launch folder. Evaluation has its own identity
and does not gate learner resume.

A launch takes the database and checkpoint-store writer locks and validates every sink before it
changes any of them, so a refused launch leaves both halves unchanged apart from lock files.
Reopening a run that has already ended, whether on a failed declared horizon, its episode limit or its
environment-step budget, changes nothing.

To deliberately discard progress, add `--rewind-to-sequence N` for an existing checkpoint
sequence. Do not delete checkpoints by hand. A TensorBoard instance that already read the
discarded events needs a restart to forget them.

A checkpoint at the `INITIAL` boundary (a zero-work stop) resumes at episode 0. A completed checkpoint resumes at the next
episode and restores model, optimizer, replay, learning clocks and world state. An open
episode interrupted by shutdown or an exception is not checkpointed. On reaching the
declared horizon the run checkpoints its zero-update verdict,
so reopening does not replay the last episode or train past a failed horizon.

For prioritized replay with `priority_beta_annealing` enabled, importance-sampling beta anneals linearly with completed batch episodes over the declared `training.training_loop.max_episodes`. An `--episodes` override or any other stop bound does not change that horizon, so stopping a run and extending it anneals exactly as one uninterrupted run does. Updates in the last declared episode sample at one step short of 1.0, and beta reaches 1.0 once the declared episodes have completed. With annealing disabled, beta stays at its initial value.

Configure `training.training_loop.checkpointing.interval` in completed batches.
The runner does not publish a bootstrap checkpoint. It publishes at the declared
interval and on a clean stop. A zero-work stop can publish a final checkpoint
whose boundary is `INITIAL` and whose completed count is zero. Failed open
episodes do not get a final publication.

The frontend runs separately:

```bash
cd frontend
npm ci
npm run dev
```

The live viewer still has model-readiness, checkpoint freshness and control/transport gaps;
watching agents move is not evaluation or convergence evidence.

Serve a checkpoint separately:

```bash
uv run python -m townlet.demo.live_inference <checkpoint_dir> 8766 0.2 10000 \
    configs/default_curriculum L1_full_observability
```

Training resume and serving share an identity gate. Before loading weights it checks the
checkpoint format version, VFS, action count, the architecture-appropriate token/layout
contract, the selected primary level, seven pack hashes, and nine level hashes
including the effective brain, reward and arena. A mismatch refuses ordinary resume.
For example, changing one boundary in a level's arena refuses resume on `arena_hash`
without moving `stratum_hash`. Resume restores persistent-lifetime VFS state and the random
draw state (run seed and episode counter).
Permission-only changes in ordinary or qualified item state move variable/VFS identity and
refuse exact resume; so does a hidden variable's `semantic_type` (through
`variable_schema_hash`, a `vfs_hash` input) or its expression text (through the compiled
expression programs). Both also move `variables_hash`, the declaration's canonical content
(declaration order and file placement are transport, not identity). Transfer is a distinct
operation. The compile-cache fingerprint (`metadata.config_hash`) is not stamped into
checkpoints: it hashes each file's parsed YAML with its path, so a file rename, a list reorder or
a split across files moves it while every semantic hash stays put; a comment edit does not.

## Architecture and completion

| Area | Present implementation | Remaining boundary |
| --- | --- | --- |
| Compiler | Nested declaration discovery, typed/scoped validation, compiled token and transition products, cache and CLI | Not every authored failure is yet a complete structured diagnostic; some command lowering remains runtime-owned |
| Strata | Multiple spatial families and vectorized torch state | Edge/action/renderer semantics are uneven across families |
| Universe as Code | Meters, affordances, effects, items, variables, rewards, terminals and transition programs | Some accepted settings and lifecycle/item semantics remain incomplete |
| Brain as Code | Composable encoder, memory and Q-head with independent learner, run and evaluation declarations | Cognitive topology, personality, goals, panic/compliance and think-loop graph are not implemented |
| Observation | Seven typed token families, compact serialization, masked publishers, policy-authorized registry/item plans | Agent-token capacity is zero by construction: the batch is independent single-agent worlds and agents-per-world cannot be declared; held-item/locality relationships are incomplete |
| Integration/UX | Training, checkpoints, live server, Vue observer and recording machinery | Experiment controls, terminal lanes, randomness isolation, model handoff and browser journeys need further qualification |

T15 learner changes (2026-11-02) cover recorded historical legality, backend readiness,
recurrent objectives and finite TD telemetry. T16 runner wiring consumes the canonical effective
brain, resolved replay policy and declared warmup, with an explicit fresh PER sampling stream
and a beta horizon measured in declared episodes. [BAC status](docs/remediation/bac/STATUS.md) records package
qualification and remaining native/runtime/learning requirements. These bounded notes do not
refresh the broader dated source/CI review above.

BAC remediation remains in progress: 28 qualified, 38 remaining, 66 total. The bounded CPU replay repair now rejects malformed mutable payloads before issuing installation authority. At R85, all 109 replay regression cases and 49 sequential owner cases passed; independent execution repeated the same 49 owner cases. CUDA, remaining caller integration and programme gates remain open. See the [shared and flat/PER replay contract](docs/remediation/bac/CURRENT-REPLAY-CUSTODY-CONTRACT.md), [recurrent replay contract](docs/remediation/bac/CURRENT-RECURRENT-REPLAY-CUSTODY-CONTRACT.md) and [BAC status](docs/remediation/bac/STATUS.md).

The RNG custody core provides scoped CUDA admission, idle enrollment and immutable own-invocation completion outcomes. R109–R113 activates 18 healthy flat/PER local contracts with fixed immutable descriptors and lazy canonical-class policy resolution. Numeric controls exercise real producer data/copy/priority/archive paths under CPU CUDA seams. See the [core contract](docs/remediation/bac/CURRENT-RNG-CUSTODY-CORE-CONTRACT.md), [replay contract](docs/remediation/bac/CURRENT-REPLAY-CUSTODY-CONTRACT.md) and [evidence index](docs/remediation/bac/EVIDENCE-INDEX.md) for source bindings and bounded results.

R113's historical checkpoint records 1,203 PASS / 2 affected-replay peer-wait FAIL across 1,205 distinct cases. The test-only peer-observer repair is qualified at R115 on 54 unique affected-replay cases. R116 closes the bounded cold-import gap with five actual strict cases plus core 89, activation 67 and producer 840: 1,001 unique PASS, with 31 children included. Counts from different candidates are not added. Full B, B6 post-poison GPU capability, actual parent outcome ownership/lock handoff, recurrent and ordinary-runner integration, real one-/two-GPU qualification, global typing, full/default suites, coverage ≥70%, slow/learning checks, fresh final reviews and exact-final-remote CI remain open. The offered 16-worker CUDA server has no established access or GPU topology. P0 common transport adoption supplies no hardware or application qualification. Programme accounting remains 28 qualified / 38 remaining / 66 total. This remains unreleased work in progress. See [BAC status](docs/remediation/bac/STATUS.md) for current evidence and retained failures.

The bounded CPU manual physical component now supports genuine stepping, temporal DAC work and delayed-command routing. R148 records 212 PASS / 3 FAIL across 215 integrated cases, including all 34 manual cases; three causal passes overlap, and five independent adversarial cases pass with an actual fork witness. The three failures belong to the known G4 replay-lineage path and overlap the earlier 18 restore obligations. Packet F, C3, full RNG/device/outer-completion integration and actual hardware remain required. Global mypy still fails with 12 diagnostics. The P1 ASCII repair is boundedly adopted; P2 repair GREEN and repinning remain unrun, and P4 remains qualified against old P1 d91d only. Work is paused at the user’s request; the [pause handoff](docs/remediation/bac/PAUSE-HANDOFF-WIP25.md) records exact pins and resume steps. Accounting stays 28 qualified / 38 remaining / 66 total; see the [WIP25 evidence index](docs/remediation/bac/EVIDENCE-INDEX.md) for exact source identities, preserved failures and open gates.

The token-set encoder requires a `linear` or `interaction_mlp` row encoder before
`mean` or `attention` pooling. Interaction encodes each row's descriptor and live
payload jointly, with a required hidden width. A linear encoder followed by mean
pooling cannot distinguish some descriptor/value reassignments. The
[brain reference](docs/config-schemas/brain.md) describes all three network slots.

T19 exposes caller-bound `LaneOutcome` snapshots and an immutable global `ClockLedger`.
Current programmatic population rollout uses an actual world reservation, owned reset record
and owner activation. On an accepted rollout, the environment invokes the population's bound
claim before physics. The population captures the environment's canonical rewards in replay,
services the retained curiosity context, and then advances its authoritative vector clock.
The environment binds its runtime and claim callback once before world custody; reward
composition receives provider raw values and per-row runtime scales separately. Bounded
parent repairs retain failed multi-batch request custody and refuse replacement restore
installation after world roles become bound. See the
[current reward-flow API](docs/remediation/bac/CURRENT-CANONICAL-REWARD-FLOW-CONTRACT.md).

At frozen R17 candidate `b0e3814b`, root reports 139 cases passing: 61 native producer,
47 parent and 31 ENV cases. Fix3 has Astra SPEC/QUALITY and execution approval; global
Ruff, Black, Expr and NoDefaults600 pass. This integration remains unreleased.
Genuine mixed participation, stable-owner completed restore, same-BANK transfer/reset, parent
consumption of native clock/history correlation, ordinary runner/oracle callers and final joint
qualification remain required in [BAC status](docs/remediation/bac/STATUS.md).
The [owned-outcome reference](docs/architecture/BAC.md#owned-lane-outcomes-and-global-clocks)
and [API units reference](docs/remediation/bac/options.md#owned-lane-outcomes-and-global-clocks)
describe the broader completion and clock contracts.

The token type schema is the transfer contract; the serialization layout is per universe. At
`6475cc5b` every one of the 33 compilable levels has `token_type_schema_hash`
`de093a6e9f59924e` (2-D and 3-D grids, GridND, continuous and aspatial packs alike), while
`total_dims` ranges from 19 to 474.

`CompiledUniverse` is a frozen dataclass, not a deeply immutable object graph. World products and
runtime state remain separate concerns. The completed static-access work seals permission
authority for a runtime instance; it does not close whole-artifact immutability.

The declaration-store work is accepted in two bounded cuts:
[Cut A](docs/product/evidence/declaration-cut-a/acceptance.md) implements files-as-transport;
[Cut B](docs/product/evidence/declaration-cut-b/acceptance.md) unifies canonical variable
semantics and typed scope. [Static epistemic access](docs/product/evidence/static-epistemic-access/acceptance.md)
adds the checked finite policy contract and its identity/evidence closure. Those acceptances do
not complete the entire authoring product.

The token-recovery milestones and their historical learning witness remain retained. M4 is a
versioned deterministic engineering qualification at `9d4e942f`, not a multi-seed statistical
convergence study of the current default scenarios: four token architecture/aggregation cells
passed their prescribed L2 survival floor under a fixed budget. See the
[M4 evidence](docs/product/baselines/2026-09-m4-token-regression/) and
[metrics](docs/product/metrics.md). No new learning result is inferred from local unit tests or
static-access qualification.

## Differential qualification

The public harness compares the preserved oracle and current implementation using declared
pack/level/seed/device inputs:

```bash
uv run python -m townlet.oracle.harness --cell default_curriculum:L1_full_observability
```

It creates or verifies a detached oracle worktree under `.oracle/`, runs both sides in separate
processes, and writes reports under `runs/differential/<run-id>/`. The sides read different
explicit pack roots: frozen `oracle_fixtures/` and live `configs/`. `--scripted` replays the old
side's actions on the new side.

The matrix declares eight CPU cells and eight CUDA cells. CUDA rows explicitly skip when not enabled.
L0_0 and L0_5 are outside the matrix because their authored content now differs from the oracle.
Acceptance compares observation, action, reward and done streams plus provenance hashes. A
registered divergence must match its declared field/stream/crash shape; unexplained differences,
stale allowances and empty or all-skipped runs fail. A registered observation difference does
not authorize changing actions, rewards or dones.

The register contains DIV-001 through DIV-016. Cut B's DIV-014 and static access's DIV-015
append measured variable/VFS causes without widening historical stream allowances; DIV-016
(episode lanes, 2026-10-02) adds no matrix binding or stream allowance. No entry has been added
since, and no harness run is recorded for the later compiler/VFS changes: whether they move
oracle streams or hashes is unmeasured. DIV-015 also binds a complete frozen/live byte inventory for the six matrix packs. The direct-parent
static-access comparison independently requires unchanged streams and resets; it does not
inherit historical observation suppression. The qualified implementation's parent and frozen
CPU reports, attributions and raw-evidence reconstruction are linked in its
[acceptance record](docs/product/evidence/static-epistemic-access/acceptance.md).

## Checks and CI

Run locally:

```bash
uv run ruff check .
uv run black --check src tests
uv run mypy src/townlet --show-error-codes
uv run python scripts/no_defaults_lint.py src/townlet/ --whitelist .defaults-whitelist.txt \
    --ratchet .defaults-ratchet
uv run python scripts/validate_compiler_cli.py
uv run pytest
```

The ratchet holds the whitelisted no-defaults count to the committed ceiling in
`.defaults-ratchet` (614 since `a2ea8a84`): the linter fails above or below it, so a removed default
must lower the file in the same change; that the ceiling is never raised is review policy, not a
mechanical check. Bare pytest deselects only the `perf` wall-clock tests (`-m "not perf"` in
`pyproject.toml`); no `slow` deselection remains. Some skips do not depend on hardware (one
deferred test skips unconditionally; others depend on fixture contents or an ffmpeg binary). The
suite is gated on hosted CPU runners; the two tests that failed on a CUDA host from
test-side device placement were fixed by PR #59. The pack smoke test discovers current positive packs, constructs
two CPU lanes, resets and steps them; this is a finite-output/contract gate, not a training
qualification.

Four GitHub Actions workflows are configured with Python 3.13 and `uv sync --all-extras`:

| Workflow | Configured trigger and checks |
| --- | --- |
| Lint | Push to `main`/`project-recovery*`, PR; Ruff, Black, mypy, no-defaults with ratchet |
| Config Validation | Push to `main`/`project-recovery*`, PR; public compiler CLI fleet |
| Tests | Push to `main`/`project-recovery*`, PR; config validation then pytest across all runner CPUs (`-n auto`) |
| Full Test Suite | Dispatch and nightly `0 6 * * *`; config validation then pytest across all runner CPUs (`-n auto`) |

The compiler-fleet script excludes `aspatial_test`; the pytest pack smoke gate exercises that
pack separately. The three named negative VFS fixtures are expected compiler refusals.
No workflow installs Node, runs frontend tests/build, runs the oracle, launches the unified demo
or qualifies learning. `frontend/package.json` provides local `npm test` and `npm run build`
scripts; their presence is not a new browser/build acceptance result.

Workflow files describe what is configured. A hosted success claim requires terminal checks at
the exact published head, and a main-merge success requires its actual landing record. Historical
hosted readings are retained in [product decisions](docs/product/decisions/), including
[PDR-0145](docs/product/decisions/0145-gate-2-executed-for-the-fifth-merge-29-stale-claims-22-omissions-and-nine-defects-in-the-drafts-corrections.md)
and [PDR-0146](docs/product/decisions/0146-the-fifth-merge-landed-at-ea3648db-and-work-continues-on-project-recovery-4.md).
They are not results for any later head.

## Known work ahead

- Reconcile shipped scenarios and BAC configurations, wire experiment controls, repair terminal
  lane/replay/metric accounting and isolate evaluation/serving randomness before relying on new
  convergence claims.
- Complete reward strategy/composition consumption and command/time lifecycle contracts.
- Complete carried-item observation and item identity/locality/capacity. The batch is N
  independent single-agent worlds; shared-world populations (and with them agent tokens and
  pair or message state) wait on a declarable agents-per-world count. Qualified static access
  does not solve those relationships.
- Make the viewer's loaded model, run identity, controls, reconnect and replay states truthful;
  add meaningful frontend/browser gates.
- Deliver BAC cognition and execution graphs, a second genuinely different configuration-authored
  world, and a portable trained-policy export path. No Murk integration is qualified here.

These are engineering and research boundaries, not a claim that a successful small demonstration
has completed the product. [Current state](docs/product/current-state.md) and
[roadmap](docs/product/roadmap.md) record the current priorities.

## Documentation

- [Vision](docs/product/vision.md): intended product, audiences and anti-goals.
- [Current state](docs/product/current-state.md), [roadmap](docs/product/roadmap.md) and
  [metrics](docs/product/metrics.md): dated status, priorities and measurements.
- [Product decisions](docs/product/decisions/), [PRDs](docs/product/prds/) and
  [trials](docs/product/trials/): contracts, acceptance boundaries and authoring witnesses.
- [Architecture](docs/architecture/HLD.md) and [config declarations](docs/config-schemas/declarations.md):
  implementation/design guidance. Check current consuming source when older prose conflicts.
- [Documentation map](docs/README.md): directory trust levels. Archived material is history.

## License

MIT. See [LICENSE](LICENSE).
