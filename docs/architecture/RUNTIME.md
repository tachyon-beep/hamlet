# Runtime: how one training run executes

Document date: 2026-12-11, updated 2026-12-13 for main 00f971ec.
Status: Decided design. Rulings are John's, 11-13 Dec 2026, numbered as in
[OPEN_QUESTIONS](OPEN_QUESTIONS.md) (decisions log: [CHANGES](CHANGES.md)).

File:line evidence cites main 07b865072 (11 Dec) unless it names 00f971ec. *Landed since*
notes mark what PRs #121-#125 changed on 12-13 Dec; where a note and older text disagree,
the note is current. **A44 update, 19 December 2026.** Sections 3, 5 and 11
cover the group table, named collections and item lifecycle on the schema 5 integration tree.
**20 December 2026 update.** Sections 6, 7 and 8.2 cover the current
training receipts, checkpoint 39 and measured policy and replay costs.
Historical source line references refer to the revisions above.

This document describes the half of the code that turns a compiled artifact into a trained
policy: the environment, the population, the training loop, exploration, custody and resume,
telemetry, evaluation and serving, and the runtime side of effects and items. It is written for
a reader who wants to know what happens, in what order, when a run executes. It is not a code
tour, and it does not repeat what the pillar documents own:

- [VFS.md](VFS.md): the variable store, transition phases, access control and tokens.
- [UAC.md](UAC.md): what a pack can declare, including effects and items.
- [BAC.md](BAC.md): brain slots, the DQN update in detail and the token bridge.
- [STRATA.md](STRATA.md): spaces, movement and arenas.
- [COMPILER.md](COMPILER.md): how a pack becomes the artifact.
- `AGENTS.md`: the agent model (an instanced variable group, a bound brain and an action set),
  brain binding and scoping, and the path from today's model to several agents per world.
- `EXPERIMENTS.md`: measures and "done", group reductions, comparing experiments, settings
  tiers and the evolution proposal.

`README.md` is the authority for what ships; where this document and README disagree, README
wins and this document has a bug. File and line references are to main `07b865072` unless they
name `00f971ec`.

---

## 1. Status

| Capability | Status | Evidence |
| --- | --- | --- |
| The artifact is the only world input; no runtime module reads YAML | Built | `resolve_launch` compiles once (`config/resolved_launch.py:38`); grep finds no YAML reader under `environment/`, `population/`, `training/`, `exploration/`, `demo/`, `recording/`, `effects/`, `items/` |
| N independent single-agent worlds (S1) | Built | `items/manager.py:225-227` ("world i = agent i"); README "Several agents in one world: Intended" |
| One tick: legality, phases, effects, clamp, terminals, reward | Built | `environment/vectorized_env.py:1464-1604` |
| Batch episode with per-lane outcomes and explicit end reasons | Built | `demo/runner.py:1670-1990`; `training/episode.py:16-21` |
| One brain (online and target network, one optimizer, one replay) for every world | Built | `population/vectorized.py:399-470` |
| DQN / Double DQN; uniform, prioritized, sequential replay | Built | `training/dqn_learner.py:77`; `population/vectorized.py:457-470` |
| Explicit clock ledger for every cadence | Built | `training/clock_ledger.py:13-53` |
| Curiosity: `rnd`, `adaptive_rnd`, `icm`, `count_based`, `none`; shared or per world | Built | `config/exploration_policy.py:32,100-109`; `exploration/provider_factory.py:29` |
| Identity-keyed randomness (world draws, selection draws, effect and item streams) | Built | `vfs/random_draws.py:1-13`; `exploration/action_selection.py:17-24`; `effects/manager.py:333-344`; `items/manager.py:201-211` |
| Exact resume from batch-episode checkpoints; checkpoint as authority; rewind | Built | `demo/runner.py:400-535,1009-1081`; README "Checkpoints and exact resume: Shipped" |
| RNG custody, including the #120 restore-token fix | Built, and stays (q34 revised 13 Dec, §8.6) | `exploration/rng_custody.py:369-375,1216-1231`; at 00f971ec the checkpoint captures live Python, Torch and CUDA state (`training/native_rng.py:158-168`, `demo/runner.py:943`) |
| Command draws for actions, items, affordances and effects | Built | [Command streams](../../src/townlet/effects/streams.py) bind each episode and count invocations by site and subject within a tick |
| Per-batch-episode training telemetry (#120) | Built | `training/telemetry.py:1-12`; `population/vectorized.py:783-871` |
| Evaluator, live viewer, recording and replay | Partly built | `demo/policy_evaluation.py:1-17`; `demo/inference_worker.py:1-8`; recording criterion `periodic` only (`config/run_config.py:29`); viewer and video 2-D only (README) |
| Held-out evaluation worlds (q56) | Built in 0.2.1 for checkpoints and named baselines | [Evaluation declarations](../config-schemas/evaluation.md), §10 |
| Learning check (#8) | Built on the declared evaluation roster | [Results by level and policy](../experiments/learning-0.2.1.md) |
| Progress from declared measures | Built | Per-world outcomes, time caps and final values feed the [selected progress measure](../config-schemas/measures.md#measure-progress). |
| Staged curriculum | Target (not built) | `curriculum/factory.py:6-8` builds `StaticCurriculum` only; its stage is always 0 (`curriculum/static.py:12-16`) |
| Transfer between levels | Built | [Training command](../../README.md#transfer-a-policy) through `demo/policy_transfer.py` and `training/transfer.py`, before the receiver's first episode. |
| Several agents per world; several bound brains; brain scoping | Target (not built) | Section 13; `AGENTS.md` |
| Pareto tracking and evolutionary operators | Target (not built) | Promised by `population/base.py:1-26`; nothing implements them |

---

## 2. Purpose and boundaries

The runtime's job is narrow: execute one compiled level, train one policy on it, and publish
what happened so that one run can be compared with another.

**Inputs.** A training run takes three inputs.

1. the compiled artifact and the level the run trains on, produced by `resolve_launch`
   (`config/resolved_launch.py:38`), which discovers the pack and runs the compiler once.
   *Landed since (#124, 00f971ec):* the artifact holds every level of the pack, with no primary
   level; `resolve_launch` compiles the whole pack and returns the selected `level_name` beside it
   (`config/resolved_launch.py:38-100`), and a checkpoint stamps that level as `level_name`
   (`training/checkpoint_utils.py:84,418`);
2. command-line limits such as `--episodes` and `--rewind-to-sequence`, and the `--run-seed`
   override (`demo/runner.py`). *Landed in 0.2.1 (#89):* `--run-seed` selects a launch view of the
   artifact whose level carries that seed and its `run_hash`
   (`CompiledUniverse.with_run_seed`). The run records the seed and the episode bound as
   declared, overridden and effective ([launch overrides](../config-schemas/run.md#launch-overrides)).
   A launch that starts before it holds a checkpoint is told the seed this way: training,
   resume and both viewers. Evaluation and policy transfer hold a checkpoint, so they read the
   level on the checkpoint's recorded seed (`follow_checkpoint_seed`,
   `training/checkpoint_utils.py`) and do not compare it with the pack's declared seed. An
   override to `S` and a pack declaring `S` are the same run, and every other identity still
   gates against the pack.
3. the output directories (checkpoints, metrics database, event files, recordings).

The compiled [run](../config-schemas/run.md) expands `run.identity.worlds` in numeric order,
starting with `w0`. See the roster in `inspect`. The run records it in
`<metrics-db>.run.json` and checkpoint state. Resume verifies the same IDs and order.

Everything about the world, the brain, the learner and the run envelope (seed, world count,
episode count, checkpoint interval, recording) comes from the artifact, or for the seed from
the launch view of it that `--run-seed` selects. After compile, nothing
in the runtime reads a pack file. This is what makes two runs comparable: two runs with the same
artifact hashes, roster and seed are the same experiment.

**What the runtime does not decide.** It never invents a default for an authored value. Where a
declaration is missing the compiler refuses before the runtime starts. The runtime's own
constants are limited to logging cadence (`HEARTBEAT_INTERVAL`, `SUMMARY_INTERVAL`,
`demo/runner.py:247-248`) and one unused constant (section 12).

The level declares the seed, count and episode horizon in `run.identity`. Its
envelope carries recording and checkpoint settings. The run has one source for
the world count.

> **John's ruling (12 Dec 2026, RUNTIME.md §14 q1):** The world roster is kept in the run (`run.identity.worlds`), not in a separate file, so the world count is stated once.
> Implemented in 0.2.1 (q58).

---

## 3. The S1 model and what it means for every structure

**The ruling.** On 2026-10-25 John ruled that a batch is N independent single-agent worlds
("S1"; recorded in `docs/remediation/STATUS.md` §3, which #125 deleted; at 00f971ec the rule is
`CONTRIBUTING.md:120-123`, "Worlds are independent"). `run.identity.worlds` sets N. Each world holds exactly
one agent, and world *i*'s agent is row *i* of every agent-scoped tensor.

**Why it was ruled that way.** Running N copies of one world in lockstep on one device is how the
runtime gets throughput, and the ruling makes each copy an independent sample. It also makes
isolation checkable: the S1 check is a **world-0 differential**. Two runs that differ only in
world 0's actions must leave worlds 1 to N-1 bitwise identical. The remediation re-review ran it
over every compilable level (`STATUS.md` §5, "world isolation ... RNG never diverged"). The probe
scripts lived under `docs/remediation/rereview-2026-10-31/verify_R4/probes/`, deleted with the rest
of `docs/remediation/` in #125; it is not a standing test in `tests/` *(inferred from grep; the
integration tests check world isolation for items and effects, for example
`test_item_spawn_effect_world_isolation.py`)*.

**What S1 shapes.** Every structure below is sized and keyed by world:

| Structure | Shape under S1 | Evidence |
| --- | --- | --- |
| Agent-scoped variables (meters included) | one row per world | `vfs_registry.agent_state()` indexed by lane, `population/vectorized.py:1941` |
| `global` variables | one value per world, `[num_worlds]` | `environment/vectorized_env.py:826-833` |
| Agent position and velocity | `[N, position_dim]`, substrate state, not a registry variable | `environment/vectorized_env.py:578-589` |
| Affordance positions | `[N, slots, position_dim]` | `environment/vectorized_env.py:537-539` |
| Item arena | row = world × pooled arena size + slot | `items/manager.py`, [VFS §9.1](VFS.md#91-capacity-and-storage) |
| Collection member | fixed slots of instance ids per owner in one world, with `-1` for each vacant slot | `vfs/collections.py` |
| Active effects | keyed by world, agent row or item row | `effects/manager.py:158-164` |
| Action, legality mask, reward, done | `[N]` / `[N, A]` | `environment/vectorized_env.py:1351-1378` |
| Q-network, optimizer, replay | one each, shared by every world | `population/vectorized.py:399-470` |
| Epsilon | one global value | `config/exploration_policy.py:799-800` |
| Curiosity predictor | one shared, or one per world (`intrinsic.scope`) | `config/exploration_policy.py:100-109` |

**Each world owns its simulation draws.** The simulation seed, roster ID
and accepted episode sequence bind the world independently of its row.
[VFS draws](../config-schemas/variables.md#random-draws) also use the tick,
site and element. [Commands](../config-schemas/effects.md#command-draws)
use `townlet.simulator.command-draw.v2` and a separate invocation count per
operand and bound subject within that tick. One scratch generator per drawing
world serves the ordered calls in each operand. It is reseeded at the next
operand. The item manager retains its own stream for placement and appearance.
Exploration draws use the decision tick. Shared learning can still change
the policy or a shared curiosity bonus between decisions.

The code names S1 at about 70 places (`grep -rn S1 src/townlet`; 77 lines at 00f971ec), mostly in
`effects/` and the rules and variable configs. Section 13 lists what has to change to lift it.

---

## 4. Process map

```
DemoRunner (demo/runner.py)            owns the loop, sinks, checkpoints, the boundary authority
  ├─ VectorizedHamletEnv (environment/) N worlds: registry, positions, affordances,
  │    ├─ ActionExecutor, AffordanceEngine    action executor, effects, items, terminals,
  │    ├─ EffectManager (effects/)            reward program, token encoder
  │    ├─ ItemManager (items/)
  │    └─ RewardCalculator, TerminalProgram (compiled)
  ├─ VectorizedPopulation (population/) one brain: online/target net, optimizer, replay,
  │                                     DQNLearner, ClockLedger, lane outcomes
  ├─ ExplorationRuntime (config/exploration_policy.py) epsilon selector + CuriosityBank
  │    └─ CuriosityBank (exploration/scoped_curiosity.py) shared or per-world providers
  ├─ StaticCurriculum (curriculum/)     the completion clock
  └─ sinks: metrics DB (demo/database.py), TensorBoard (training/tensorboard_logger.py),
            event files, EpisodeRecorder (recording/)
```

The runner binds every owner to the environment's boundary authority at start
(`demo/runner.py:1566-1580`). That binding is what lets a later restore check that every piece
of state it installs belongs to the run it is restoring.

---

## 5. One tick, end to end

A tick is one call of `VectorizedPopulation.step_population` (`population/vectorized.py:2080`),
which calls `VectorizedHamletEnv.step` (`environment/vectorized_env.py:1351`). Every world steps
in lockstep. A world whose agent is done is frozen: it still occupies its row, but nothing writes
to it.

**Selection (population).**

1. Read `active_on_entry = ~dones` (`population/vectorized.py:2164`).
2. Forward the online network for the live rows (`_rollout_q`, `population/vectorized.py:1823`).
3. Read the legality masks: each action's `when` predicate and each affordance's
   `available_when`, evaluated per world (`environment/vectorized_env.py:725-769`, mask built
   by `action_mask_builder.py`).
4. Select epsilon-greedily among legal actions with per-world selection draws
   (`population/vectorized.py:1847-1876`, `exploration/action_selection.py:27-83`). A live world
   with no legal action is an error (`NoLegalActionError`), not a silent no-op.

**Physics (environment, `_advance_physics`, `environment/vectorized_env.py:1464-1604`).**

5. Suppress illegal custom-action writes, snapshot affordance availability, and evaluate the
   potential Φ(s) if the drive declares one (`:1470-1478`).
6. Run the action phases in order, with the engine's two steps at their phases
   (`_run_action_phases`, `:1730-1758`): `before_movement` rules and writes; **movement** and its
   meter costs (`action_executor.py:54-110`); `after_movement`; **interaction** resolution,
   instant and multi-tick, with costs and affordance effects
   (`affordance_engine.py:123-191,214`); then the remaining action phases. Each run of phases
   commits its writes through the registry's engine write check (`:1804-1814`).
   *Landed since (#121, 00f971ec):* the engine charges no cost of its own. A movement or
   INTERACT cost is an authored rule (`phase: after_movement` with `acted_movement()`, or a
   condition on `acted("INTERACT")`, as in `configs/default_curriculum/rules.yaml`), and an
   affordance's price is a `requires` conjunct plus a leading command in its list
   (`config/affordances_v2_config.py:36-40`; `affordance_engine.py:124-161` runs only the
   affordance's command lists). The phases run at `vectorized_env.py:1744-1774`.
7. `tick` phase: passive depletion. `after_tick`: threshold cascades (`:1494-1498`).
   *Landed since (#121, 00f971ec):* both phases hold only authored rules; depletion, recovery and
   cascades are transition rules the pack writes, not engine steps (`vectorized_env.py:1479-1482,
   1781-1788`; the deleted `bars` family is refused with that advice, `universe/declarations.py:23-28`).
8. In worlds live on entry, run the delayed commands due at this tick,
   then tick active effects. Drain any zero-delay commands they scheduled
   and commit the writes before the next phase (`vectorized_env.py:1504-1548`,
   `effects/delayed.py:57-75`).
9. Run `after_effects`, then `clamp_and_validate`. Apply the declared bounds
   to item state too (`vectorized_env.py:1550-1556`).
10. Advance the clock to k+1 and publish it as the registry's `tick`
    (`vectorized_env.py:1558-1560`).
11. **A44.** Items age in the worlds live on entry. Expired instances leave
    the world and all collections before the engine evaluates expression variables
    and commits history once for the new instant. This keeps a derived
    `count(bag)` consistent with the next action mask.
12. **Events and stops.** For each world live on entry the compiled program
    evaluates every declared condition on the committed state. It records all
    matches in declaration order and ends the world at the first matching ID
    in `terminals.stops`. A meter reaching its bound can end play only if the
    author declares a condition and selects it as a stop. See
    [events and stops](../config-schemas/terminals.md).
13. Step counts advance for worlds live on entry. The item manager processes
    respawns for those worlds. Spawn predicates read the expressions just
    committed in step 11 (`environment/vectorized_env.py`).
14. **Reward.** The program bound to the brain evaluates the eligible terms
    and novelty, then applies the declared delivery expression to the realised
    components. Inactive worlds receive zero. See [drive](../config-schemas/drive.md).
15. Agent-scoped scheduled effects of newly done worlds are cancelled; the hour flips; the
    observation is encoded; successor masks are built, and a live world with no legal successor
    action is refused (`:1560-1580`).

**Admission (population).**

16. The population checks that the environment returned exactly the transition it was handed
    (`population/vectorized.py:2220-2251`). This check is custody, section 8.
17. Live rows go to replay: flat rows with their successor legality mask, or appended to each
    world's open episode for recurrent brains (`:2286-2307`).
18. Curiosity admits the transition and services its predictor
    (`exploration.admit_and_service`, `:2309`).
19. The clock ledger advances; if `total_steps % train_frequency == 0` the learner runs
    (`:2335-2341`).
20. Worlds that became terminal are finalised as `authored_terminal` lane completions
    (`:2353-2358`).

At the episode step cap, an authored stop on the same transition takes
precedence. A world still live at the cap bootstraps from the actual
successor observation and its legal actions.

---

## 6. One batch episode and lane outcomes

A **batch episode** is one reset of all N worlds followed by ticks until every world is done or
`level.episode.time_limit` is reached (`demo/runner.py:1670-1990`).

1. **Reserve.** The environment issues a reservation: the world IDs in lane order and each
   world's next episode sequence (`demo/runner.py:1696`, `vectorized_env.py:2132`).
2. **Begin and reset.** The population binds those identities, begins the batch with its
   planned horizon, and resets every world; curiosity begins its episode; the environment
   activates (`demo/runner.py:1696-1708`). The runner starts every declared lane; the API can
   retire worlds (`retired_world_ids`) but the runner passes none.
3. **Tick** until all worlds are done or the cap is reached (`demo/runner.py:1749-1910`). A world
   that ends early stays frozen until the batch ends. Its row costs compute but writes nothing.
4. **Cut the survivors.** Each world still live at the end is flushed with an explicit reason:
   `cap`, or `budget` if a step budget ran out (`demo/runner.py:1929-1955`).
5. **Commit.** The population publishes one `LaneOutcome` per world and commits the batch once:
   the clock ledger's `completed_batch_episodes` advances, epsilon decays, and curiosity and the
   curriculum record the outcomes (`population/vectorized.py:1648-1697`, `demo/runner.py:671-860`).
6. **Judge the declared horizon.** When the run reaches `run.identity.episodes`, it fails if no
   optimizer update ever ran, naming the declarations that prevented one
   (`demo/runner.py:837-853`, `population/vectorized.py:873`).
7. **Publish** to the sinks, then checkpoint if the interval is due (`demo/runner.py:2146-2150`).

**Lane outcomes.** A `LaneOutcome` carries the batch index, world ID,
episode sequence, planned horizon, reward totals, policy entropy and an
`EpisodeCompletion`. The completion records the reason, live transition
count, final observation and state. An `authored_terminal` identifies the
stop selected in declaration order. The event history retains all matches.
`cap` records a time limit. The author selects and interprets samples with
[measures](../config-schemas/measures.md). A budget cut leaves an
unfinished world unscored.

**Interrupted episodes.** A shutdown discards the open batch. On failure,
`DemoRunner._report_failed_episode` can retain confirmed lane endings
privately for diagnosis. Already finished worlds keep their original ending.
An unfinished lane with confirmed steps records `shutdown` after a keyboard
interrupt or `failure` after other errors. The runner discards the
uncommitted batch from training history, published recordings, progress
and scores. A completed batch whose observer failed after acceptance keeps
its original result. Operator diagnostics identify the last published
save, which may predate the latest completed batch.

**Decisions and physical rows.** In a 32-world control, 31 worlds finished
on tick one and one finished on tick 32. The learner saw 63 eligible
transitions in 32 ticks. The policy computed 1,024 rows to preserve exact
scores. Gathering only the live rows changed every single-world result on
both tested devices. Only live decisions enter training. A fixed mask keeps
inactive recurrent states unchanged without gathering or scattering those
rows. See [timing, memory and exactness checks](../../openspec/recovery/repairs-4-to-6.md#policy-work-after-worlds-finish).

---

## 7. Learner cadence and the completion clock

**One clock per unit.** `ClockLedger` (`training/clock_ledger.py:13-53`) is an immutable reading
replaced only by the population. Each schedule reads exactly one of its fields:

| Ledger field | Advanced by | Read by |
| --- | --- | --- |
| `vector_ticks` | every tick | `learner.update.train_frequency` (`population/vectorized.py:2340`) |
| `eligible_transitions` | live rows per tick | conservation checks; step budget (runner) |
| `optimizer_updates` | each successful Q update | target sync (`dqn_learner.py:125-129`), LR scheduler, horizon verdict |
| `completed_batch_episodes` | each committed batch | epsilon decay (`config/exploration_policy.py:799-800`), PER beta (`population/vectorized.py:741-749`), checkpoint interval |
| `predictor_*` | curiosity receipts | curiosity service accounting |

`validate_settled` checks the units against each other, for example that admitted predictor rows
never exceed eligible transitions (`clock_ledger.py:33-42`).

**Launch accounting.** Replay feasibility uses the strongest proved
episode bound, sample availability and update cadence. After overrides
and resume, preflight narrows the remaining opportunity to the accepted
boundary and requested limits. Each live vector step must fit as a whole.
A positive budget below the first step produces `no_work`. A shorter run
can retain replay without an update. The [training receipt](../config-schemas/run.md)
specifies the reason, limits and counters. `attempted` and `retained`
measure this launch. `lifetime` describes the identified checkpoint.
Use that checkpoint's evidence when comparing runs, including earlier saves.

**The learner.** `DQNLearner` (`training/dqn_learner.py:77-280`) does vanilla or Double DQN with
targets computed from the recorded successor legality mask, never the current environment's
masks (`training/q_targets.py:17-80`). It is driven only by its replay batch and has no world or
population clock of its own. Learning waits until replay is ready: enough retained transitions
and enough sampleable units for the declared kind (`population/vectorized.py:763-781`). BAC.md
§2.5 has the update in detail.

**Replay kinds.** `uniform` and `prioritized` hold flat transitions; `sequential_uniform` and
`sequential_prioritized` hold whole episodes for recurrent brains
(`config/learner_config.py:135-183`, `population/vectorized.py:457-470`). Every world writes to
the one buffer, so replay mixes worlds by design.

**The completion clock (q19).** `level.progress_measure` selects one declared
[measure](../config-schemas/measures.md#measure-progress) or `null`. The population
records the sample alongside each lane's outcome. Before accepting the batch the
runner checks those samples against the episode readings. A retry uses the same
completion. The static curriculum remains at stage 0 and records one value per
eligible world completion. Its progress field reports signed improvement from the
previous sample. Cuts contribute no value. There is no implied score for duration.

**Curiosity annealing.** `learner.intrinsic.strategy: adaptive_rnd` requires the
named measure. Each provider accumulates eligible individual values, in accepted
lane order for shared providers. The [annealing rule](../config-schemas/learner.md#annealing)
compares the full window's mean and sample variance to the declared target and
threshold. The checkpoint includes history and current weight. Reporting a batch
mean does not turn that mean into a training sample.

**The learning check.** The [protocol](../../scripts/learning_check/PROTOCOL.md)
trains three seeds per level and evaluates the final checkpoint against the declared
uniform and constant policies. In the [0.2.1 study](../experiments/learning-0.2.1.md)
the primary measure is episode length on two held-out worlds (q19, q56). L0_0
reached the cap, L0_5 gained 1.18 steps over WAIT and L1 lost 2.15. In a separate check
with exploration turned off, L0_5 and L1 always chose WAIT. The earlier
study in #125 used extrinsic return on the training roster.

> **Open question for John:** is the curriculum meant to be static? Today "curriculum" means a
> completion clock plus the level's `time_limit` and observability settings. If staged progression
> is not coming back, the `stage` fields, `transition_events`, the runner's transition logging and
> the recording CLI's `--stage` option are dead surface. If it is, its advance rule should read the
> declared measure above, not survival.

> **Answered (12 Dec 2026, CHANGES.md q19 and q45):** staged progression is intended, as Curriculum as Code (CAC.md, the sixth pillar), which supersedes today's static completion clock; its advance reads a declared measure, not survival time.

---

## 8. Custody and resume

### 8.1 What is promised

README promises that a run stopped by Ctrl+C or killed outright resumes to the same results as an
uninterrupted run (tested on CPU for each brain family), and that the same seed on the same device
gives a bit-identical observation and reward trace; CPU and CUDA are not claimed equal (README,
"Checkpoints and exact resume" and "Determinism"). Exactness is what lets two runs be compared
tick by tick, and it is what made the refactors since October checkable: #120 reports 69 levels
tracing bitwise equal before and after.

### 8.2 Checkpoints are taken only at batch-episode boundaries

A checkpoint is one of two kinds, `INITIAL` or `COMPLETED` (`training/load_modes.py:56-80`). It is
written after a batch commits, when `completed_batch_episodes` is a multiple of
`run.envelope.checkpoint_interval`, and at the declared horizon (`demo/runner.py:143-145,2146-2150`).
Because no checkpoint is ever taken mid-episode, mid-episode state (open effects, item timers,
recurrent hidden state, curiosity's pending rows) never needs saving; resume restarts the next
batch from a clean boundary. A checkpoint holds the network, optimizer and scheduler, replay,
clock ledger, curiosity bank, curriculum state, `persistent`-lifetime variables
(`config/variables_config.py:34`, `vfs/registry.py:795`), the world boundary (each world's next
episode sequence) and the process RNG state (`training/native_rng.py`).

Format 39 records the command draw domain, verified work counters,
transfer report digest where applicable and replay payment evidence. Keep
older saves with the version that wrote them. The loader checks the
episode binding, counters and generator state before installation. A
recipient checks its own [transfer report](../config-schemas/brain.md#transfer-a-trainable-policy-inside-hamlet)
before resuming. In one 96-decision run, shutdown after decision 62 meant
62 attempted transitions and 15 updates but 32 retained transitions and
eight updates. Resume reproduced the uninterrupted 96 transitions and 24
updates. A deliberate budget of 62 retained 62 transitions and 15 updates.

Capturing a recoverable boundary differs from publishing a file. For flat
uniform replay, each capture owns independent blocks of new rows. A
[five-episode run](../../openspec/recovery/repairs-4-to-6.md#retaining-a-boundary-and-publishing-a-save)
made 20 transitions and 13 updates. Six captures copied 20 replay rows
instead of 60, reducing replay traffic from 9,420 to 3,140 bytes. The final
publication also assembled 3,140 bytes in ring order. Other replay modes
retain complete snapshots.

The filename in 0.2.1 encodes both the publication sequence and the
next batch episode. Save 1 after 14 completed episodes is
`checkpoint_save00001_next00014.pt`. The matching digest appends `.sha256`.
Publication and cleanup check both numbers under the same store lock.

### 8.3 The checkpoint is the authority

The latest verified checkpoint decides where the run is. On start the runner selects it under the
run's writer locks, checks it against the metrics database's recorded frontier, then truncates
every sink (metrics rows, recordings, event files, staging) back to that checkpoint before writing
anything new (`demo/runner.py:400-535`). The database can detect a missing publication but cannot
override a newer verified file. `--rewind-to-sequence` selects an older verified checkpoint and
removes everything newer (`demo/runner.py:416-421`, `training/checkpoint_utils.py:1183-1225`).

### 8.4 Restore and its refusals

Restore prepares every component before it installs any of them, and installs them under one
restore attempt bound to the boundary authority (`demo/runner.py:171-241`). A checkpoint is
refused, before any sink changes, when:

- its SHA-256 sidecar does not match (`training/checkpoint_utils.py:912-950`);
- the compiled identity or a resume-gating hash family differs (`assert_checkpoint_identity`,
  `training/checkpoint_utils.py:598`);
- the curiosity scope changed (`demo/runner.py:1034-1038`);
- the launch selects another seed than the run trained on, by `--run-seed` or by leaving the
  override out (`DemoRunner._require_recorded_seed`; the hash-family gate above would refuse
  it too, this check names both seeds). The viewers apply the same check to each checkpoint
  they load (`recorded_seed_refusal`, `training/checkpoint_utils.py`);
- the world execution identity (resume hash, roster membership, seed) differs
  (`config/world_roster.py:75-77`, `demo/runner.py:189-190`);
- the device profile differs (`demo/runner.py:420,430`);
- it holds more completed transitions than the run's step budget allows (`demo/runner.py:1053-1058`);
- any nested value fails its exact schema check (`population/vectorized.py:2836-3110`).

### 8.5 RNG custody

Several owners draw from process-global RNG (torch CPU and CUDA, Python `random`, NumPy): curiosity
providers' initialisation and training, replay sampling, CUDA admission. RNG custody
(`exploration/rng_custody.py`) is one process-wide admission domain: each participant enrols, runs
its draws inside an admitted operation, and can capture and restore its own generator state
without disturbing anyone else's. A restore is prepared first, producing a token, and installed
later. Curiosity banks hold per-world generator state when `scope: per_world`
(`exploration/world_curiosity_state.py:550`); parent custody (`exploration/parent_custody.py`,
`environment/parent_custody.py`) limits which owner may call which during a restore.

**The #120 fix.** Before #120 a prepared restore token went stale whenever any participant in the
process joined, left, was garbage-collected or enrolled a device, so an unrelated garbage
collection between prepare and install could refuse a valid restore. Now the token records its own
participant's membership and goes stale only when that membership or its device set changes
(`exploration/rng_custody.py:369-375,1216-1231`). The deliberate refusals were kept, each with a
test (commit `2002cf304`, "RNG custody").

### 8.6 What custody costs

Counting only modules whose job is custody, restore or checkpoint validation:

- about 5,700 lines across `rng_custody.py`, `curiosity_checkpoint.py`, both `parent_custody.py`
  files, `restore_attempt.py`, `native_rng.py`, `checkpoint_utils.py`, `load_modes.py`,
  `sink_truncation.py` and `run_lock.py`;
- about 1,200 lines of `population/vectorized.py` (checkpoint capture, validation and restore,
  `:2428-3650`);
- about 1,250 lines of `environment/vectorized_env.py` (world identity, receipts, participation and
  episode custody, `:107-345,1940-2948`).

That is roughly 8,000 of the package's 77,500 lines, before counting the custody share of
`world_curiosity_state.py`, `scoped_curiosity.py`, `replay_contract.py` and
`config/exploration_policy.py`, which mix it with real work. Most of the step-time validation in
section 5 (step 16, the `_participation_*` checks) is custody too.

> **Open question for John:** is bitwise-exact resume a fixed requirement? It buys the strongest
> regression check the project has and exact run comparison. It costs about a tenth of the code,
> and every new stateful component (several brains, an evolution step, a new replay kind) must
> join it before it can ship. A cheaper contract would be "resume continues from the checkpoint's
> learned state with fresh randomness", keeping exact same-seed determinism for uninterrupted
> runs only.

> **John's ruling (11 Dec 2026, after the Gemini review triage; revised 13 Dec, next block:
> live custody stays):** re-seeding at episode boundaries is fine. Resume no longer restores live generator state: at each batch-episode
> boundary every random stream is re-seeded deterministically from the run seed and that
> boundary's counters (for world streams, the world id and its next episode sequence, as §3
> already keys them). Same-seed determinism for an uninterrupted run stays. This retires the
> capture-and-restore half of RNG custody (§8.5) and the prepared-token machinery, so new stateful
> components (agents per world, several brains, evolution) need no custody work to join.
> README's "Checkpoints and exact resume" will need rewording when this lands.

> **John's ruling (13 Dec 2026, revising q34):** live mid-episode RNG custody **stays**, because
> it works and is tested. The 11 Dec ruling above meant that re-seeding is a nice to have behind
> other priorities, not a wish to remove working code. So capture-and-restore of live generator
> state (§8.5) is kept alongside episode-boundary re-seeding of the per-world streams, README's
> "exact resume" promise stands, and nothing is to be removed. What is built at 00f971ec matches
> this: command streams re-derive from the run seed, world ID and episode sequence at every
> episode boundary (`effects/streams.py:28-56`), item streams the same way
> (`items/manager.py:206-214`), and each checkpoint still captures live Python, Torch and CUDA
> state (`training/native_rng.py:158-168`, `demo/runner.py:943`). New stateful components (agents
> per world, several brains, evolution) still have to join custody before they ship (§13.5).

> **Proposal (not decided):** re-seed at every boundary in uninterrupted runs too, not only on
> resume, and key learner-side streams (replay sampling, curiosity initialisation) by the run seed
> and the completed batch-episode count. Then a resumed run still matches an uninterrupted one,
> so the exact-resume promise in §8.1 can be kept at a fraction of today's cost. CUDA
> nondeterminism is unaffected either way.

---

## 9. Telemetry, metrics and recording

**Per-batch telemetry (#120).** Every operation training performs accumulates on the device during
the batch, with no host syncs, RNG draws or mode changes, and is read once at publication
(`training/telemetry.py:1-12`). The families are Learner, Brain, Replay, Drive (each authored
term's sum and fire rate), Curiosity and policy entropy (`population/vectorized.py:783-871`,
`demo/runner.py:1785-1792`). TensorBoard is the sink; the tag table is in
`docs/manual/TENSORBOARD_INTEGRATION.md`.

**Metrics database.** In the run's SQLite database (`demo/database.py`), the `episodes` table
records slot zero's live transition count, completion reason, selected terminal ID
and delivered ledger alongside the batch totals. `system_state` also retains
matched events and the effective measurement declarations, samples, aggregates
and exclusions for each committed batch.
The owned batch in `system_state` records each lane. Export validates the
completion reason in both records, including lanes beyond slot zero. Resume
uses the checkpoint frontier in this database and checks only the rows it
will keep.

**Recording.** Set `run.envelope.recording` to null to turn recording off.
A [recording block](../config-schemas/run.md#checkpoints-and-recordings) records one lane on episodes
selected by the `periodic` criterion, the only one the recorder executes (`config/run_config.py:17-46`,
`recording/recorder.py:279-282`). Format 10 frames carry state, action, entry
and successor legal masks, Q-values, each term and its ledger, realised
novelty inputs and delivery, interaction and event facts, active effects
and, where present, the entry hour. See the
[recording reference](../manual/REPLAY_USAGE.md#storage-format). Recordings are written through a
bounded background drain and indexed in the metrics database. `python -m townlet.recording` exports
video, 2-D grids only (`recording/video_renderer.py`, README).

---

## 10. Evaluation and serving

**Evaluator.** `scripts/evaluate_policy.py` verifies a published checkpoint in `inference`
mode. It scores the network (`greedy_eval` or `mc_dropout`) or a declared baseline
(`uniform_legal` or `constant`). All choices use the same physical action masks and
[declared protocol](../config-schemas/evaluation.md). Each world contributes its own
actions, duration, end reason, reward by drive term and any declared measures. A report
describes one policy. A learning claim requires a comparison.

**Events and measures.** The [episode results](../config-schemas/evaluation.md#episode-results)
identify each world's matches, selected stop and closure reason. A cap supplies
a duration and a real final state. Each declared measure has its own perspective
and filter. Empty selections display their authored empty result with zero
samples. Only a selected directed measure can advance the curriculum clock
or curiosity schedule. The viewer shows the selected reward metric alongside
the delivered amount, including the adjustment and rounding ledger.
Failed work stays outside ordinary episode rows and recordings.

**Held-out worlds (q56, #88).** A single pack-level `evaluation_worlds.world_ids`
declaration fixes the ordered roster. The compiler checks it against every training level.
The evaluator verifies the original source geometry before constructing fresh worlds,
persistent state and episode cursors. Physical draws use the evaluation seed, world ID
and world episode sequence, starting at 1. Changing a run's training width or training
history leaves these inputs intact. For a per-world curiosity snapshot the caller names
one training source per held-out ID. Each evaluation world receives its own copy. The
live viewer still projects the checkpoint's actual training worlds.

For [Monte Carlo dropout](../config-schemas/evaluation.md#pairing-and-isolation),
both modes key each layer, call boundary and feature to the evaluation seed,
world ID, episode sequence and that world's eligible selection count. The
viewer or evaluator computes the masks on device and selects the batch in a
stable world order. A second request on the same tick gets a new mask. A
diagnostic read leaves the count unchanged. Training retains native dropout.

> **John's ruling (11 Dec 2026):** both evaluator fixes land before step B (AGENTS.md §5).

> **John's ruling (12 Dec 2026, accepting the proposal of 11 Dec):** evaluation uses a **held-out world set declared
> once per experiment** (in `evaluation.yaml`, or the cohort declaration of a comparison,
> EXPERIMENTS.md §4): its own world ids, disjoint from the training roster, and a fixed count.
> Every run in a comparison is scored on that same set, so results no longer depend on how many
> worlds a run trained on, and no run is scored on worlds it trained on. The training roster
> stays a run input; whether it may default to `w0..wN-1` from `run.identity.worlds` is a separate,
> smaller question (§14 Q1).

> **John's ruling (12 Dec 2026, [OBVIOUS] default accepted, CHANGES.md q58):** The training roster may be derived from the world count (`w0..wN-1`), expanded at compile and shown by `inspect`; a value derived visibly from a declared one is not a hidden default.
> The training roster is derived in 0.2.1 (§2).

**Live viewer.** The unified server runs training in a thread and the viewer in a spawned child
process, so building the viewer's policy and resetting its worlds never touch the trainer's RNG
(`demo/inference_worker.py:1-8`, `demo/unified_server.py:1-12`). The child polls for new verified
checkpoints and swaps the served policy (`demo/live_inference.py:450-475`), and serves a websocket to
the Vue frontend. It also replays recordings selected by run, lane and episode (#120). The map is
drawn for 2-D grids and aspatial worlds only (README). *Landed since (#121, 00f971ec):* the
viewer's critical cue for a meter comes from the pack's optional, observer-only `presentation`
declaration (`critical_below`/`critical_above`, `config/presentation_config.py:1-16`), which the
server forwards to the frontend (`demo/live_inference.py:304-312`); it enters no hash and nothing
the agent sees.

---

## 11. Effects and items at runtime

UAC.md covers how effects and items are declared. At runtime:

- **Effects** live in one world each, in stores keyed by world, agent row, item row or
  (world, affordance) (`effects/manager.py:158-164`). They tick once per step
  after the `tick` and `after_tick` phases and before `after_effects` (section 5, step 8).
  The live mask prevents writes in worlds already done on entry. A spawn over the declared per-scope cap is refused and reported in the step's info
  (`vectorized_env.py:1593-1597`). An admission cascade that is denied rolls back registry storage,
  scheduling, items and RNG (`effects/admission.py`). Rollback restores the
  command generator and invocation counts, including whether the world had
  allocated either before the attempt. *Landed since (#125, 00f971ec):* the declared cap,
  `max_active_effects`, is itself capped at 64 per scope at compile (`CONFIG_LIMIT_EXCEEDED`,
  `universe/validation/limits.py:27,74-79`), and `for_each: active_effects` is refused at compile (`effects/collections.py:31-34`).
- **Effect writes and bounds.** STATUS §7.4 records that effect writes to meters were not clamped
  at commit. Since #119 meters are bounded variables and `clamp_and_validate` runs after the effects
  tick, so those writes now look clamped *(inferred from the phase order, not run)*.
- **Items** occupy the world's pooled arena. The [item manager](../../src/townlet/items/manager.py)
  checks each group's live limit, the ground limit, cooldown and free rows.
  Each live instance counts once, regardless of membership or location. A
  successful spawn takes the lowest free row. The step's
  `info["item_group_capacity_refusals"]` gives group-limit refusals by world
  and group. Episode logs also include refusals during initial placement.
- **Selection and commands.** An [object action](../config-schemas/items.md#actions)
  declares the source, predicate and program to run. The action mask and
  execution use the same selection rule. The first matching instance that
  provides the program becomes `self` and `item`. The actor is `target`.
  The pack can insert or discard a reference, place an object on the
  ground, attach it to a spatial parent or clear its placement. All
  preserve its arena row. Inside `spawn_item.do` each successful creation
  binds the new instance as `item` and `target`. A refusal skips that body.
- **Removal and expiry** unregister the item from VFS, clear references and
  spatial attachments, discard its effects, cancel its delayed work and return
  the row to the pool. The item's cooldown and the appearance rule's respawn
  schedule apply. Work already in progress checks that the original instance
  still owns the row. A newly allocated item cannot inherit the old one's
  commands. A refused immediate effect cascade rolls back item removal as
  well as spawning, including collection contents, attachments and timers.
- **Iteration** over a named collection captures its live members in slot
  order. Each body binds `target` and `item` to that instance. The original `self` stays separate. If that owner
  disappears, commands requiring it stop affecting the world. Other live
  targets can still be processed. See the [command reference](../config-schemas/effects.md#for_each-command).
- **Writes that bypass the access check.** Movement costs, affordance costs and multi-tick costs
  write the agent-state tensor directly (`action_executor.py:90-92`, `affordance_engine.py:174-177,258`),
  and effect admission swaps `registry._storage` (`effects/admission.py:101-109`). These are engine
  writes, but they do not pass through `authorize_write`, so a variable's `writable_by` does not bind
  them *(inferred)*. Costs can name only meters (`affordance_engine.py:176`, `_get_meter_idx` at `:361`).
  *Landed since (#121, 00f971ec):* engine costs are gone, so the first three writes no longer
  exist: a cost is an authored rule or command and goes through the same write path as any other
  (§5, step 6), and a price may name any bounded variable (q26). Effect admission still swaps
  `registry._storage` (`effects/admission.py:101,109` at 00f971ec).

---

## 12. Known gaps and orphaned code

Rechecked on main `07b865072` by grep over `src/` and `scripts/`. "Tests only" means no caller
outside `tests/`.

**Gone since the read-up (deleted by #120):** the heat map and its database table,
`agent/token_diagnostics.py` (its diagnostics moved into `QNetwork` and the telemetry).

**No caller at all:**
- `VectorizedHamletEnv._handle_instant_interactions` (`vectorized_env.py:1870`, `action_executor.py:306`)
- `ActionBuilder.get_substrate_actions`, `get_custom_actions` (`action_builder.py:64-70`)
- `EffectManager.get_observable_agent_effects` (`effects/manager.py:531`)
- `VectorizedHamletEnv.EFFECT_OBS_SLOTS` (`vectorized_env.py:354`; `:347` at 00f971ec), a fixed constant nothing reads
- `AgentRuntimeRegistry.get_owned_batch`, `get_curriculum_stage(_tensor)`, `get_survival_time(_tensor)`
  (`population/runtime_registry.py:210-231`); no `src/` caller *(the read-up listed these as tests only)*

**Host syncs in the step path (triage of the Gemini review, 11 Dec 2026):** `action_executor.py:249-251, 259-261, 274-276` call
`torch.where(...)`, `.item()` and `torch.unique` per tick, and `token_publishers.py:1112-1113`
calls `torch.nonzero(...)` and `.tolist()`. Each waits for the GPU. They already scale with the
number of worlds; several agents per world multiplies them, so "no host sync in `step()`" is a
reasonable acceptance test for the agent arena (§13.1).

**Tests only:**
- `env._execute_actions` (`vectorized_env.py:1760`) and `ActionExecutor.execute`
- `AffordanceEngine.get_affordance_action_map`, `get_num_affordances` (`affordance_engine.py:327,340`)
- the manual physical stepping path: `bind_manual_execution` and `ManualPhysicalSession`
  (`vectorized_env.py:681-715`, `environment/manual_physical.py`, 288 lines; still without a `src/`
  caller at 00f971ec, `vectorized_env.py:686`)
- `VectorizedPopulation.select_greedy_actions`, `update_curriculum_tracker` (`population/vectorized.py:2012,2408`)
- replay adapters `ReplayBuffer.push`, `PrioritizedReplayBuffer.push` (`prioritized_replay_buffer.py:466`)

**Accepted but inert:** `ExplorationStrategy.update(batch)` and `compute_intrinsic_rewards(obs)` are
abstract on the base class (`exploration/base.py:52-77`); ICM raises on both (`icm.py:204-208`) and
the production path uses `admit_and_service` instead.

**Duplicated:** three `NullItemManager` classes (`effects/manager.py:34`, `effects/context.py:26`,
`environment/null_managers.py`).

**Contradicted:** `population/base.py` describes "Pareto frontier tracking" and "genetic reproduction"
(lines 1-26); its only abstract method is `step_population`. BAC.md §2.5 says "the ordinary runner has
not adopted" the bind/begin/commit protocol, but the runner now calls `bind_episode_worlds` and
`begin_batch_episode` every batch (`demo/runner.py:1697-1698`).

**Gaps that are not dead code:** no staged curriculum (section 7), n-step or soft target (README), no model export; the
pending token hash move has not landed (`MeterTokenPublisher` still exists,
`token_publishers.py:486`, and the token spec still carries `lethal_min`/`lethal_max`,
`universe/dto/token_spec.py:505-506`); multi-tick progress has no token lane *(inferred)*.
*Landed since (#121, 00f971ec):* the token hash move landed. `MeterTokenPublisher` and the
`lethal_*` fields are gone. A meter publishes `variable_element` tokens. In 0.2.1
each blocked region publishes one `structure` token under the declared grid cap (q30).
[STRATA §7.4](STRATA.md#74-walls-and-the-structure-token) describes the visible geometry.

---

## 13. Several agents per world and several brains (target, not built)

`AGENTS.md` defines the agent model: an agent is an instanced variable group with a bound brain and
an action set, and items and affordances are variable groups without a brain. A brain can be scoped
to all, half, one or a random set of agents, and the user can nominate pairings explicitly. This
section says what the runtime must change to run that. None of it is built, and S1 forbids it today.

> **John's ruling (11 Dec 2026):** several agents per world comes first, under the one brain a
> level already declares; several brains follow (AGENTS.md §5, step B then step A). So the first
> runtime change is the agent arena and per-agent rows in section 13.1. John's ruling of the
> same day is that the user picks, per brain, between a **shared** network (one owner: one
> network, replay, learner and epsilon over every agent row) and a **separate** network per
> agent; it is a required user-tier setting with no default (AGENTS.md §4.1). Shared is the
> cheaper runtime path; separate must still be declarable, and it brings the per-owner split of
> section 13.2 forward into step 1, with one owner per agent instance. (Narrowed by q54: step B
> ships `per_agent: shared` only, keeps the setting required and refuses `separate` until the
> next step, so the per-owner split follows step B.) Several brains after that
> come in John's order: cooperating inside one agent, then competing inside one agent (AGENTS.md
> §4.1).

### 13.1 What changes, structure by structure (target, not built)

| Structure | Today (S1) | Target |
| --- | --- | --- |
| Agent rows | one per world, row = world | an agent arena like the item arena: row = world × agents-per-world + slot, with a world index per row |
| Position | substrate tensor `[N, d]` | per agent row; ideally a registry variable of the agent group (STRATA.md, VFS.md) |
| Actions and masks | `[N]`, `[N, A]` | per agent row; each brain's action set may differ |
| Selection | one network forward for all rows | one forward per brain over the rows bound to it, scattered back into a joint action |
| Physics | one actor per world | all agents' actions resolved in the same tick; contention (two agents, one affordance, one item) needs a declared rule |
| Terminals and done | per world | per agent (an agent can finish while its world runs) and per world (the episode ends) |
| Reward | `[N]` | A reward per agent row. A group term such as `sum_over(group, var, where:, empty:)` would reduce per world (q27). 0.2.1 implements filters for S1. Team credit and reductions across named groups are pending. |
| Replay | one buffer | one per brain, holding only its agents' rows |
| Learner, optimizer, target net, epsilon | one | one set per brain |
| Lane outcome | one per world | one per agent per episode, plus one per world for group measures |
| Isolation check | world-0 differential | world-0 differential still holds between worlds; inside a world agents interact by design, so the check needs a second form (for example, an agent-0 differential with a brain that ignores everyone else) |

### 13.2 Per-brain selection and replay ownership (target, not built)

> **Proposal (not decided):** a **brain binding table** is built once per run (or per episode, see
> below) from the user's declaration: for each agent row, which brain acts for it. The population
> becomes a set of brain owners, each with its own network, optimizer, replay, learner, epsilon
> schedule and clock ledger. A tick gathers each brain's rows, runs its forward and selection,
> scatters into the joint action, steps the world once, then admits each row's transition to its
> owner's replay only. Selection draws stay keyed by world ID and episode, plus agent slot, so one
> brain's liveness cannot move another's draws.

> **Open question for John:** is a random brain set drawn once per run or per episode? Either way it
> must be seeded from the run seed and recorded in the checkpoint and in every lane outcome, so a
> resumed or compared run sees the same binding.

> **John's ruling (12 Dec 2026, CHANGES.md q2):** A random brain set is drawn by a required setting with no default, `per_run` or `per_episode`, and both are built. The draw is seeded and recorded either way. Per run is the easier one to compare.

> **Open question for John:** does each brain optimise only its own agents' reward? If two brains
> compete in one world, the natural answer is yes, which makes the run a multi-agent game rather than
> one shared objective.

> **John's ruling (12 Dec 2026, [OBVIOUS] default accepted, CHANGES.md q3):** Each agent's reward is computed from its own row; team terms only where declared.

### 13.3 Per-agent and group signals (target, not built)

Today one reward per world trains the one brain, and per-world outcomes are the unit of comparison.
With several agents there are two different signals:

- the **training signal**: each agent's reward, declared in the drive and evaluated per agent row;
- the **selection signal**: a group measure, such as John's example "average health of every living
  agent in the box", which needs a reduction across agents with an authored filter ("living" is a
  predicate the pack declares, not an engine concept). q27 rules general filtered `*_over`
  reductions for this. S1 supports `mean_over(health, where: alive, empty: 0.0)` in a
  global variable. A future group parameter selects among multiple agents.

> **Proposal (not decided):** keep the two separate. The runtime computes declared group measures at
> each batch commit from the lane outcomes and the final world state, and publishes them beside the
> per-agent outcomes. Reward never silently includes a group measure; a pack that wants that writes
> it into the drive.

### 13.4 The runtime side of evolutionary primitives (target, not built)

`population/base.py` promises Pareto tracking and genetic reproduction. Users never write Python, so
any evolution must be a declared, built-in step.

> **Proposal (not decided):** the batch commit is the generation boundary, because it is already the
> only point where all state is settled and checkpointable. After `commit_episode_outcomes`, an
> optional declared **selection step** reads each brain's fitness (a declared measure from
> `EXPERIMENTS.md`), ranks brains (tournament or truncation; Pareto ranking when several measures are
> declared), keeps a declared number of elites, and replaces the rest with copies of survivors whose
> weights get seeded noise. Replaced brains get fresh optimizers and replay. The step's draws come
> from their own identity-keyed domain, and its result (ranks, parents, mutation seeds) is written to
> the checkpoint and the metrics database so a run can be replayed and compared. `EXPERIMENTS.md`
> holds the authoring side and the candidate minimal operator set.

### 13.5 What it costs (target, not built)

Every per-brain component multiplies the custody surface in section 8: N brains means N networks,
optimizers, replays, RNG participants and ledger readings to capture, validate and restore. The
binding table and any selection step add new checkpointed state. This is the practical reason the
exact-resume question in 8.6 matters now.

Decided 11 Dec 2026: lifting S1 for one brain driving several agents per world (shared parameters,
one replay) comes first; several brains follow. Step B still grows the custody surface: every
replay entry, lane outcome and terminal record gains an agent slot, and per-instance presence
becomes checkpointed state. That is why the exact-resume question in 8.6 now sits on the first
step, not a later one. Decided 11 Dec 2026: resume re-seeds at episode boundaries (§8.6); revised
13 Dec 2026: live mid-episode custody stays beside that re-seeding, so step B's new state joins
custody. Also decided 11 Dec: three things land before step B (q53): the token schema change
with the agent join key, the evaluator fixes and the learning check (#8). Step B's first cut is
the shared network only, with separate networks per agent next (AGENTS.md §5).

*Landed since (00f971ec):* the token hash move landed in #121 and the learning check in #125
(§7). In 0.2.1 the evaluator reports the winning terminal and outcome for every
held-out world (§10). The `item` token's `item_slot` joins to `owner_slot` on its
`variable_element` rows, including on the ground. The projected collection slot stays
in the item's `owner_slot` (q53a, [item reference](../config-schemas/items.md#actions)).
A44 also publishes the [group selector](VFS.md#92-identity-and-state)
where the author declares observed item groups.

---

## 14. Open questions for John (collected)

1. **Decided 12 Dec 2026: tier is per field (CHANGES.md q15), and the world roster is kept in the run, not in a separate file (q58, implemented in 0.2.1).** Was: Settings tiers for the runtime families (section 2), and whether the world roster file should
   stay separate from `run.identity.worlds`.
2. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): the completion clock and curiosity annealing read a declared measure, not survival time.** (CHANGES.md q19) Was: Should the completion clock and curiosity annealing read a declared measure instead of survival
   time (section 7)?
3. **Answered 12 Dec 2026: no; CAC supersedes it (CHANGES.md q19, q45).** Was: Is the curriculum static by design (section 7)?
4. **Decided 11 Dec 2026: re-seed at episode boundaries (CHANGES.md q34, section 8.6). Revised 13 Dec 2026: live mid-episode RNG custody stays, alongside episode-boundary re-seeding of the per-world streams; nothing is removed.** Was: Is bitwise-exact resume and RNG custody a fixed requirement, given about 8,000 lines and the cost
   it puts on every new stateful component (section 8.6)?
5. **Decided 12 Dec 2026 (John accepted the lean): a random brain set is drawn by a required setting with no default, `per_run` or `per_episode`, and both are built. The draw is seeded and recorded either way. Per run is the easier one to compare.** (CHANGES.md q2) Was: Random brain sets: drawn per run or per episode (section 13.2)?
6. **Decided 12 Dec 2026 ([OBVIOUS] default accepted by John): each agent's reward is computed from its own row; team terms only where declared.** (CHANGES.md q3) Was: Does each brain optimise only its own agents' reward (section 13.2)?
7. ~~Which multi-agent step comes first?~~ Decided 11 Dec 2026: several agents per world, under
   one brain, then several brains (section 13, AGENTS.md §5).

---

## 15. References

- `src/townlet/demo/runner.py`: the training loop, resume, checkpoint publication.
- `src/townlet/population/vectorized.py`: rollout, admission, learner cadence, lane outcomes, restore.
- `src/townlet/environment/vectorized_env.py`: the tick, world identity and episode custody.
- `src/townlet/training/`: learner, replay, clock ledger, checkpoints, telemetry.
- `src/townlet/exploration/` and `src/townlet/config/exploration_policy.py`: selection, curiosity, RNG custody.
- `docs/remediation/STATUS.md` §3 (S1 ruling) and §7.4 (training-loop items), as of 07b865072; deleted in #125. At 00f971ec the S1 rule is `CONTRIBUTING.md:120-123`.
- `scripts/learning_check/` and its `PROTOCOL.md` (#125): the learning check (section 7).
- Commit `2002cf304` (#120): telemetry, dead-code removal, the RNG custody fix.
