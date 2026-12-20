# Brain as Code (BAC)

Document date: 2026-12-11, updated 2026-12-13 for main 00f971ec.
Status: Decided design. Rulings are John's, 11-13 Dec 2026, numbered as in
[OPEN_QUESTIONS](OPEN_QUESTIONS.md) (decisions log: [CHANGES](CHANGES.md)).

File:line evidence cites main 07b865072 (11 Dec) unless it names 00f971ec. *Landed since* notes
mark what PRs #121-#125 changed on 12-13 Dec; where a note and older text disagree, the note is
current.

BAC declares **how a brain decides and learns**, and declares it rather than coding it. Where
Strata declares *where things can be* (`STRATA.md`) and UAC declares *what exists and how it
changes* (`UAC.md`), BAC declares the mind that chooses actions and the learner that trains it.

The premise is the project's premise: a brain should be inspectable, diffable and swappable as
configuration, so that a game designer or a high-school student can change what kind of mind is
in an experiment without writing Python, and so a run's cognition is reproducible and reviewable
afterwards. Users never write Python, so anything advanced a brain needs (filters, evolutionary
operators) has to be a built-in, declared primitive.

Use the [README](../../README.md) for release scope and the
[owner rulings](OPEN_QUESTIONS.md) and [recovery decisions](../../openspec/recovery/README.md)
for intent. Check the source and run a case to establish current behaviour.
Investigate a discrepancy before changing the design.

---

## Status

| Capability | Status | Evidence |
| --- | --- | --- |
| Brain slots: encoder (`flat_mlp`, `token_set`) × memory (`none`, `lstm`) × head (`q`, `dueling_q`) | Built | `config/brain_config.py:133-139`, `agent/networks.py` |
| `q` head activation, layer norm and dropout (q57) | Required in 0.2.1 | `config/brain_config.py` (`QHeadConfig`), `agent/networks.py` (`QNetwork`) |
| Learner: DQN and Double DQN | Built (only algorithm family) | `config/learner_config.py:12-16, 206-212`, `training/dqn_learner.py` |
| Replay: uniform, prioritized, sequential uniform, sequential prioritized | Built | `learner_config.py:135-184`; constructed by the population, `population/vectorized.py:455-470, 555-590` |
| Epsilon-greedy behaviour with per-world counter-based draws | Built | `exploration/action_selection.py:17-24`, `population/vectorized.py:1847-1870` |
| Curiosity (`rnd`, `adaptive_rnd`, `icm`, `count_based`, `none`), shared or per world | Built (declared in the learner) | `config/intrinsic_config.py` |
| RNG custody and bitwise-exact resume | Built; kept by q34 as revised 13 Dec | `exploration/rng_custody.py`, `training/native_rng.py`; see `RUNTIME.md` |
| Owned lane outcomes, clock ledger, runner binding protocol | Built and adopted by the runner | `demo/runner.py:769, 1697-1701` |
| End-of-horizon zero-update failure verdict | Built | `demo/runner.py:837-853`, `population/vectorized.py:873` |
| `NonFiniteRewardError` on a non-finite reward or novelty | Built | `environment/reward_ledger.py:9`, `universe/compilers/rewards.py:250, 417` |
| Batch-episode training telemetry (learner, brain, replay, drive, curiosity) | Built (#120) | `training/telemetry.py`, `QNetwork.telemetry_groups` (`networks.py:365`) |
| Evaluation and serving | Built with separate held-out evaluation worlds (q56) | `scripts/evaluate_policy.py`, `demo/policy_evaluation.py`, `demo/live_inference.py` |
| Curriculum | Static stage with per-world progress based on a named measure | [Progress](../config-schemas/measures.md#measure-progress) |
| Transfer between levels | Built | [Training command](../../README.md#transfer-a-policy) and Python API. Learned identity transfers by declaration key and traits by name. The receiving brain must be the level's own. |
| Token identity stamps (`history_only`, `sums_only`) and binding findings in run records | Built (#121) | `universe/compilers/observation.py:240-292`; checkpoints record `binding_degradations` (`training/checkpoint_utils.py:390-396`, 00f971ec) |
| Learning check against uniform-random and wait-only policies | Built (#125) | `scripts/learning_check/`; results in README "Learning check" (§2.9) |
| Learner reward transform | Built | [DQN target transforms](../config-schemas/learner.md#reward-transforms) |
| n-step returns, soft/polyak target, other algorithm families | Target (not built) | `learner_config.py:206-212` admits only `dqn` |
| Model export | Target (not built) | README |
| Fixed brain pipeline with declared action filters and a decision trace | Target (not built) | README "Action filters and a decision trace: Intended"; `docs/vision.md` |
| Brains as declared things bound to agents; several brains per experiment | Target (not built) | `brain` and `learner` are singleton families (`universe/families.py:340-346, 420`; at 00f971ec `:417-426, 491`) |
| Evolutionary operators (selection, mutation) | Target (not built) | `population/base.py:4-5` promises them; nothing implements them |

---

## 1. What a brain is, today and in the target

**Today** a brain is a Q-network plus the learner that trains it. There is exactly one per run:
one online and one target network (`population/vectorized.py:404, 413`), one optimizer and DQN
learner (`vectorized.py:425-440`), one replay buffer, shared by every world in the batch. It is
bound implicitly to every world, and because of the S1 ruling (one agent per world) to every
agent.

**In the target,** following the agent model John confirmed (**agent = an instanced variable
group + a bound brain + an action set**, see `AGENTS.md`), a brain is a *declared thing that is
bound to agents*. An experiment may declare several brains and bind each to all, half, one, or a
random set of the agents, or bind them by explicit user-nominated pairings, so brains can compete
inside one experiment. §4 says what a brain declaration must carry for that. Items and
affordances are variable groups with no brain.

BAC does not compile to an artifact of its own. The brain rides inside the `CompiledUniverse` as
a validated `BrainConfig` and `LearnerConfig` with their family hashes.

---

## 2. What exists today

### 2.1 The authoring surface

Four families make up BAC, each declared at pack scope and replaceable per level (`run` is level
only; see [declarations](../config-schemas/declarations.md)):

| Family | Declares | Reference |
| --- | --- | --- |
| `brain` | the selected reward and network slots for encoder, memory and head | [brain](../config-schemas/brain.md) |
| `learner` | algorithm, optimizer and schedule, loss, replay, update cadence, behaviour (epsilon), curiosity, target reward transform | [learner](../config-schemas/learner.md) |
| `run` | seed, number of worlds, declared episode horizon, output envelope | [run](../config-schemas/run.md) |
| `evaluation`, `evaluation_worlds` | Protocol, named baselines and one held-out roster per experiment (q56) | [evaluation](../config-schemas/evaluation.md) |

Each level binds `brain.reward` to `drive.id`. The effective
[reward program](../config-schemas/drive.md) owns ordinary and ending
payments, weights, shaping, novelty eligibility and the final VFS expression
over realised components. The learner supplies the curiosity provider and
the discount for potentials. A learner transform affects the target only.
Compilation and load check these inputs together. One transition retains
each term’s fired flag, value, weight and original contribution, even
when the weight was zero.

The `level` declaration
supplies the time limit, enabled affordances and actions, vision, clock and
progress measure. The compiler registry
(`universe/families.py`) holds each family's schema, scope and identity rules; discovery is by
wrapper key, not file name. A level declaration replaces the pack brain whole.

> **Open question for John:** in the three-tier settings model (define / operator config / user
> settings, see `EXPERIMENTS.md`), where do `brain`, `learner`, `run` and `evaluation` sit? One
> reading: `brain` and `evaluation` are user settings, most of `learner` (replay capacity,
> gradient clipping, target sync) is operator config, `run.identity.worlds` and `seed` are user
> settings. Curiosity is declared in the drive (UAC) but is a training device; should it move to
> the learner?

> **John's ruling (12 Dec 2026, CHANGES.md q59):** Curiosity moves from the drive to the learner, and stays part of the run's identity. Where each machinery family's fields sit follows q15 (tier is per field).

### 2.2 Brain slots

Each brain declares one encoder, one memory and one head, each with a `type` and only that
type's fields. There are no defaults. The population builds the online and target networks with
`NetworkFactory.build` (`population/vectorized.py:1752-1771`).

| Slot | Variants | Responsibility |
| --- | --- | --- |
| `encoder` | `flat_mlp`, `token_set` (`mean` or `attention` pooling; `linear` or `interaction_mlp` row encoder) | Map one compiled observation frame to features. |
| `memory` | `none`, `lstm` | Pass features through, or carry a recurrent state. |
| `head` | `q`, `dueling_q` | One value per compiled action, directly or through value and advantage streams. |

All eight combinations are valid. The memory slot selects the replay contract: only `lstm`
accepts sequential replay and a `sequence_length`, and the compiler refuses a mismatch
(`universe/validation/semantics.py:566-576`).

In 0.2.1 the [`q` head](../config-schemas/brain.md#head) declares `activation`, `layer_norm`
and `dropout` independently of the encoder (q57). The same hidden-layer builder applies these
settings after either encoder and after the LSTM when present. The output projection is linear.
The `dueling_q` streams keep their own activations, a shared `layer_norm` setting and no dropout.

The three required fields enter `brain_hash` even when `hidden: []`. Changing one prevents
resume and weight transfer, including when the tensors still have the same shape. The shipped
Q heads declare the former behaviour explicitly with `activation: relu`, `layer_norm: true`
and `dropout: 0.0`.

### 2.3 Network inputs and parameter identity

The flat encoder reads the compact observation by position. `TokenSetEncoder`
reads the compiled `TokenSpec`, applies the declared row encoder to each
type's rows and pools with the declared aggregator. With an LSTM, the
network encodes a batch of frames and makes one LSTM call over the sequence.

**A44 update, 19 December 2026.** When any item group is observed, the
[compact item selector](VFS.md#92-identity-and-state) identifies a catalog
entry. The [flat encoder](../../src/townlet/agent/token_input.py) expands that
lane into a presence-masked one-hot vector. This adds `catalog size − 1`
inputs per item slot at the network boundary. Replay stores the original
compact observation. A set encoder uses the selector to look up learned
identity and group trait vectors. Member traits share the variable vocabulary.

Every `token_set` declares `item_join`. Migration writes `coordinates`.
The `members` option adds a projection of each present member to its
owner's item row. The [network](../../src/townlet/agent/networks.py) reuses
the first variable projection, adds any identity and trait terms and weights
the result by the normalised value. Cyclic values supply a second lane. Its
coefficient is the projection rotated by one channel, or `tanh` of the
projection at width one. The join adds no parameters. Both options keep the
member rows and both slot coordinates. The [rollout study](../experiments/a44-encoder-join.md)
measures the scalar case and records the limitation on withheld slots.

The observation width and token roster are compiler-owned. Static token context and scatter
buffers come from the target's `TokenSpec` and stay out of learned state. Row projections use
`encoder.encoders.<type>.weight/bias`; interaction MLPs use Linear indices `0` and `2` under the
same prefix. Transfer matches token types by those parameter names, so only token-set brains can
transfer.

> **John's ruling (12 Dec 2026, from his local Hamlet session):** learned slot identity is keyed
> by the entity it binds (variable id, affordance name, effect id), with designer-declared traits
> added in the same lane. The twin rule under `slot_identity: none` is set per brain in v3: flat
> MLP never refuses; feedforward set brains refuse; recurrent set brains compile with warning R6
> and a `history_only` stamp; the linear, mean-pooled set brain stays as a weak baseline that
> refuses only twins whose presence varies and is stamped `sums_only` wherever report R1 fires
> (VFS.md §5.1).

*Landed since (#121, 00f971ec):* built as ruled, decided per level at compile
(`universe/compilers/observation.py:240-292`). `slot_identity: learned` is keyed by the
declaration it binds, effects get their own table, and traits (`traits: {role: [entity, ...]}` at
the root of `variables`, `effects` and `affordances`) are learned vectors shared by everything
that carries them. The stamps are recorded in every run record a comparison reads (run database,
TensorBoard, checkpoints, evaluation reports, regression benchmark) and recomputed on load.

### 2.4 The learner

- **Algorithm.** DQN is the only family; `double: true` selects successor actions with the online
  network (Double DQN). The target network is a hard copy every `target_sync_updates` optimizer
  updates (`learner_config.py:12-16`). There is no n-step return, soft target or other algorithm.
  The learner's `gamma` is also bound into the drive's potential-shaping terms by the compiler.
- **Targets** use the successor's *recorded* legal-action mask, not the live environment's.
  Vanilla takes the legal target maximum; Double selects with legal online Q and evaluates with
  target Q. Non-bootstrapped successors contribute exactly zero (`training/q_targets.py`).
- **Replay** kind, capacity, batch size and warmup are declared in `learner.replay`. The
  **population** constructs the buffer (`population/vectorized.py:455-470`, and
  `_new_replay` at `vectorized.py:555-590` for the seeded training path). Learning starts only
  when warmup is met and the backend can actually sample a batch.
- **Cadence.** Train every `train_frequency` vector ticks; schedules and target copies advance
  with successful optimizer updates; PER beta advances with completed batch episodes over
  `run.identity.episodes`; gradients are clipped to `update.max_grad_norm`.
- **Behaviour.** `epsilon_greedy` is the only behaviour policy. One epsilon value serves the
  whole batch (`vectorized.py:1900-1907`) and is multiplied by `decay` at each completed batch
  episode, floored at `end`. The random draws are per world and counter-based: row `w` is a pure
  function of the run seed, world `w`'s ID, its episode sequence and its decision index
  (`exploration/action_selection.py:17-24`), so no other world's liveness or actions can move it,
  and resume re-derives it.
- `learner.reward_transform` selects the immediate reward for DQN targets.
  Clipping and running scaling leave measured returns and replay entries intact.
  Exact resume includes the accumulated sample count and sum of squares.

The recurrent unroll, sequence windows, prioritised-replay unit IDs, warmup accounting and
target-prefix mechanics are runtime detail and live in `RUNTIME.md`.

### 2.5 Exploration and curiosity

The [learner](../config-schemas/learner.md#curiosity) selects `none`, `rnd`,
`adaptive_rnd`, `icm` or `count_based` in `learner.intrinsic`. An active provider
is shared or private per world. Its runtime weight, fixed coefficient and checked
expression scale the bonus. Private providers keep world-local state, seeds and service clocks.

All randomness (selection draws, replay sampling, curiosity predictors, CUDA admission) is under
**RNG custody**: each participant's generator state is owned, checkpointed and restored, so a
killed run resumes bitwise identical on the same device. #120 fixed a false refusal on install.
John's 13 Dec revision of q34 keeps this live mid-episode custody, alongside episode-boundary
re-seeding of effect streams.
The custody mechanics are in `RUNTIME.md`.

Adaptive RND takes the selected progress measure's individual samples in accepted
lane order. The [annealing gate](../config-schemas/learner.md#annealing) uses the
measure's direction, a strict target and a strict sample variance bound. The legacy
`ExplorationStrategy` interface still requires `update(batch)` and
`compute_intrinsic_rewards(obs)`, which ICM refuses and production does not call.

### 2.6 The training loop (summary)

The vectorized population owns rollout, transition admission, learner cadence and lane outcomes;
the runner drives it batch episode by batch episode. The runner **has adopted** the owned-outcome
protocol:

```python
# demo/runner.py:1697-1701, 769 (abridged)
population.bind_episode_worlds(world_ids=reservation.world_ids,
                               world_episode_seqs=reservation.world_episode_seqs)
population.begin_batch_episode(current_episode, planned_horizon=episode_time_limit)
reset_record, activation = population.reset(reservation=reservation, retired_world_ids=())
# ... rollout; surviving lanes are flushed with an explicit reason ...
population.commit_episode_outcomes(events)
```

`reset` takes a world reservation and the IDs of retired worlds
(`population/vectorized.py:1167`). Each completed lane yields one `LaneOutcome`
(`training/episode.py:75`): the world ID and episode sequence, reward sums by component (total,
extrinsic, intrinsic, shaping, adjustment and rounding), policy entropy
and an explicit reason. Only `authored_terminal` selects a terminal ID.
A cap bootstraps from the stored successor and its legal mask. Budget
and shutdown cuts exclude unfinished worlds from progress. `ClockLedger` (`training/clock_ledger.py`)
counts vector ticks, eligible transitions, successful optimizer updates and completed batch
episodes, each in its own unit.

Checkpoints, the native boundary, truncation of metrics and recordings on resume, and every
refusal that guards them are in `RUNTIME.md`.

### 2.7 Failure verdicts

- **Zero-update verdict.** When a run completes its declared `run.identity.episodes` with zero
  optimizer updates, the runner records a failed declared-horizon verdict (unless a step budget
  cut it), with a diagnosis naming which declaration prevented learning: `train_frequency` never
  reached, warmup not met, and so on (`demo/runner.py:837-853`,
  `population/vectorized.py:873`).
- **Non-finite reward.** A non-finite drive term, an expression outside its domain, or
  non-finite curiosity novelty raises `NonFiniteRewardError` naming the level, term and lane
  (`environment/reward_ledger.py:9`, `universe/compilers/rewards.py:250, 417`,
  `exploration/rnd.py:500`, `exploration/icm.py:201`, `exploration/scoped_curiosity.py:770`).
  Eligible non-finite Q values also refuse before physics.

### 2.8 Curriculum

`StaticCurriculum` stays at stage 0. Each eligible world completion updates the
selected [progress measure](../config-schemas/measures.md#measure-progress).
Without a selection only outcome diagnostics advance. The clock keeps the previous
value, signed improvement, running total and sample count per world. Static stages
never emit a transition.

> **Open question for John:** is staged progression still intended, or is the static completion
> clock the design and "curriculum" just its name?

> **Answered (12 Dec 2026, CHANGES.md q19 and q45):** staged progression is intended, as Curriculum as Code (CAC.md, the sixth pillar), which supersedes today's static completion clock; its advance reads a declared measure, not survival time.

### 2.9 Evaluation and serving

- **Evaluation.** Every level declares `evaluation` (seed distinct from the run seed, epsilon,
  `policy_mode: greedy_eval | mc_dropout`, a reward metric, curiosity `fresh` or
  `source_snapshot`, and a curiosity update policy). `scripts/evaluate_policy.py` loads a
  checkpoint in `inference` mode, runs the network or a named baseline under the declared protocol
  and writes a JSON report with per-term reward breakdown. `evaluation_hash` is stamped on
  reports and does not gate resume. Each world reports matching events, selected stop,
  duration, reason and the [declared measures](../config-schemas/measures.md).
  Eligible sample counts and exclusions accompany each aggregate. A
  world reaching the cap still supplies its own final values.
- **Held-out evaluation (q56).** Every level shares the pack's `evaluation_worlds`.
  Each checkpoint or named baseline in `evaluation.baselines` starts fresh at episode
  sequence 1. Source checkpoint validation still uses the training roster.
- **The learning check.** *Landed since (#125):* `scripts/learning_check/` trains each level on
  three seeds and evaluates it against a uniform-random and a wait-only policy (README "Learning
  check"). `L0_0_minimal` beats both; `L0_5_dual_resource` and `L1_full_observability` tie the
  wait-only policy, choosing WAIT for 98-99% of actions; the Low Energy Delirium contrast is
  untested. Those results used extrinsic return on training worlds and predate the
  held-out evaluation and measure declarations.
- **Serving.** The live inference server (`demo/live_inference.py`) serves the latest verified
  checkpoint to the viewer under the level's evaluation view, and replays recordings.
- **Load modes** are explicit: `learned_fresh_episode`, `inference`, `cross_universe_transfer`
  (`training/load_modes.py:11-17`). A checkpoint can be evaluated or served under `fresh`
  curiosity on another device; resume and `source_snapshot` need the training device.

### 2.10 Transfer

`training/transfer.py` (`transfer_artifact`) carries trained weights to another level
through `VectorizedPopulation.apply_artifact_transfer`. It is
stricter than "same token schema and encoder": it refuses a `flat_mlp` encoder outright
(`transfer.py:71-72`), and refuses unless source and target agree on the token type schema, the
whole `brain_hash`, and every action head's meaning, which includes the drive hash,
the intrinsic policy, its selected annealing measure and the target reward transform. *Landed since (#121, #124,
00f971ec):* each level carries its own `brain_hash`, read per named level (`training/transfer.py:69-107`);
learned slot identity carries by declaration key and traits by name, and anything the source
lacks keeps the target's value. These checks run before
`parameter_policy` is consulted, so `partial` cannot carry weights between levels whose drives or
action sets differ.

For an object action the source, checked predicate and named program define what
the head selects. The level can change which groups offer that program, their
capacities and how they implement it. A description change or an equivalent
spelling that compiles to the same predicate keeps the head's meaning. Changing
the source collection, a fixed slot, the predicate or the requested program
requires a different head. Both transfer policies enforce this check.

With schema 5 the brain hash includes `item_join`. The transfer report names
added and removed groups, changes in a group's identity setting and changes
in published trait membership, including effects. Changing a trait's
carriers alone leaves its vector transferable. Changing the set of learned
keys or trait parameters can make a type partial, which `strict_complete`
refuses. See the
[key definitions](../design/token-identity-v3.md#24-items-and-agents).

The [training command](../../README.md#transfer-a-policy) accepts an explicit source
publication and both policies. The runner applies the verified artifact at the new
run's bootstrap boundary, before the initial checkpoint capture and output admission.
It saves the transferred initial boundary and records the transfer report in
the training log before the first episode.
Subsequent launches use the receiver's own checkpoints for resume.

### 2.11 Telemetry

Every batch episode publishes what training did (`training/telemetry.py`, #120): the learner
update (loss, |TD|, Q, pre-clip gradient norm and clip fraction, learning rate, target copies),
per-slot gradient and weight norms (`QNetwork.telemetry_groups()`), dueling streams, token-set
diagnostics, LSTM reset norms, replay state, curiosity service and provider state, each drive
term's episode sum and fire rate, and policy entropy. Values accumulate on the device with no
host syncs, RNG draws or mode changes and are read once at publication. TensorBoard is the only
sink; tags and step axes are in
[TENSORBOARD_INTEGRATION.md](../manual/TENSORBOARD_INTEGRATION.md).

### 2.12 Provenance

`brain_hash` covers the selected network; `pack_brain_hash` is recorded separately when a level
replaces the pack brain (*landed since (#124):* `brain_hash` is per level, and the pack-scope
stamps `brain_hash` and `authored_brain_hash` are deleted, `universe/compiled.py:256`, 00f971ec;
`pack_brain_hash` stays, `:369`); `learner_hash` covers how it learns; `run_hash` covers `run.identity`
only; `level_hash` covers the authored level settings (`universe/families.py`). The
resume gates are the families marked as gating resume in `universe/families.py`, enforced by
`assert_checkpoint_identity` (`training/checkpoint_utils.py:598`); ask the code for the list
rather than a count. `evaluation_hash` is recorded, not a gate.

---

## 3. Target: the brain pipeline (target, not built)

The current design target, from `docs/vision.md` and README, is a **fixed pipeline**, not a
free-form execution graph:

**perceive → remember → evaluate → filter → act**

| Stage | Today | Target |
| --- | --- | --- |
| perceive | encoder over the compiled observation | unchanged |
| remember | `memory: none | lstm` | unchanged |
| evaluate | head: one value per action | unchanged |
| filter | (nothing between the head and selection) | an **ordered list of declared action filters**: overrides and vetoes |
| act | epsilon-greedy over the world's legal actions | unchanged, over the filtered set |

**Action filters** are the brain's own constraints on top of the world's legality. UAC already
decides which actions are legal (`when`/`available_when` produce the action mask); a filter
narrows or overrides the brain's choice among legal actions: "never `WORK` when tiredness is
above 0.9", "if health is below 0.2, `SLEEP`". Filters are declared, ordered and written in the
same expression language, so a high-school student can give an agent a rule without Python.

A **decision trace** records, per decision, what the head valued, which filters fired and what
was chosen, so a run can be reviewed afterwards ("why did it do that?").

> **Proposal (not decided):** a filter is `{id, when: <expression>, then: veto [actions] |
> force <action>}`, evaluated in order after the head and before selection; a forced action
> must be legal or the filter is skipped (and traced). Open design points: whether the learner
> trains on the filtered or the unfiltered choice, whether a veto applies to exploration draws
> too, and whether a filter can read variables the agent cannot observe.

### 3.1 Superseded: the three-layer cognitive-topology design

An earlier design (August 2026, in documents since moved out of the public repo, commit
a800da6ad) proposed three layers: a "cognitive topology" character sheet (faculties, personality
dials, panic thresholds, compliance vetoes), an "agent architecture" module registry, and an
"execution graph" think-loop DAG, with a cognitive hash over all three. None of it was built
(`cognitive_topology`, `agent_architecture` and `execution_graph` have no hits in `src/` or
`configs/`). `docs/vision.md` rejects the free-form execution graph in favour of the fixed
pipeline above; the compliance vetoes survive as declared filters.

> **Open question for John:** please confirm the three-layer cognitive-topology design is
> retired in favour of the fixed pipeline, and say whether the filter pipeline is meant for
> 0.2.0 or later.

> **John's ruling (12 Dec 2026, CHANGES.md q9):** The three-layer cognitive-topology design is retired in favour of the fixed pipeline; the filter pipeline comes after 0.2.0.

---

## 4. Target: brains as declared, bindable things (target, not built)

The agent model, instancing and the path from S1 to several agents per world are in `AGENTS.md`.
Evolution and group fitness are in `EXPERIMENTS.md`. This section says what BAC must provide.

### 4.1 What blocks it today

- `brain` and `learner` are **singleton** families per level (`universe/families.py:340-346,
  420`): a level cannot declare two brains.
- The population holds one network pair, one learner and one replay buffer for every world.
- S1: one agent per world, so "agents" today means "worlds".

Binding does **not** have to wait for S1 to lift. Because each world holds one agent, several
brains can already be scoped to different subsets of the world roster (brain A on worlds `w0`
to `w3`, brain B on `w4` to `w7`) and compared under identical world physics. What waits for S1
is brains whose agents *meet* in one world.

### 4.2 What a brain declaration must carry to support binding

Every item below must be declared or derivable from a declaration; none may be a hidden default.

| Element | Why |
| --- | --- |
| **Name and identity**: a brain id, and a `brain_hash` per brain | Bindings, checkpoints, telemetry and reports name brains; resume must gate each brain separately. |
| **Learner**: its own `learner` or a named shared one | Two brains may differ only in network, only in learner, or both. |
| **Replay ownership**: which buffer it writes and samples | A shared learner implies a shared buffer; separate learners imply separate buffers. |
| **Transition sources**: whose transitions it learns from | Its own bound agents only, or also others' (learning from a rival's experience is a different experiment). |
| **Behaviour policy**: epsilon schedule and draws per brain | Today's single epsilon is a batch-wide value. |
| **Curiosity ownership** | Whether a `shared` predictor is shared within a brain or across brains. |
| **Binding**: the agents it controls (§4.3) | The pairing itself. |
| **Checkpoint and custody unit** | Weights, optimizer, replay and RNG streams per brain, so one brain can be evaluated, transferred or selected alone. |
| **Telemetry and evaluation namespace** | Per-brain learner/brain/replay tags; per-brain evaluation and head-to-head reports. |

Each bound brain must accept the level's observation and action space. Token-set brains read any
level's `TokenSpec`; flat brains need the same `layout_hash`. If agent groups with different
action sets arrive (`AGENTS.md`), a brain binds only to groups whose action space it was built for.

### 4.3 Binding and scoping

John's requirement: a brain can be scoped to **all**, **half**, **one** or a **random set** of
the agents, and the user can **nominate agent/brain pairings explicitly**. Every agent must end
with exactly one brain (or be declared brainless, which makes it an item-like group).

> **Proposal (not decided):** a `bindings` declaration per experiment, each entry one of
> `all`, `fraction: 0.5`, `count: 1`, `random: {count: k, seed: s, draw: per_run | per_episode}`
> or `agents: [w0, w3]` (explicit roster IDs today, agent instance IDs later), with the compiler
> refusing overlaps and unbound agents. The resolved binding (which agent got which brain, and
> for random sets the seed and draw) is recorded in the run identity and every lane outcome.

> **Open question for John:** is a random brain set drawn once per run or redrawn per episode?
> Either way it must be seeded and recorded. Per-episode redraws mix every brain's experience
> across all worlds, which matters for per-world curiosity and per-world RNG streams.

> **John's ruling (12 Dec 2026, CHANGES.md q2):** A random brain set is drawn by a required setting with no default, `per_run` or `per_episode`, and both are built. The draw is seeded and recorded either way. Per run is the easier one to compare.

### 4.4 Cooperating and competing brains

> **John's ruling (11 Dec 2026):** both stay on the list, and **cooperating brains come first**.
> His order: one brain per agent; then several brains cooperating inside one agent; then several
> brains competing inside one agent. Competing across agents also stays on the list.
> John's examples: four brains each controlling one limb of a large robot (sharing one agent's
> workload), and a specialist brain choosing a drink for a restaurant customer before another
> brain pours it (exchanging information).

The binding and communication proposals are in `AGENTS.md` §4.1: brains bound to an agent's
**action heads** as well as to whole agents, and communication as a variable one brain writes and
another reads, under access control. What they need from BAC:

- **A head per brain, not per agent.** Today's head scores one flat action set (§2.2). A brain
  bound to one action head scores only that head's actions, with that head's legal-action mask,
  and the replay record holds one action per head.
- **A declared reward source per brain.** Cooperating brains either all optimise one shared team
  reward or each its own declared reward, and the learner must know which. This is the credit
  assignment question.
- **Inputs from other brains as ordinary observations.** A brain that reads another brain's
  choice reads it as an exposed variable in its observation; BAC adds no message input.

> **Open question for John:** credit assignment across cooperating brains. When the drink is
> wrong, which brain learns from it: every brain from one shared team reward, each brain from its
> own declared reward, or a shared term plus each brain's own? Independent DQN learners on a
> shared reward is the simplest that today's learner supports; apportioning blame between brains
> needs a learner beyond DQN (for example a centralised critic).

> **John's ruling (12 Dec 2026, CHANGES.md q40):** Both are allowed, each declared: one shared team reward, a declared reward per brain, or a shared term plus each brain's own. The shared team reward is built first; the drink example works with it on today's DQN learner.

**Competing inside one agent** (third in John's order) needs an arbitration rule on a head when
several brains propose for it. The proposal (`AGENTS.md` §4.1) puts arbitration in the filter
stage of the target pipeline (§3), between the heads and selection, with the decision trace
recording which brain won.

> **Open question for John:** what arbitrates between brains competing inside one agent (fixed
> priority, highest value, vote, or an arbiter brain), and do the losing brains learn from the
> action taken or from their own proposal?

> **John's ruling (12 Dec 2026, CHANGES.md q44):** An arbiter brain is the general case, but fixed priority is built first. Losing brains learn off-policy from the action that was executed, not from their own proposal.

> **John's ruling (11 Dec 2026):** in the first step, "one brain per agent" is either a shared
> network that each agent runs on its own inputs (parameter sharing, as today's single brain
> already is) or a separate network per agent, and **the user picks**. It is a required user-tier
> setting with no default (`AGENTS.md` §4.1). Both are required options; John's case for shared
> is self-play. For BAC, `separate` makes every element of §4.2
> (identity, learner, replay, behaviour policy, checkpoint unit, telemetry namespace) exist once
> per agent instance rather than once per brain declaration.

> **Note (triage of the Gemini review, 11 Dec 2026):** "once per agent instance" needs pinning down. Read literally across a batch of
> W independent worlds with M agents each, it is W × M networks, optimisers and replays. The
> reading that fits the batch-of-worlds design is **once per agent slot** (M owners), each batched
> across the W worlds, ideally as stacked parameters rather than a Python loop over slots. Proposal
> only; RUNTIME.md §13.2 and §13.5 would follow whichever reading John picks.

> **John's ruling (11 Dec 2026):** step B's first cut ships the shared network only, with
> `per_agent` still required and `separate` refused as not built yet. Separate networks per agent
> stay a required option and are the next deliverable after that cut (AGENTS.md §5).

> **Proposal, decided by q43 (below):** for self-play, a binding may name a **frozen checkpoint** instead of
> a live learner: an opponent drawn from a declared pool of the brain's earlier versions. A frozen
> brain needs identity and a checkpoint unit (§4.2) but no learner, replay or behaviour-policy
> exploration of its own, and evaluation and serving modes (§2.9) already load a brain without
> training it. How the pool is declared and sampled is open (`AGENTS.md` §7).

> **John's ruling (12 Dec 2026, CHANGES.md q43):** Yes: a binding may name a frozen opponent drawn from a pool of the brain's last N checkpoints, with N declared, sampled uniformly by a seeded draw and recorded in the run identity.

Competing brains across agents, below, stay on the list after cooperation.

> **Open question for John:** does each brain optimise only its own agents' reward? The
> alternative is a brain trained on a shared or group reward. In a shared world (after S1) the
> answer decides whether brains are competitors or a team.

> **John's ruling (12 Dec 2026, [OBVIOUS] default accepted, CHANGES.md q3):** Each agent's reward is computed from its own row; team terms only where declared.

> **Open question for John:** shared or separate learners? A shared learner with separate
> networks is unusual; the practical options are "one learner per brain" (independent) or "one
> brain bound to many agents" (parameter sharing, which is what today's single brain already is).

> **John's ruling (12 Dec 2026, [OBVIOUS] default accepted, CHANGES.md q4):** One learner per brain, each with its own γ; potential shaping evaluated per brain.

The drive is per level, and the learner's `gamma` is bound into the drive's potential-shaping
terms. Two brains with different `gamma` therefore need per-brain shaping, or a rule that brains
sharing a level share `gamma`.

### 4.5 Evolution belongs in the box

Users never write Python, so any genetic or evolutionary manipulation of brains has to be a
built-in, declared primitive. `population/base.py:4-5` promises "Pareto frontier tracking" and
"genetic reproduction"; nothing implements either. The operator set (selection, mutation,
elitism) and group fitness are designed in `EXPERIMENTS.md`. BAC's part is to make a brain a
unit that can be copied, perturbed, scored and replaced: identity per brain, checkpoint per
brain, and a stable parameter naming that mutation and crossover can address.

> **Proposal (not decided; q21 rules that evolution's fitness is a declared measure):** separate
> the **training signal** (each agent's reward, which the learner optimises) from the **selection signal** (a declared group measure such as "average
> health of every living agent", which evolution uses to rank brains). A brain can then learn
> from its own reward while being selected on group fitness.

---

## 5. The bridge: token observations

The observation is a compact, fixed-capacity serialisation of typed tokens. `TokenSetEncoder`
expands one type at a time with its compiled static context, applies the selected row encoder,
and pools the set with the declared `mean` or `attention` aggregator. The encoder's observation
contract does not depend on memory or head. The
[token observation design](../design/2026-08-22-token-observation-representation-design.md)
describes the type system, `TokenSpec`, visibility filtering, network input and the transfer
contract.

Two consequences for BAC:

1. **Exposure is explicit.** An agent observes only variables exposed to it (`exposed_to`), so
   what a brain may perceive is declared in the world, not in the brain.
2. **Structure makes architecture worth declaring.** With typed tokens, an attention or
   set-based brain is a genuinely different mind from a flat MLP, and one token-set brain can be
   trained on one world and carried to another that shares the token type schema.

---

## 6. References

- **Schemas**: [brain](../config-schemas/brain.md), [learner](../config-schemas/learner.md),
  [run](../config-schemas/run.md), [evaluation](../config-schemas/evaluation.md),
  [learner](../config-schemas/learner.md#curiosity) (intrinsic), [declarations](../config-schemas/declarations.md).
- **Source**: `config/brain_config.py`, `config/learner_config.py`, `agent/networks.py`,
  `agent/network_factory.py`, `training/dqn_learner.py`, `training/q_targets.py`,
  `population/vectorized.py` (`_select_eligible` at :1847), `exploration/action_selection.py`,
  `training/telemetry.py`, `training/transfer.py`.
- **Provenance**: `universe/compiled.py`, `universe/families.py`,
  `training/checkpoint_utils.py` (`assert_checkpoint_identity`).
- **Companion documents**: `AGENTS.md` (agent model, binding, S1 path), `EXPERIMENTS.md`
  (measures, done, group reductions, settings tiers, evolution), `RUNTIME.md` (population,
  training loop, RNG and checkpoint custody), `HLD.md`, `UAC.md`, `VFS.md`, `STRATA.md`.
- **Direction**: `docs/vision.md`; status: README §Observation and brain and §Intended, not built.
