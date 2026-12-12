# Brain as Code (BAC)

Document date: 2026-08-24
Status: **Current** (reviewed 2026-08-31) — part of the six-document HLD set.

> **Status discipline, stated up front because this document's predecessors failed it.**
> The archived `BRAIN_AS_CODE.md` and `hld/02-brain-as-code.md` both carry
> *"Status: Approved for Implementation"*. That line is **false**. The identifiers those
> documents specify — `execution_graph`, `cognitive_topology`, `agent_architecture` — return
> **zero grep hits across `src/` and `configs/`** (re-verified 2026-08-24). This document keeps
> "what exists" and "what is designed" in separate sections and never merges them.

---

## 1. What BAC is

BAC is the third compiled subsystem. Where **Strata** declares *where things can be*
(`STRATA.md`) and **UAC** declares *what exists and how it changes*, BAC declares **how agents
think** — and declares it, rather than coding it.

The premise is the same one that drives the rest of the framework: an agent's mind should be
inspectable, diffable, and swappable as configuration, so that a designer can change what kind
of entity is in the simulation without editing Python, and so that a run's cognition is
reproducible and reviewable after the fact. The design test applies unchanged: *can a designer
express this in a config pack?*

BAC does not compile to an artifact of its own. The brain rides **inside** the
`CompiledUniverse` as a validated `BrainConfig` plus a `brain_hash`. (`CompiledBrain` exists
only in archived documents; no such type is in `src/townlet/`.)

---

## 2. What exists today

BAC builds a Q-network from a wrapped pack `brain:` declaration. A level may
replace the complete network. Missing slots and fields for unselected variants refuse at
compile. The level's wrapped `learner:` declaration owns the algorithm,
optimizer, loss, replay, update cadence and epsilon behaviour. `run:` defines
the seed, roster cardinality, declared horizon and launch envelope.
`evaluation:` defines held-out measurement. `curriculum:` owns the time limit,
affordances and action selection, plus vision and clock controls.

### 2.1 The authoring surface

The compiler registry (`universe/families.py`) declares schema, scope and
identity rules for each family. The [brain](../config-schemas/brain.md),
[learner](../config-schemas/learner.md), [run](../config-schemas/run.md) and
[evaluation](../config-schemas/evaluation.md) references describe these
declarations without relying on filename dispatch.

### 2.2 Brain slots

Each brain declares one encoder, memory and head. The compiler validates the selected
variant in each slot. `VectorizedPopulation._build_network` calls `NetworkFactory.build`
for both the online and target `QNetwork`.

| Slot | Variants | Responsibility |
| --- | --- | --- |
| `encoder` | `flat_mlp`, `token_set` | Map one compiled observation frame to features. |
| `memory` | `none`, `lstm` | Pass features through directly or transform their sequence. |
| `head` | `q`, `dueling_q` | Produce one value per compiled action, directly or via value and advantage streams. |

All eight combinations are valid. The memory slot selects the replay contract.
Only `lstm` accepts sequential replay and a sequence length, independently of the encoder.

### 2.3 Network inputs and parameter identity

The flat encoder reads the compact observations by position. `TokenSetEncoder` reads the
compiled `TokenSpec`, applies the explicit `encoder.row_encoder` to each type's rows, and
pools with the declared aggregator. When memory is an LSTM, the network encodes a batch
of frames before making one LSTM call over their sequence. The head evaluates each result.

The observation width and token roster are compiler-owned. Static token context and scatter
buffers are built from the target's `TokenSpec` and stay out of learned state. Linear row
projections use `encoder.encoders.<type>.weight/bias`; interaction MLPs use Linear indices
`0` and `2` under the same type prefix. Transfer matches token types by those parameter
names. Only brains with a token-set encoder are eligible.

Two kinds of learned identity sit beside the per-type weights. Under
`slot_identity: learned`, `encoder.slot_embeddings.<type>` holds one row per declared thing (a
variable or element, an affordance, an affordance-scope row, an effect catalog entry, a blocked
cell), keyed by the level's compiled `identity_keys`, never by slot index. Each declared trait
is one vector, `encoder.trait_embeddings.<type>.trait_<name>`, added to every token that carries
it, under either value of `slot_identity`. Both enter at the token's first nonlinearity.
Transfer carries a slot-table row by its identity key and a trait vector by its name, and
reports carried, cold and dropped keys and traits per type; `strict_complete` refuses any cold
or dropped one. A raw state load has no keys and carries no slot table. The designer's view is
[brain.md](../config-schemas/brain.md#does-my-brain-know-which-variable-is-which).

### 2.4 Provenance

`brain_hash` covers the selected network only. The artifact records
`pack_brain_hash` separately for network lineage. `learner_hash` covers how
that network learns. `run_hash` covers only `run.identity`, and
`curriculum_hash` covers the world settings. The six pack and eleven level
resume hashes are enforced in `training/checkpoint_utils.py`. The roster and
observation contracts are checked separately. The evaluation declaration and
resolved protocol are stamped in reports, not used to gate training. Token
transfer retains its token-type and encoder checks.

### 2.5 Runtime notes

`training/dqn_learner.py` handles the DQN update. The vectorized population
owns rollout, transition admission and learner cadence. The DQN branch is the
only learner algorithm. It may select vanilla or Double DQN targets.

- Rollout hidden state persists until episode completion/reset. Replay training starts each
  sampled unit at zero hidden state and carries a graph-connected online current-prefix through
  its real observations. Target prefixes are separate and advance under no-grad. Each target
  branch uses that row's exact stored successor and the after-current-prefix state without
  advancing the current prefix. Padding is excluded. Double DQN uses one online successor forward
  per length group under no-grad in eval mode. The batch includes the main unroll and a branch
  for each stored successor that differs from the next observation
  (`DQNLearner._recurrent_online_successors`).
- Vanilla and Double DQN targets use recorded successor legality, rather than the current
  environment's masks. Vanilla takes the legal target maximum; Double selects with legal online
  Q and evaluates with target Q. Non-bootstrap successor values are exactly zero. With gamma
  zero the target helper returns finite canonical rewards without reading Q entries for
  successor selection; metadata validation and population network forwards still run. On
  bootstrapped rows every legal selector entry and the selected target entry must be finite;
  illegal or unused terminal nonfinite outputs do not enter target arithmetic
  (`training/q_targets.py`, `training/dqn_learner.py`).
- Scheduled learning requires retained eligible-transition warmup AND backend sampleability.
  Authored `min_size` is positive and no greater than capacity; the explicit construction seam
  accepts a nonnegative threshold. Batch size may exceed warmup. Recurrent warmup counts
  retained transitions while sampling counts actual windows/contexts. Successive PER needs B
  distinct units; replacement sampling, including uniform sequence windows, can draw B from fewer
  positive-support units. Fixed-full windows must exist; pending episode collectors do not count
  as retained replay. The population logs changed unready diagnostics. Backend cardinality and
  archive semantics retain their separately verified replay-owner contracts
  (`config/learner_config.py`, `training/replay_contract.py`).
- Recurrent loss averages selected real rows within each unit, applies its detached returned
  weight once, then averages units. Anchor prefixes remain context. Priority feedback uses
  stable unit IDs and the loss mask. TD telemetry instead reports the unweighted mean absolute
  residual over all sampled real rows: both detached operands are promoted to float64 before
  subtraction; padding is excluded. Beta advances with completed batch episodes over the
  declared `run.identity.episodes`. Scheduler and target-copy cadence advance with successful
  optimizer updates. Gradient clipping uses the declared `learner.update.max_grad_norm`
  in `training/dqn_learner.py`.
- Full-N Q/mask/state transport remains the population invariant. Production rollout supplies
  full-population Q; selection checks bool eligibility/mask geometry and device relative to that
  Q tensor and refuses eligible rows without legal actions. For K>0 it calls the configured
  provider once with aligned eligible Q/mask/state rows and epsilons, checks the returned
  int64[K] shape/device, then scatters into full-N transport. K=0 skips the provider. Inactive
  entries retain unmasked argmax and inactive recurrent hidden state is preserved
  (`population/vectorized.py`).
- `DemoRunner.run()` constructs the replay kind declared in `learner.replay`;
  compilation enforces agreement with the brain and room for one whole flat vector tick.
  Prioritized learner replay uses an owned NumPy generator. The separate flat PER
  constructor still uses NumPy-global sampling for successive draws.
- Curiosity configuration comes from the drive. Private providers keep lane-local state,
  seeds and service clocks. Evaluation uses its declared protocol without modifying training.
- Every BAC operation publishes batch-aggregate telemetry once per batch episode
  (`training/telemetry.py`): the learner update (loss, TD, Q, pre-clip gradient norm and clip
  fraction, learning rate, target copies), per-slot gradient and weight norms (`QNetwork.telemetry_groups()`),
  dueling streams, token-set diagnostics, LSTM reset norms, replay state, curiosity service
  and provider state, and each drive term. Values accumulate on the device without host
  syncs, RNG draws or mode changes, are held as immutable snapshots on the runner's episode
  prefix, and are read once at publication. TensorBoard is the only sink; the tag table and
  step axes are in [TENSORBOARD_INTEGRATION.md](../manual/TENSORBOARD_INTEGRATION.md).

### Owned lane outcomes and global clocks

`VectorizedPopulation` retains the existing `EpisodeCompletion`, `reset`, `step_population`
and explicit-reason `flush_episode` APIs. Callers opt into complete owned envelopes by supplying
actual identities for the world instances in current lane order:

```python
population.bind_episode_worlds(
    world_ids=world_ids,
    world_episode_seqs=world_episode_seqs,
)
population.begin_batch_episode(index=batch_index, planned_horizon=planned_horizon)
population.reset()
# Run the existing rollout; flush surviving lanes with an explicit stop reason.
outcomes = population.completed_outcomes
population.commit_episode_outcomes(outcomes)
```

These variables must come from the caller's real identity/episode declarations. World IDs
are unique nonempty strings, episode sequences are explicit nonnegative integers, and each
batch needs a fresh binding. Batch indices cannot be reused. No row index, global tick,
configuration label or guessed sequence supplies missing world identity. Reset still refuses
unfinished nonempty lanes; complete them through the existing finalizer before resetting.
The ordinary runner has not adopted this binding/begin/commit protocol. Unbegun calls retain
their original completion DTO behavior without claiming qualified new envelopes.

`LaneOutcome` adds batch index/planned horizon, total/extrinsic/intrinsic/shaping reward sums,
policy entropy and concrete world identity to the existing completion DTO. POP owns eligible
lane accumulation and publishes each nonempty lane once through its guarded finalizer.
An authored terminal and the cap/budget/shutdown/checkpoint cuts keep their explicit reason;
a runner cut does not turn its actual nonterminal replay successor into a terminal row.
Reaching `max_steps_per_episode` is such a cut (`cap`): ENV ends a world only on a declared
terminal condition and pays only the declared drive, so the capped transition bootstraps from
its stored successor and that successor's recorded legal-action mask.
`completed_outcomes` returns only the current episode's events, with fresh owned CPU tensor
readings on every exposure. Mutating a returned reading cannot rewrite canonical data or
another sink's fresh reading. Publication-time fingerprints retain authority across accepted
resets, so retained original envelopes can be committed later or partially; changed-content
replay refuses. Reordered duplicate commitment is idempotent and adds no adaptive callback.
A batch counter advances once after every lane is committed, independently of lane-event count.
This identity/fingerprint history is in-memory; no bounded retirement or persistence protocol
is claimed.

`ClockLedger` is an immutable reading replaced by its population owner. `vector_ticks` uses
the existing `total_steps` unit; `eligible_transitions` includes each actual entry-eligible
terminal transition once; `optimizer_updates` counts successful Q steps, with skipped learning
adding zero. `completed_batch_episodes` counts completed outcome commitments. Predictor row,
minibatch and drop counters have separate units; they never substitute for Q updates. Train
frequency remains vector-paced, PER beta is paced by completed batch episodes, target/LR schedules use successful Q updates, and
warmup/capacity use retained transitions. Lane survival remains lane-local..

Owned entropy freezes each lane's last eligible predecessor-Q signal before physics. For
width A>1 it uses `p = softmax(Q)` and `-sum(p * log(p + 1e-10)) / log(A)` over every action
column, without a legality mask or epsilon-policy mixture. Finite width1 input has deterministic
entropy0. Eligible nonfinite Q refuses before physics; static curriculum does not create a
zero fallback for invalid input. Inactive sibling ticks do not overwrite a completed lane's
entropy.

Native checkpoints persist the learning ledger and the world boundary. The latest verified
checkpoint determines the next episode. The database frontier detects missing publications
but cannot override a newer verified file. Resume restores the runtime boundary before
truncating the metrics, recording and TensorBoard tails. Explicit rewind selects a
verified sequence and removes newer publications. Every refusal (identity, missing or foreign
publication, legacy event file, unwritable log, second writer) precedes the first sink change,
and reopening a judged boundary (failed horizon, episode limit, step budget) writes nothing
while still completing an interrupted frontier publication.

---

## 3. The design target — not built

Everything in this section is **target state with zero code footprint**. It is preserved because
it remains the direction, not because it shipped. Sources:
`archive/BRAIN_AS_CODE-2026-live.md`, `archive/hld/02-brain-as-code.md`. Their status lines are
false; their design content is worth keeping.

The design is **three layers**, lining up with three audiences — people who care what the agent
is *allowed* to do, people who care how it is *built*, and people who care how it *thinks, step
by step*:

### Layer 1 — cognitive topology ("the character sheet") — **not built**

The public-facing definition of the agent as a character: the layer a policy reviewer or an
instructor signs off on. Declares the behaviour contract in human terms — which cognitive
faculties are enabled (perception, world model with a rollout depth, social model, hierarchical
policy with a meta-controller period), personality dials (greed, agreeableness, curiosity,
neuroticism), **panic thresholds** (below which emergency behaviour overrides the normal
planner), **compliance** (a hard `forbid_actions` veto list plus penalized actions), and
introspection settings (whether the agent publishes *why* it chose a goal, for glass-box UI).

The point of the layer: panic stops being a magic mystery in code and becomes a parameter in a
file you can read; a safety policy literally binds behaviour; and "what kind of entity did you
just put in my sim?" has a plain-language answer.

**Status: not built.** `cognitive_topology` returns zero hits in `src/` and `configs/`.

### Layer 2 — agent architecture ("the engineering blueprint") — **partially real**

Module implementations, network types, interface contracts, pretraining. This is the layer the
realized slice in §2 belongs to: `brain.yaml` is a narrow, flat form of it — one network, one
optimizer, one loss — with no module registry, no per-module interface contracts, and no
composition of named cognitive modules.

**Status: the network/optimizer/loss surface is real; the module-registry design is not.**
`agent_architecture` returns zero hits.

### Layer 3 — execution graph ("the think loop") — **not built**

The think-loop DAG: which modules run in which order each tick, wired by symbolic bindings, with
governance ordering made explicit (panic evaluated before ethics, ethics before action
emission). An `EthicsFilter` sits in the module registry like any other module, with the job of
enforcing Layer 1's contract.

The archived design also specifies a **cognitive hash** over all three layers, a run-bundle
layout carrying the three YAML files beside `universe_as_code.yaml`, and factory/executor
modules (`agent/factory.py`, `agent/graph_agent.py`, `agent/graph_executor.py`).

**Status: not built.** `execution_graph` returns zero hits; none of those modules exist.

### What "not built" costs, concretely

Today a designer can change the *shape* of the network but not the *shape of the thinking*.
Anything resembling a behaviour contract, a panic override, an action veto, or a multi-module
think loop is Python-editing work — which, by this project's own design test, is the defect
worth naming rather than a shortcut.

---

## 4. The bridge: token observations

The current observation is a compact fixed-capacity serialization of typed tokens.
`TokenSetEncoder` expands one type at a time with its compiled static context, applies the
selected linear or interaction row encoder, and pools the mixed set with the declared
`mean` or `attention` aggregator. The encoder's observation contract does not depend on
memory or head.

The [token observation design](../design/2026-08-22-token-observation-representation-design.md)
describes the type system, compiled `TokenSpec`, visibility filtering, network input and
transfer contract.

Two consequences matter for BAC:

1. **Explicit, required exposure.** The migration makes observation exposure per-variable and
   explicit — which is the natural vehicle for fixing the systemic access-control gap named in
   `HLD.md` §8, and therefore the prerequisite for a Layer 1 that can meaningfully declare what
   an agent is allowed to *perceive*.
2. **Structured input makes structured cognition worth declaring.** Once observations arrive as
   typed tokens, an attention or set-based policy stops being an equivalent reparameterization
   of a flat MLP and starts being a genuinely different mind — at which point declaring the
   architecture, rather than the layer sizes, earns its authoring surface.

The compiler discovers `brain:` by its wrapper and scope, not by its filename. A complete
level declaration replaces the pack brain. See [declaration discovery](../config-schemas/declarations.md).

---

## 5. References

- **Schema**: `docs/config-schemas/brain.md` (archived 2026-08-24; content may be
  stale) — the field-level reference for `brain.yaml`
- **Source**: `src/townlet/config/brain_config.py` (DTOs), `src/townlet/agent/networks.py`
  (network classes), `src/townlet/agent/network_factory.py` (construction),
  `src/townlet/population/vectorized.py:876` (selection)
- **Provenance**: `src/townlet/universe/compiled.py` (`brain_hash`, `pack_brain_hash`),
  `src/townlet/training/checkpoint_utils.py` (`assert_checkpoint_identity`)
- **Token migration**: `docs/design/2026-08-22-token-observation-representation-design.md`
- **Architecture context**: `HLD.md` (the trio and the provenance contract), `UAC.md`, `VFS.md`
- **Design history (status lines false, design content useful)**:
  `archive/BRAIN_AS_CODE-2026-live.md`, `archive/BRAIN_AS_CODE.md`,
  `archive/hld/02-brain-as-code.md`
- **Status**: [README](../../README.md) §[Observation and brain](../../README.md#observation-and-brain)
  and §[Intended, not built](../../README.md#intended-not-built) — authoritative over this document
