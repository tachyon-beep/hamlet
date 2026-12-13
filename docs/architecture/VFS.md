# Variable & Feature System (VFS): the state, observation and transition ABI

Document date: 2026-12-11, updated 2026-12-13 for main 00f971ec.
Status: Decided design. Rulings are John's, 11-13 Dec 2026, numbered as in
[OPEN_QUESTIONS](OPEN_QUESTIONS.md) (decisions log: [CHANGES](CHANGES.md)).

File:line evidence cites main 07b865072 (11 Dec) unless it names 00f971ec. *Landed since*
notes mark what PRs #121-#125 changed on 12-13 Dec; where a note and older text disagree,
the note is current.

**Audience:** engineers working on the engine, the compiler or the brain; designers who want
to know what a declared variable *is* once it is compiled.

**How to read this document.** It is the design of the VFS ABI. The authoring contracts
(every field, every refusal) live in the config-schema pages and are not repeated here:
[variables](../config-schemas/variables.md), [expressions](../config-schemas/expressions.md),
[rules](../config-schemas/rules.md), [terminals](../config-schemas/terminals.md). The README is
the status authority for what ships; this document says what is built and what is designed,
and marks the difference. Sections marked *(target, not built)* are design; everything else
describes main at 07b865072, with file:line evidence, and *Landed since* notes bring it to main
00f971ec.

Related documents: [UAC](UAC.md) (the world-rules surface that compiles down to VFS),
[COMPILER](COMPILER.md), [STRATA](STRATA.md) (position and space, which are not VFS state),
[BAC](BAC.md) (the brain that reads VFS observations), [AGENTS](AGENTS.md) (the agent model,
instancing and brain binding), [EXPERIMENTS](EXPERIMENTS.md) (measures, "done", group
reductions, comparison), [RUNTIME](RUNTIME.md) (the environment, effects, items and custody
around the store).

---

## 0. What VFS is

VFS is the typed store that every world mechanic reads and writes, the contract that says who
may read and write each value, the compiled observation built from it, and the compiled
transition schedule (the **VFS Transition Compiler**, VTC) that changes it each tick.

```text
UAC declarations (variables, actions, affordances, rules, terminals, drive)
        │  compiled by the universe compiler
        ▼
VFS  ── one variable store, with scopes, bounds, lifetimes and an access policy per variable
     ── the observation ABI: a TokenSpec built from what is exposed
     ── the transition schedule (VTC): phase-ordered, typed, hashed writes
        │
        ▼
BAC  ── a brain reads the tokens and chooses an action; the learner trains on rewards
```

In one sentence: **VFS says what exists, who can see it, who can change it, how it reaches a
brain, and how declared rules change it over time, all as compiled, hashed data.**

Two things follow from John's framing of the kit:

- **VFS has no built-in notion of survival.** A meter is only a bounded variable (#119), and
  how an episode ends is only a declared terminal. By design, a world of one variable called
  `zyjkl` on an aspatial stratum is as legitimate a VFS world as Hamlet's eight needs: an
  experiment is "what are you measuring and what are you calling done", and VFS supplies the
  first half's raw material. (Whether that world compiles today, given the families a pack
  must still declare, is checked in [REFERENCE_EXPERIMENTS](REFERENCE_EXPERIMENTS.md); this
  pass did not compile it.)
- **VFS is where "an agent is a coherent group of variables that can be instanced" has to
  live.** Today it does not: the store has one implicit agent per world (§3.3, S1). §9-§11 set
  out what VFS must grow to carry John's agent model; [AGENTS](AGENTS.md) carries the rest of
  it (brain binding, scoping, pairings).

The high-school example ("just declare an agent, health, money, tiredness and then give them a
job and a bed") is, in VFS terms, three bounded `agent` variables. The job and the bed are
affordances ([UAC](UAC.md)) whose interactions write them:

```yaml
variables:
  version: "1.0"
  item_profiles: []
  declarations:
  - {id: health,    scope: agent, type: scalar, lifetime: episode, semantic_type: custom,
     initial_value: 1.0, bounds: [0.0, 1.0], readable_by: [engine, agent], writable_by: [engine],
     exposed_to: [agent], normalization: {kind: minmax, min: 0.0, max: 1.0, clip: true}}
  - {id: money,     scope: agent, type: scalar, lifetime: episode, semantic_type: custom,
     initial_value: 0.0, bounds: [0.0, 100.0], readable_by: [engine, agent], writable_by: [engine],
     exposed_to: [agent], normalization: {kind: minmax, min: 0.0, max: 100.0, clip: true}}
  - {id: tiredness, scope: agent, type: scalar, lifetime: episode, semantic_type: custom,
     initial_value: 0.0, bounds: [0.0, 1.0], readable_by: [engine, agent], writable_by: [engine],
     exposed_to: [agent], normalization: {kind: minmax, min: 0.0, max: 1.0, clip: true}}
```

Every field this sketch needs is written out; the fields it omits are ones the validator treats
as absent rather than as hidden behaviour (§4.1). This sketch has not been compiled in
this pass; the full pack is in [REFERENCE_EXPERIMENTS](REFERENCE_EXPERIMENTS.md).

---

## 1. Status

| Capability | Status | Evidence |
| --- | --- | --- |
| One variable store: every global, agent and affordance variable in one `VariableRegistry`, item state in its arena | Built | #114; `vfs/registry.py:165-254` |
| Meters are bounded `agent` variables; depletion, recovery and cascades are authored `rules`, a lethal bound an authored terminal | Built (#121, 12 Dec): the `bars` family and the `meter` token are deleted (§3.2, §5.3) | At 00f971ec: no `bars` entry in `FAMILIES` (`universe/families.py:394-523`); `configs/default_curriculum/rules.yaml`, `terminals.yaml` |
| Scopes `global`, `agent`, `item`, `affordance` | Built | `vfs/schema.py:48-59` |
| Several agents in one world (scopes or storage that relate two agents) | Target (not built): S1 | `vfs/registry.py:188` (`self.num_worlds = num_agents`); README "Several agents in one world: Intended" |
| Variable groups instanced as agents and items | Target (not built) | §9 |
| Static access control, actors `engine` and `agent` | Built | `vfs/access_policy.py:6-31`; `vfs/registry.py:1078-1110` |
| Richer actors (other agents, roles, brains) | Target (not built) | §11 |
| `readable_by: [agent]` on an unexposed variable | Built but has no reader | the only `reader="agent"` call sites are token publishers (`environment/token_publishers.py:861, 1029, 1197, 1226`), which bind exposed variables only |
| `writable_by` binding engine dynamics | Built (q24) at 00f971ec: the cost paths that wrote around it were removed with costs (#121, §4.3) | checked for authored writes at compile (`universe/validation/static_access.py:120-126` at 00f971ec) and for VTC commits at run time (`environment/vectorized_env.py:1813-1823` at 00f971ec); only `engine` can be a writer until q66 |
| Exposure to the agent as `variable_element` tokens | Built | `universe/dto/token_spec.py`; `environment/token_publishers.py` |
| Exposure per experiment, not per level (q29) | Built | `variables` is a pack-only family (`universe/families.py:360-367`); levels vary presence, not exposure (§4.4) |
| Normalisation `minmax`, `log_scaled` (both with `clip: true`), `cyclical_sin_cos`, `binary` | Built | `universe/dto/token_spec.py:974-1033` |
| Normalisation `none`, `zscore`, `one_hot`, `rank_scaled`, `masked_value` | Parses but inert (can never compile) | normalisation exists only at exposure (`config/variables_config.py:126-127`), and exposure refuses these five (`token_spec.py:999-1031`) |
| Expression variables (derived state), mark-and-sweep evaluation, history operators, counter-based draws | Built | `vfs/profiles.py`, `vfs/evaluator.py`, `vfs/history.py`, `vfs/random_draws.py` |
| Expression type and shape checking, domain errors | Built | `world/expression/type_checker.py`, `world/expression/domain.py`; #91 |
| Filtered reductions over a group's instances, `*_over(group, var, where:, empty:)` (q27) | Target (not built). *Landed against q27 (#123, 13 Dec):* unfiltered `sum_agents`, `min_agents`, `max_agents`, `mean_agents`, `any_agents`, `all_agents`, to be replaced | At 00f971ec: `world/expression/functions.py:1582-1638` (kernels), `:2091-2151` (registrations); §10 |
| Inventory predicates (`has_item`, `count_items`) | Target (not built) | `docs/config-schemas/expressions.md:1229` |
| `time_in_window` on a day other than 24 ticks | Built (#121) with an explicit `period` argument, against q32 (period from `day_length`, not built yet) | At 00f971ec: `world/expression/functions.py:2408-2420` (`time_in_window(time, start, end, period)`) |
| `simplex_noise` as its own field | Not built (alias of `perlin_noise`) | `world/expression/functions.py:2133-2137` |
| Transition phase graph, eleven named phases | Built | `vfs/transition_graph.py:25-39`; #91 |
| Action writes, occupancy claims, interaction progress, transition `rules`, bounds clamps | Built (the generated meter programs went with `bars`, #121) | At 00f971ec: `vfs/transition_schedule.py:37-45`; `vfs/vtc.py` |
| `rules` in a shipped pack | Built (#121): the survival worlds author their meters' dynamics as rules | At 00f971ec: `configs/default_curriculum/rules.yaml` and others |
| Compile-time write type and shape checks | Built | `vfs/vtc.py:564-627` (`_write_shape_refusal`, `_element_payload_refusal`); code `VTC-WRITE-TYPE` |
| Compositions `overwrite`, `additive_delta`, `multiplicative_modifier`, `min`, `max`, `priority_write`, `claim_if_free`, `capacity_claim` | Built | `vfs/vtc.py:630-655` |
| Compositions `clamp` and `last_write_wins` as distinct modes | Parses but inert (both behave as `overwrite`) | `vfs/vtc.py:630` (`_STORING_COMPOSITIONS`) |
| `telemetry_label` on writes and the rule `effect` label | Parses but inert (no emitter) | labels appear only in refusal and assertion messages in `vfs/vtc.py`; nothing in `environment/`, `demo/`, `population/` or `recording/` reads them |
| `NotImplementedError` branches in generated programs | Unreachable | `vfs/vtc.py:1440, 1507, 1509, 1607, 1609`; their compilers fix the composition and condition (`vfs/vtc.py:2940, 3053-3055, 3150-3152`) |
| Identity hashes (`variable_schema_hash` ... `vfs_hash`) and the checkpoint identity gate | Built | `vfs/schema_hashes.py:19-66`; `universe/compiler.py:566-573`; `training/checkpoint_utils.py:598-632` |
| Variables created at run time | Target (not built) | README; the registry's dynamic mode was deleted |

---

## 2. Principles

1. **Physics are data; values are data.** The engine enforces rules; declarations state them.
   Rewards and endings are declared (drive terms, terminals), not engine code.
2. **No hidden defaults.** Every declaration field is required and written out, `null`
   included. Where the code still carries a default, it is a gap to close (§4.1, §12).
3. **State is typed.** A variable declares type, shape, scope, lifetime, bounds, initial value
   and access policy. The compiler proves the type *and* the row shape of every expression and
   write.
4. **Visibility is modelled.** Read access and exposure say what an observer may know, not only
   what code may touch. Today the only observers are the engine and "the agent" (§4, §11).
5. **The observation layout is an ABI.** It is compiled, hashed and checked at resume, never
   hand-counted. Do not copy a dimension into a document: read `token_spec.total_dims`,
   `token_spec.census` and `token_spec.row_layout()` from the compiled level.
6. **Transitions are compiled and hashed.** The transition schedule is part of run identity.
7. **No engine notion of survival, position or HP in VFS.** A meter is a bounded variable;
   death is a terminal someone declared; position is stratum state ([STRATA](STRATA.md)), not a
   registry variable.
8. **No user Python.** Everything a designer can express, including anything advanced, is a
   declared primitive "in the box". The expression language is closed (§7).

---

## 3. Variables

### 3.1 The declaration

A pack has exactly one `variables` declaration (pack scope only; a copy under `levels/` is
refused). Each entry declares `id`, `scope`, `type`, `lifetime`, `semantic_type`, an initial
value (or a tensor `initial_value_mode`), `bounds`, `readable_by`, `writable_by` and
`exposed_to`, plus `normalization` when exposed, `expression` for derived state and `profile`
for item state. The contract, with every refusal, is
[variables.md](../config-schemas/variables.md); the DTO is
`config/variables_config.py` (`VariableDeclaration`, `extra="forbid"`).

| Field | What it decides |
| --- | --- |
| `scope` | which instances hold a value (§3.3) |
| `type` | `scalar` (float32), `bool`, fixed or N-wide int/float vectors, references (`agent_ref`, `item_ref`, `affordance_ref`, `effect_ref`), tensors (`vfs/schema.py:449-466`) |
| `lifetime` | `tick` (reset before each step), `episode` (reset with the environment), `persistent` (carried across resets and saved in checkpoints) |
| `semantic_type` | `temporal` or `custom` (`vfs/semantic_type.py`); feeds the token descriptor and the clock detector |
| `bounds` | `[low, high]` on a stored numeric scalar of any scope, or `null`; the engine clamps a bounded variable after every write that fires and at `clamp_and_validate` |
| `readable_by`, `writable_by`, `exposed_to` | the access policy (§4) |
| `normalization` | how an exposed value is scaled into its token (§5.2) |
| `expression` | makes the variable derived: recomputed each instant, never written (§3.5) |

A variable id is an expression identifier, unique in the roster, and not one of the reserved
engine names (`tick`, `agent_id`, `self`, `target`, `intensity`, `elapsed_ticks`,
`duration_remaining`). An `id` is identity: renaming one is a schema break that refuses resume.

### 3.2 Meters are bounded variables

A meter is a stored, bounded, exposed `agent` scalar declared in `variables`; a level's
`bars` names it by id and adds its per-tick rates, cascades and lethal flags (#119,
`config/bars_v2_config.py:225-275`). It is read and written by its bare id like any other
variable. A lethal flag lowers to a failure terminal ([terminals](../config-schemas/terminals.md)).
Nothing in VFS treats a meter as "health" or "survival": the name is the designer's.

Two meter-era assumptions remain in the engine (see §4.3 and the open question in §12):

- **Costs can name only meters.** An affordance's `costs` is checked against the level's
  meters (`universe/validation/semantics.py:840-843`), and movement costs come from each
  meter's `depletion.move`. A bounded non-meter variable cannot be a cost.
- **Cascade and modulation thresholds are read as raw values but capped at 1.0.** The DTOs
  take `threshold` in `[0, 1]` (`config/bars_v2_config.py:131`,
  `config/affordances_v2_config.py:216`), and the generated cascade compares the source's raw
  value against it (`vfs/vtc.py:2908`). For a meter bounded wider than `[0, 1]` (the shipped
  `money` is `[0, 999999]`) a cascade could fire only below 1.0. No pack does this yet; the
  defect is latent *(inferred, not run)*.

*Landed since (#121, 12 Dec; 00f971ec):* the `bars` family is deleted, and both assumptions with
it. A meter is a bounded `agent` variable read and written by its bare id, and nothing else:
depletion, recovery and cascades are authored transition rules (§6.5), and a lethal bound is an
authored failure terminal (for example `energy_lethal_min`, `when: energy <= 0.0`, in
`configs/default_curriculum/terminals.yaml`). A rule's condition compares raw values, so a
threshold on any bounded variable works (q26). Affordance `costs`, `costs_per_tick` and
`opening_hours` are refused with the authored replacement named: a price is a `requires`
conjunct plus a leading command on any variable (`config/affordances_v2_config.py:35-39`), and a
modulation is a `let` in a command list that scales an interaction's benefit, never its cost
(`affordances_v2_config.py:173-181`). The `presentation` family names the viewer's critical cue
(`critical_below`/`critical_above`, `config/presentation_config.py:14`); the viewer no longer
infers it from a meter.

### 3.3 Scopes and the S1 world axis

| Scope | One value per | Storage (engine-internal) |
| --- | --- | --- |
| `global` | world | `[num_worlds, *payload]` |
| `agent` | agent | `[num_agents, *payload]` |
| `affordance` | affordance, in each world | `[num_worlds, affordance_count, *payload]` |
| `item` | item instance, by profile | the item arena, `[num_worlds * items_per_world, max_profile_vars]` (`item_vfs`) |

**The batch is N independent single-agent worlds** (owner ruling S1, 2026-10-25, recorded in
the remediation STATUS §3, which #125 deleted; at 00f971ec the rule is
`CONTRIBUTING.md:120-123`). The registry bakes it in: `num_worlds = num_agents`
(`vfs/registry.py:188`), and world `i` is agent `i`'s. Every reader and writer addresses its own world's row; episode resets
are batch-wide; the engine `tick` is written into every row in lockstep. There is no scope that
relates two agents, because no two agents share a world. `pair`, `message`, `zone`, `group` and
`agent_private` were deleted; a declaration naming one fails at parse.

This is the single biggest gap between VFS and John's agent model. "An agent" today is not a
group of variables; it is *the* row of the `agent` scope in a world that has exactly one.
§9 sets out the target.

References stay in their world: an `agent_ref` in world w names w or -1, an `item_ref` a row of
world w or -1, checked on every write and restore. A constant reference is refused at compile.

### 3.4 Affordance and item state

`affordance` state is one row per affordance per world. An affordance-scope scalar may declare
one initial value per affordance (a mapping keyed by affordance name). Its writers are
occupancy claims (§6.4) and transition rules; an affordance's own `available_when`, `requires`
and commands read their own row. Exposed, it publishes one `variable_element` row per
affordance slot, present when that affordance's token is.

`item` state is grouped by **item profile**: a named set of variable declarations
(`item_profiles` in the `variables` declaration), instanced into the item arena as items spawn.
Item state never enters ordinary registry storage; it is read and written through
`read_item` / `write_item`, which check the profile variable's policy
(`vfs/registry.py:1100-1168`). The item arena does not run expressions, vectors, tensors or
non-episode lifetimes.

Item profiles are the nearest thing VFS has to John's "coherent group of variables that can be
instanced": a declared group, a fixed per-world capacity, instances created and destroyed at
run time, state read through a qualified name (`item.<x>`). §9 proposes generalising exactly
this.

### 3.5 Expression variables (derived state)

A `global` or `agent` variable that carries an `expression` is derived: the compiler parses
and type-checks it, proves its row shape, orders the dependency graph (a cycle refuses unless a
`lag` closes it) and the evaluator recomputes it once per instant by mark-and-sweep, after the
transition phases and before terminals (`vfs/profiles.py`, `vfs/evaluator.py`). Writing to one
is refused (`UAC-STATIC-WRITE`). A write or rule that reads one gets the expression inlined, so
it sees the value on the state the write sees; history operators, position functions and draws
are the exceptions and read the stored value.

This is what the old design called a `FeatureDef`: there is no separate feature declaration.
"Distance to the nearest bed" is an agent expression variable,
`distance_to_affordance("BED")`.

History operators (`lag`, `delta`, `ema`, ...) and random draws (`uniform`, `normal_dist`,
counter-based and reproducible per world) are specified in
[variables.md](../config-schemas/variables.md#history-operators) and
[§ Random draws](../config-schemas/variables.md#random-draws).

### 3.6 Abstract variables and generalisation

The engine never reads a variable's name for meaning. A need can be called `N_042` and the
agent learns it only through the rules that write it and the rewards that read it. That makes a
research design possible that the kit should eventually support: train on worlds with
randomised variable and affordance names over one relationship structure, test on unseen names.
No surface supports the train/test split today (a test-only checker was deleted, VFS WP6);
it belongs with experiment comparison in [EXPERIMENTS](EXPERIMENTS.md).

---

## 4. Access control and exposure

### 4.1 What is built

Every registry variable and item-profile variable carries a static, frozen policy:

| Field | Admitted values |
| --- | --- |
| `readable_by` | `engine`, optionally `agent`; `engine` is required |
| `writable_by` | `[engine]` or `[]` (a runtime-immutable literal) |
| `exposed_to` | `[]` or `[agent]`; exposure requires `agent` in `readable_by` |

The vocabulary is closed in one function, `validate_static_access`
(`vfs/access_policy.py:6-31`), used by the declaration DTO, the token spec and the registry.
The registry checks every `get`, `set`, `set_engine_value`, `read_item` and `write_item`
against the frozen policy, and refuses any actor other than `engine` or `agent`
(`vfs/registry.py:1078-1110`). At compile, every authored write (action writes, rules,
affordance and item commands, effects) is refused if its target denies the engine write, or
is an expression variable (`universe/validation/static_access.py:119-139, 248-277`). Policies
are part of `variable_schema_hash`, so a changed policy refuses resume.

Nine declaration fields default to `None` in the DTO (`config/variables_config.py:67-81`), but
most are "absent" markers the validator checks for consistency (`profile`, `dims`, `shape`,
`initial_value_params`), and `initial_value` is checked for presence (`model_fields_set`).
`normalization` is the one with a meaning an author meets (`config/variables_config.py:74`): a
hidden variable may omit it; `expression` (absent means a stored variable) and `description` are
the others (COMPILER.md §11.1). It is required exactly when
`exposed_to` is non-empty and refused otherwise (`variables_config.py:126-127`).

### 4.2 What it means today

- **"The agent" is the one agent of its world.** `agent` as a reader means "the policy of the
  world this row belongs to". There is no other agent to read anything.
- **`readable_by: [agent]` without exposure grants nothing usable.** The only code that reads
  as `agent` is the token publisher, and it binds only exposed variables
  (`environment/token_publishers.py:861, 1029, 1197, 1226`). So "agent-readable, unexposed" and
  "engine-only" behave the same.
- **Exposure composes through expressions.** `readable_by` gates who reads a variable by name,
  not where its information flows. An exposed expression over engine-only inputs publishes
  their combination. A reward over hidden state also leaks it. This is static role access,
  not an information-flow guarantee (variables.md says the same).
- **Engine dynamics act as `engine`.** Effects, the VTC and the evaluator write as the one
  `engine` actor; there is no `vtc` or `effects` role, and an agent never writes the store
  directly (it chooses an action, whose declared writes the engine applies).

A useful pattern the closed vocabulary does support is ground truth beside a perception of it:

```yaml
- id: "true_health"
  scope: "agent"
  type: "scalar"
  lifetime: "episode"
  semantic_type: "custom"
  initial_value: 1.0
  bounds: null
  readable_by: ["engine"]
  writable_by: ["engine"]
  exposed_to: []

- id: "perceived_health"
  scope: "agent"
  type: "scalar"
  lifetime: "episode"
  semantic_type: "custom"
  initial_value: 1.0
  bounds: null
  readable_by: ["engine", "agent"]
  writable_by: ["engine"]
  exposed_to: ["agent"]
  normalization: { kind: "minmax", min: 0.0, max: 1.0, clip: true }
```

`perceived_health` is written by an action write, an effect or a rule; there is no
"perception model" writer. True state, self-perceived state, publicly signalled state and
socially inferred state are the raw material for partial observability, misperception and
deception. Only the first two are expressible until several agents share a world (§11).

### 4.3 Engine dynamics that write around the check

The access check binds authored writes and the VTC commit, but not every engine write:

| Write | Path | Checked against `writable_by`? |
| --- | --- | --- |
| Action writes, transition rules | VTC → `_commit_vtc_transition_state` → `authorize_write` + `set_engine_value` (`environment/vectorized_env.py:1804-1814`) | Yes, at compile and at commit |
| Passive depletion, cascades, bounds clamps | the same VTC commit, but only for targets in `written_targets` = rule and action targets plus bounded engine-writable variables (`vfs/transition_schedule.py:125, 293`) | For a meter with `writable_by: []`, the generated depletion and cascade results are never committed: silently dropped, not refused *(inferred, not run)* |
| Movement costs | in-place on the `agent_state()` view (`environment/action_executor.py:90-92`) | No |
| Affordance costs, instant and per tick | in-place on the `agent_state()` view (`environment/affordance_engine.py:159, 177, 245, 260`) | No |
| Effect and interaction commands | `authorize_write_path` then `registry.set(..., writer="engine")` (`effects/executor.py:142`, `effects/context.py:203-247`) | Yes |
| Effect admission rollback | restores a captured snapshot of `registry._storage` (`effects/admission.py:89-115`) | No (a restore, not a new write) |

`agent_state()` (`vfs/registry.py:394-400`) is a live view whose in-place writes land in the
registry without an actor. Nothing refuses a meter declared `writable_by: []` at compile
(`meter_problems` does not check it), so such a meter would be drained by movement and costs
but not by its own depletion rate *(inferred)*. Either `writable_by` should bind every engine
dynamic, or the engine's own physics should be declared exempt; see the open question in §12.

*Landed since (#121, 12 Dec; 00f971ec):* the movement-cost and affordance-cost rows are gone, and
so are generated depletion and cascades. Costs are authored: a movement or interaction cost is a
rule write (`move_cost`, `interact_cost` in `configs/default_curriculum/rules.yaml`, through the
VTC commit) or a leading command in an affordance's list (through `authorize_write_path`), so
every engine write of a registry variable now passes the `writable_by` check, which is q24's
ruling. Command lists commit once per world per engine step (`commit_worlds`,
`vfs/registry.py:414`). The effect admission rollback remains a restore
(`effects/admission.py:101-109`).

### 4.4 Exposure by level *(target, not built)*

Observation exposure was meant to be a curriculum mechanism: the same world presented with
health exact, noisy or hidden; time exact or only cyclical. Today `variables` is pack scope
(`universe/families.py:360-367`), so a level cannot change what is exposed; it can only change
partial vision ([STRATA](STRATA.md)). Since the curriculum is static ([BAC](BAC.md)), the
practical use now is **comparison**: two experiments that differ only in exposure, compared in
the [EXPERIMENTS](EXPERIMENTS.md) sense.

> **Open question for John:** should exposure be a level-scoped (or experiment-scoped) setting
> separate from the pack-scope variable declaration, so that "same world, different epistemic
> access" is a one-line change between two compared experiments?

> **John's ruling (12 Dec 2026, CHANGES.md q29):** Exposure is set per experiment, not per level, because it moves the token schema; levels vary presence, not exposure.

*Built as ruled:* `variables`, and with it `exposed_to`, is pack scope, like the `experiment`
declaration (`universe/families.py:395` at 00f971ec), so two experiments that differ in exposure
are two packs. The heading's "target" is the per-level mechanism this ruling declined.

---

## 5. The observation ABI

### 5.1 Tokens

The compiled observation is a `TokenSpec` per level (`universe/dto/token_spec.py`): a closed
roster of seven token types, fixed payload schemas, per-level capacities and deterministic slot
bindings. At 07b865072 the roster was `self`, `meter`, `affordance`, `agent`, `item`, `effect`,
`variable_element` (`token_spec.py:136-140`). *Landed since (#121, 12 Dec):* at 00f971ec it is
`self`, `affordance`, `agent`, `item`, `effect`, `variable_element`, `structure`
(`universe/dto/token_spec.py:122`): a meter is a `variable_element`, and `structure` is one
blocked arena cell ([STRATA](STRATA.md) §7.4). At run time `TokenObservationEncoder`
(`environment/observation_encoder.py:197`) dispatches one publisher per type; each publisher
writes presence first, then payload. There is no observation-field mask and no separate
observation-field path.

An exposed registry variable publishes as `variable_element` tokens: global and agent state
through the registry arena, affordance state one row per affordance slot, item-profile state
one row per item slot. Partial vision does not change the layout: publishers clear presence
and payload of out-of-range entities, so full- and partial-vision levels of one pack share a
token schema.

A token's identity is its declared descriptor (scope, semantic type, normalisation kind and
bounds, dtype, lifetime, initial value, shape), never its name. Two exposed variables with
equal descriptors are one token to a permutation-invariant encoder, which the compiler refuses
under `slot_identity: none` (`TOKEN-IDENTITY`).

> **John's ruling (12 Dec 2026, token identity, settled in his local Hamlet session):** learned slot identity is
> re-keyed by the entity it binds (variable id, affordance name, effect id) instead of by static
> slot. Measured in that session: zero-shot transfer error 0.020 against 0.187 today, as good as
> designer-declared traits, and it tells effect twins apart. Designer-declared traits come too, in
> the same lane (John: "Now, in this lane"); that session reports they add no schema or hash cost.
> Whether entity keying also carries the agent and item join key (§9.2, G-1) is not confirmed here.
> (Ruled since in v3: it does not; items join through `owner_slot`, agents have no key yet, §9.2,
> where a defect in that join and its 13 Dec ruling, q53a, are recorded.)

> **John's ruling (12 Dec 2026, settled in his local Hamlet session; made exact by v3, next
> box):** the `token_set` brain with a linear row encoder and `mean` pooling stays as a real weak
> baseline instead of being refused outright (John: "Warn, refuse only inert"). It sees totals and
> how many tokens are present, never which token holds which value. This moved his earlier
> ruling that every `token_set` collision refuses. The exact rule per brain, including which
> twins this brain still refuses, is in the next box.

> **John's ruling (12 Dec 2026, from his local Hamlet session's v3 design, §4.1, with rulings A
> and B made after it):** the twin rule depends on the kind of brain.
>
> - **Flat MLP:** compiles with no check, warning or stamp; it reads slots by position. Declared
>   traits are never read (report R7).
> - **Feedforward set brains** (attention, or a small network per token) under `none`: twins
>   refuse (`TOKEN-IDENTITY`). Every frame is symmetric in the twins and there is no history;
>   swapping energy and health on L1 moved nothing under any of the four set brains.
> - **Recurrent set brains** under `none` (ruling A): twins compile with warning **R6** and a
>   **`history_only`** stamp. v3's fallback (refuse, as the feedforward row) does not apply.
>   Measured in that session: they recover which twin is which from history when the twins' rules
>   differ, 1.25× to 10.5× slower than learned identity, and on one setup 2 of 5 seeds didn't get
>   there. The compiler can't tell twins whose rules differ from twins whose rules are equal
>   (which can never be told apart), so they get the stamp rather than a clean pass.
> - **Linear row encoder with `mean` pooling**, feedforward or recurrent: under `none`, twins
>   whose presence varies refuse; twins that are always present compile. Under `learned`, the
>   level is refused where no embedded slot has varying presence (`BRAIN-SLOT-IDENTITY-INERT`)
>   and compiles otherwise. Report **R1** ("brain reads sums only") fires on every such level, and
>   (ruling B) the **`sums_only`** stamp fires whenever R1 fires, once for each token type with two
>   or more value-carrying slots, under either setting, not only for always-present twins.
>   Traits on always-present tokens are inert here and reported (R5), not refused.
>
> A stamp is a `degraded:` line carried by the compiled level, its artifact, the run's records,
> the checkpoint and the evaluation report. It enters no hash and gates no resume.
> Not yet measured: the evidence is supervised learning on one toy dynamic; real RL training with
> sequence replay hasn't been tried.

*Landed since (#121, 12 Dec; 00f971ec):* the per-level twin rule above is built
(`binding_findings`, `universe/compilers/observation.py:240`), with the stamps
(`DegradationKind = Literal["sums_only", "history_only"]`, `universe/dto/token_spec.py:2016`)
recorded in every run record a comparison reads (the run database, TensorBoard, checkpoints,
evaluation reports and the regression benchmark) and recomputed on load. `slot_identity: learned`
is keyed by the declaration it binds (`IdentityKey`, `token_spec.py:1881`), and effects get their
own table. `check` reports what a level's brain cannot bind, and near-twins.

> **John's ruling (12 Dec 2026, v3 with ruling D):** declared traits are one root mapping per
> family (`variables`, `effects`, `affordances`), naming each role and the entities that play it:
> `traits: {role: [entity, ...]}`, or `traits: {}` when there are none. No entity carries a
> per-entity trait field; this replaces v3 §3.1's per-entity list. Each family is its own
> vocabulary, so the same word in two families is two traits. Item-profile variables are spelled
> `profile:id` everywhere (in trait lists, identity keys and reports).

*Landed since (#121):* built. `traits: {role: [entity, ...]}` sits at the root of `variables`,
`effects` and `affordances` (`TraitRoles`, `config/trait_roles.py:12`; validated by
`_check_traits` in `universe/families.py`), read as learned vectors shared by everything that
carries them. Transfer carries learned identity by declaration key and traits by name; anything
the source lacks keeps the target's value.

### 5.2 Normalisation

Normalisation belongs to exposure: it is required exactly when a variable is exposed and
refused on a hidden one. `require_exposure_normalization` (`token_spec.py:979-1033`) admits
only bounded kinds, and `CompiledValueNormalizer` (`environment/token_publishers.py:181`)
applies them. The declared kind and every parameter enter `variable_schema_hash`.

| Kind | Status | Why |
| --- | --- | --- |
| `minmax` (with `clip: true`) | Compiles | bounded range kind |
| `log_scaled` (with `clip: true`) | Compiles | bounded range kind |
| `cyclical_sin_cos` | Compiles | bounded; fills both value lanes |
| `binary` | Compiles | bounded |
| `minmax` / `log_scaled` with `clip: false` | Refused at exposure | unbounded |
| `none`, `zscore`, `masked_value` | Parses but inert | unbounded, refused at exposure; normalisation has no other use |
| `one_hot` | Parses but inert | widens one value to C lanes, which the two-lane value block cannot hold |
| `rank_scaled` | Parses but inert | ranks across the batch, which under S1 is across independent worlds |

A meter's `minmax` or `log_scaled` must span exactly its bounds (a `bars` meter rule at
07b865072; *landed since* #121, a meter is an ordinary exposed variable under the exposure rules
above). `rank_scaled` is the one
kind whose meaning would change, not just become admissible, once several agents share a
world: ranking across the agents *of one world* is a well-defined social feature.

### 5.3 Pending token change (not landed)

The remediation STATUS (deleted by #125) listed one token-schema hash move as the last UAC step: the `meter` token folds into
`variable_element`, its lethal lanes are deleted, a `structure` (wall) token is added, opening
hours fold into `available_when`, and the affordance command summary is cut. None of this is in
main at 07b865072: `TokenType` still lists `meter` and has no `structure`
(`token_spec.py:136`), and the 24 `open_hour_*` lanes are live (`token_spec.py:393`). #120 moved
no hash.

*Landed since (#121, 12 Dec; 00f971ec):* the hash move landed. The `meter` token is deleted (a
meter publishes as `variable_element` rows), the `structure` token is added, opening hours are
`available_when` conjuncts, and the affordance token carries interaction type, duration and
position only, with no `open_hour_*` lanes and no command summary
(`universe/dto/token_spec.py:122, 348-353`). `token_type_schema_hash` moved once
(`de093a6e9f59924e` to `1bfd0b775e0034eb`, unchanged by #122-#125). Two parts went against or
short of a ruling: the `structure` token is one slot per blocked cell with no cap, against q30
([STRATA](STRATA.md) §7.4), and q57 (declare the Q head) did not ride along. Both, with the item
join fix of §9.2 (q53a), go in the second schema move.

> **John's rulings (12 Dec 2026):** the identity work in this lane now includes slot identity
> keyed by entity and designer-declared traits (one root mapping per family), and a twin rule per
> brain: feedforward set brains refuse twins, recurrent ones compile with a `history_only` stamp,
> and the linear, mean-pooled set brain refuses only twins whose presence varies and is stamped
> `sums_only` wherever report R1 fires (§5.1).

---

## 6. Transitions: the VFS Transition Compiler (VTC)

The name is VTC throughout; "BAC" is reserved for Brain as Code.

### 6.1 What compiles into the schedule

The universe compiler lowers each level into one `VTCTransitionSchedule`
(`vfs/transition_schedule.py:41-53`, built by `lower_transition_schedule`). Every program in
it is typed, phase-ordered and hashed.

| Program | Source declaration | Compiler (`vfs/vtc.py`) |
| --- | --- | --- |
| Action writes and occupancy claims | `actions.custom_actions[].writes` | `compile_vtc_affordance_occupancy_with_phase_graph` (:2573) |
| Opening-hours gates | `affordances[].opening_hours` | `compile_vtc_affordance_gates_with_phase_graph` (:3343) |
| Multi-tick interaction progress | `affordances[]` interaction type | `compile_vtc_interaction_progress_with_phase_graph` (:3214) |
| Passive depletion | `bars.meters[].depletion` | `compile_vtc_passive_depletions_with_phase_graph` (:3029) |
| Affordance modulation | `affordances.modulations` | `compile_vtc_modulations_with_phase_graph` (:3111) |
| Threshold cascades | `bars.cascades` | `compile_vtc_threshold_cascades_with_phase_graph` (:2886) |
| Transition rules | `rules` (level, with a pack default) | `lower_vtc_transition_rules` (:2204) |
| Bounds clamps | every bounded, engine-writable variable | `compile_vtc_bounds_clamps_with_phase_graph` (:2983) |

*Landed since (#121, 12 Dec; 00f971ec):* the opening-hours gates, passive depletion, modulation
and threshold-cascade programs are gone with `bars` and the affordance `opening_hours` and
`modulations` fields. The schedule holds four programs: action writes with occupancy claims
(`lower_vtc_affordance_occupancy`, `vfs/vtc.py:2449`), interaction progress (`:2793`), transition
rules (`lower_vtc_transition_rules`, `:2048`) and bounds clamps (`:2745`)
(`vfs/transition_schedule.py:37-45, 234-286`). Hours are an affordance's `available_when`;
depletion and cascades are rules (§6.5); a modulation is a `let` in a command list. Custom
actions may also run command lists (`config/actions_config.py:47`), `let` binds a command-list
local, every command list runs on the world clock, and each engine step and phase commits its
writes once.

The kernels for generated programs are eager PyTorch (`vfs/vtc_kernels.py`); nothing is
TorchScript. Generated programs fix their own composition and condition, so the
`NotImplementedError` branches that guard other forms (`vtc.py:1440, 1507, 1509, 1607, 1609`)
are unreachable from any pack.

Not everything that changes state is a VTC program. Movement, velocity and item actions, the
resolution of interactions (INTERACT's base cost, availability, cost gate, `requires`,
commands), and the scheduled-effects tick are engine steps at fixed points in the phase
sequence. (*Landed since #121:* there is no built-in INTERACT cost or cost gate; a price is a
`requires` conjunct and a leading command, and a movement or INTERACT cost is an authored rule.) They are described in [RUNTIME](RUNTIME.md). Rewards are not a transition: the
level's compiled drive program evaluates them after terminals.

### 6.2 The phase graph and the order of a step

`DEFAULT_TRANSITION_PHASES` (`vfs/transition_graph.py:25-39`) is closed and is exactly what
`step()` runs:

```text
 0 before_movement
 1 after_movement                          <- engine moves agents first (movement, velocity, item actions, custom-action command lists)
 2 resolve_affordance_access_and_occupancy <- engine resolves this step's interactions first
 3 after_access
 4 advance_interaction_progress
 5 after_interactions
 6 after_completions                       <- last phase that admits action writes
 7 tick
 8 after_tick
   (scheduled effects tick)
 9 after_effects
10 clamp_and_validate                      <- every bounded variable re-clamped
   then: the clock advances; global then agent expressions evaluate; terminals check;
   the drive pays; the observation publishes
```

Phases 2-6 are named sequencing slots after one interaction resolution, not separate engine
events. Each phase is a fresh snapshot: a write at a later phase reads what an earlier phase
committed; writes within one phase read that phase's entry snapshot. When one phase holds both
action writes and rules, the action writes commit first. Every phase reads the `tick` the step
began on. The graph (phases, order and `last_action_phase`) is part of `transition_graph_hash`.

An action write is admitted only at phases 0-6; a later or unknown phase is refused at compile
with the write's `file:line` (`VTCWriteRefusalError`). A rule may use any phase. A write to a
bounded variable must run at `clamp_and_validate` or earlier.

### 6.3 Write semantics

A write (`WriteSpec`, `vfs/schema.py`; the rule-write DTO is `config/rules_config.py`) names a
target by bare id, an `expression`, an optional `condition`, a `composition`, a `phase`, a
`priority`, an optional `clamp` and a label. A write fires only in rows that are live, selected
it (for an action write) and pass its condition.

The phase commit is mechanical: one snapshot feeds every expression and condition of the
phase; candidates compose into an accumulator in priority order; the accumulator commits as a
whole and becomes visible to the next phase only. Each written row of a bounded variable is
then clamped to its bounds once.

| Composition | Behaviour | Note |
| --- | --- | --- |
| `overwrite` | stores the expression value | |
| `priority_write` | stores the expression value | the later priority wins, by commit order |
| `clamp` | stores the expression value | **behaves as `overwrite`** (`vtc.py:630`) |
| `last_write_wins` | stores the expression value | **behaves as `overwrite`** (`vtc.py:630`) |
| `additive_delta` | current + value | the expression is a delta |
| `multiplicative_modifier` | current × value | |
| `min`, `max` | elementwise against current | |
| `claim_if_free` | writes the claimant only where the row is free | action writes with `source_affordance` only |
| `capacity_claim` | takes the first free slot of N | action writes only; `clamp` high declares N |

Composed results that are non-finite (or leave int64) raise before any clamp, naming the write.
Clamping is a write parameter and a variable's `bounds`, not a composition, which is why the
`clamp` composition has nothing left to do.

Compile-time checks on every action write and rule (code `VTC-WRITE-TYPE`, with `file:line`):
the expression and condition type-check against the target's declared type
(`vfs/storage_dtype.py`); their row shape fits the target's scope (`vtc.py:564-594`); a
vector or tensor target takes only a constant (`vtc.py:597-627`); `clamp` on a bool or
reference is refused; a reference write must be provably world-local. A write whose target
carries an expression is refused (`UAC-STATIC-WRITE`). The runtime keeps the same checks as
engine-defect assertions.

### 6.4 Occupancy claims

An action that declares `source_affordance` may write an `affordance`-scope variable with
`claim_if_free` or `capacity_claim` at `resolve_affordance_access_and_occupancy`; the write
lands in the acting agent's world's row of that affordance. Under S1 a world has one agent, so
claims never contend across worlds: occupancy is built and tested
(`tests/test_townlet/unit/vfs/test_occupancy_wiring.py`) but only becomes meaningful when
several agents share a world. A claim composition on any other target, or in a rule, is
refused.

An illustrative custom action with three compositions at three phases (`ambulance_cost`, a
global scalar, and `occupied_by`, an affordance-scope `agent_ref`, are names the pack would
declare; `DOCTOR` is a `default_curriculum` affordance). Not compiled in this pass.

```yaml
custom_actions:
  - name: "CALL_AMBULANCE"
    description: "Pay for emergency care and take the doctor's slot if it is free"
    source_affordance: "DOCTOR"
    writes:
      - variable_id: "occupied_by"
        expression: "agent_id"
        condition: null
        composition: "claim_if_free"
        phase: "resolve_affordance_access_and_occupancy"
        priority: 0
        clamp: null
        telemetry_label: "ambulance_claim"
      - variable_id: "money"
        expression: "-ambulance_cost"
        condition: null
        composition: "additive_delta"
        phase: "after_access"
        priority: 0
        clamp: null
        telemetry_label: "ambulance_cost"
      - variable_id: "health"
        expression: "0.25"
        condition: null
        composition: "additive_delta"
        phase: "after_interactions"
        priority: 0
        clamp: [0.0, 1.0]
        telemetry_label: "ambulance_heal"
```

Position is not a write target: an agent's position is stratum state, moved by movement
actions, not a registry variable ([STRATA](STRATA.md); README lists authored position writes
as intended).

### 6.5 Transition rules

A rule is the general declared per-tick dynamic: a `phase`, an optional rule `condition`, and
one or more writes to `global`, `agent` or `affordance` variables, a meter included. Reads are
derived from the ASTs; there is no `kind` and no `reads`. Rules may also read `acted("NAME")`,
`interacted("NAME")` and `completed("NAME")` for this step. The declaration is a level family
with a pack default; a level's own `rules` replaces the pack's whole. The field reference and
failure modes are in [rules.md](../config-schemas/rules.md).

At 07b865072 `bars` generated two meter programs, which are expressible as rules. *Landed since
(#121):* `bars` is deleted and rules are the only way to write them (the shipped survival worlds
do, in `configs/default_curriculum/rules.yaml`). Passive depletion:

```yaml
- id: "energy_base_depletion"
  phase: "tick"
  condition: null
  writes:
    - variable_id: "energy"
      expression: "-0.005"
      composition: "additive_delta"
      condition: null
      clamp: null
      effect: null
```

Threshold cascade:

```yaml
- id: "low_satiation_hits_energy"
  phase: "after_tick"
  condition: "satiation < 0.2"
  writes:
    - variable_id: "energy"
      expression: "-0.015 * ((0.2 - satiation) / 0.2)"
      composition: "additive_delta"
      condition: null
      clamp: null
      effect: null
```

A threshold relationship between two meters, as a full declaration:

```yaml
rules:
  version: "1.0"
  rules:
    - id: "low_health_hits_mood"
      phase: "after_tick"
      condition: "health < 0.2"
      writes:
        - variable_id: "mood"
          effect: null
          expression: "-0.010 * ((0.2 - health) / 0.2)"
          composition: "additive_delta"
          condition: null
          clamp: null
```

The social examples below read names no shipped pack declares. They show the shape a social
mechanic takes; under S1 the "observer" can only be the agent itself, so `was_observed` is a
variable some other mechanic must write.

*Illustrative names: `public_reputation`, `was_observed`, `chosen_action`, `STEAL` are declared by no shipped pack. Declare each in the pack's `variables` before this rule compiles (a bare upper-case name such as `STEAL` is an identifier like any other, not an action literal).*

```yaml
rules:
  version: "1.0"
  rules:
    - id: "seen_stealing_damages_reputation"
      phase: "after_effects"
      condition: "was_observed and chosen_action == STEAL"
      writes:
        - variable_id: "public_reputation"
          effect: "reputation_delta"
          expression: "-0.15"
          composition: "additive_delta"
          condition: null
          clamp: [0.0, 1.0]
```

*Illustrative names: `public_reputation`, `chosen_action`, `CALL_AMBULANCE` are declared by no shipped pack. Declare each in the pack's `variables` before this rule compiles (a bare upper-case name such as `CALL_AMBULANCE` is an identifier like any other, not an action literal).*

```yaml
rules:
  version: "1.0"
  rules:
    - id: "ambulance_abuse_social_penalty"
      phase: "after_effects"
      condition: "chosen_action == CALL_AMBULANCE and health >= 0.7 and mood >= 0.8"
      writes:
        - variable_id: "public_reputation"
          effect: "reputation_delta"
          expression: "-0.10"
          composition: "additive_delta"
          condition: null
          clamp: [0.0, 1.0]
```

*Illustrative names: `public_reputation`, `was_observed`, `chosen_action`, `HELP` are declared by no shipped pack. Declare each in the pack's `variables` before this rule compiles (a bare upper-case name such as `HELP` is an identifier like any other, not an action literal).*

```yaml
rules:
  version: "1.0"
  rules:
    - id: "observed_help_raises_reputation"
      phase: "after_effects"
      condition: "chosen_action == HELP"
      writes:
        - variable_id: "public_reputation"
          effect: "reputation_delta"
          condition: "was_observed"
          expression: "0.05"
          composition: "additive_delta"
          clamp: [0.0, 1.0]
```

*Illustrative names: `public_reputation`, `was_observed` are declared by no shipped pack. Declare each in the pack's `variables` before this rule compiles.*

```yaml
rules:
  version: "1.0"
  rules:
    - id: "public_help_increases_reputation"
      phase: "after_effects"
      condition: "was_observed"
      writes:
        - variable_id: "public_reputation"
          effect: "reputation_delta"
          expression: "0.05"
          composition: "additive_delta"
          condition: null
          clamp: [0.0, 1.0]
```

These seven rule examples are compiled and stepped in a scratch copy of `default_curriculum`
by `tests/test_townlet/unit/config/test_vfs_doc_transition_rule_examples.py`, which reads this
file's `yaml` blocks; keep them valid, and keep the `*Illustrative names:*` line directly above
any rule block that reads `public_reputation` (`tests/.../test_verify_r12_repairs.py:642-651`).
Write target-design syntax in `text` blocks so that test does not pick it up.

The `effect` label (`reputation_delta` above) is free text that only feeds the derived
telemetry label; nothing emits it (§1).

**Modulation is narrower than a rule.** The `modulations` list of the affordances declaration
generates `multiplicative_modifier` writes with no condition; a conditioned or differently
composed modulation cannot be authored.

---

## 7. Expressions

One closed, typed expression language serves every consumer: variable expressions, action
writes, rules, effect and interaction commands, item spawn predicates, terminals and drive
terms. It is parsed, type-checked and shape-proved at compile, resolves every reference
through one resolver (`vfs/namespace.py`: a variable is its bare id, the bound item's state is
`item.<x>`, the clock is `tick`), and marks out-of-domain values per row so that `where` and
`and`/`or` can select them away; a marked value used in a live world raises a located domain
error (#91). The language reference, including the generated function inventory, is
[expressions.md](../config-schemas/expressions.md).

There is no `eval`, no imports, no attribute access and no user-defined function. That is
deliberate: a designer never writes Python, so anything a designer needs has to be a
registered primitive.

Gaps in the primitive set that the kit needs:

- **No reduction over agents or instances.** Every function is per row: "a function may index
  or reduce elements only within one frame lane; it never indexes or reduces the world axis"
  (`world/expression/functions.py:14-15`). variables.md states the absence of cross-world
  quantities as a contract under S1, because a batch-wide mean would leak one world into
  another. Reductions over the agents *of one world* are a different thing and need §9 first;
  see §10 and #117 (`sum_agents`). *Landed since (#123, 13 Dec), against q27:* six unfiltered
  agent reductions (`sum_agents`, `min_agents`, `max_agents`, `mean_agents`, `any_agents`,
  `all_agents`), admitted only in global expression variables and in rules with a global or
  affordance target. Under S1 each equals its argument bit for bit (`_agent_rows`,
  `world/expression/functions.py:1582-1589`). *Not built yet:* the ruled `*_over` family (§10).
- **No inventory predicates.** `has_item` and `count_items` are not in the registry; an
  expression cannot read what an agent carries (`expressions.md:1229`). With §9 they become
  filtered reductions over an item group (§10).
- **`time_in_window` assumes a 24-tick day** (`functions.py:1290`). *Landed since (#121):* it is
  `time_in_window(time, start, end, period)` with an explicit period
  (`world/expression/functions.py:2408-2420` at 00f971ec), against q32. *Not built yet:* the
  period read from the level's `day_length` ([STRATA](STRATA.md) §9).
- **`simplex_noise` is an alias of `perlin_noise`** (`functions.py:2133-2137`; still so at
  00f971ec, `functions.py:1316-1323`).

---

## 8. Identity, provenance and resume

Changing what exists, who can see it, how it is normalised, or how it changes, makes a
different experimental object even with identical weights. VFS identity is hashed at compile
(`universe/compiler.py:566-573`):

| Hash | Covers | Computed by |
| --- | --- | --- |
| `variable_schema_hash` | every registry variable's full declaration (type, scope, shape, lifetime, semantic type, initialiser, bounds, policy, normalisation) and every item-profile variable, in separate namespaces | `compute_variable_schema_hash` (`vfs/schema_hashes.py:19-24`) |
| `expression_schema_hash` | the global and agent expression dependency graphs, independent of evaluation order | `compute_expression_schema_hash` (:27-37) |
| `action_schema_hash` | action ids, enabled masks, checked writes and custom legality, in action-id order | `compute_action_schema_hash` (:40-55) |
| `transition_graph_hash` | the whole lowered transition schedule, phase graph included | `identity(transition_schedule)` (`compiler.py:566`) |
| `observation_schema_hash` | the TokenSpec | `universe/token_hashes.py:115` |
| `token_type_schema_hash` | token payload schemas and vocabularies (the token-network transfer contract) | `token_hashes.py:64` |
| `layout_hash` | capacities, slot bindings and compact layout (the flat-network contract) | `token_hashes.py:95` |
| `vfs_hash` | the five terms variable, observation, action, transition graph, expression | `compute_vfs_hash` (`schema_hashes.py:58-66`) |

Checkpoint resume and live serving both go through `assert_checkpoint_identity`
(`training/checkpoint_utils.py:598-632`): format version, brain lineage, `vfs_hash`,
dimensions, the per-family pack hashes and `primary_level` (*landed since* #124: the level is
stamped as `level_name`, checkpoint format 35, and the gate is
`assert_checkpoint_identity(checkpoint, universe, level_name)` at
`training/checkpoint_utils.py:618` on 00f971ec). Every mismatch raises; there is no
override. If any VFS component changes, the run is a fork, not a continuation. `persistent`
variables are saved in the checkpoint and restored on resume; tick and episode state is not
(a resume starts a fresh episode).

The compiled artifact schema is `COMPILED_SCHEMA_VERSION = "1.93"` at 00f971ec
(`universe/compiled.py:257`; it was "1.85" at 07b865072, and #121, #123 and #124 moved it);
an artifact at any other version is refused and must be recompiled.

---

## 9. Variable groups and instancing *(target, not built)*

John's definition of an agent: not "an embodied unit at a location with HP" but **"a coherent
group of variables that can be instanced"**. The working definition he accepted is
**agent = an instanced variable group + a bound brain + an action set**; an item (or
affordance) is a variable group without a brain. Brain binding, scoping and pairings are in
[AGENTS](AGENTS.md). This section is what VFS has to provide underneath.

### 9.1 What exists that points this way

| Today | What it already is | What it lacks |
| --- | --- | --- |
| `agent` scope | an implicit group: every `agent` variable, one instance per world | a name, more than one instance per world, more than one such group |
| `item` scope with `item_profiles` | named groups, instanced into a fixed-capacity arena at spawn, destroyed at use | expressions, vectors, non-episode lifetimes; reductions over instances; a brain |
| `affordance` scope | one group, instanced once per declared affordance, per-instance initial values | instances created at run time |

The item arena is the proof of concept: declared group, fixed per-world capacity (which keeps
the token ABI fixed), qualified reads, policy per profile variable.

### 9.2 Proposed shape

> **Proposal (not decided):** replace the fixed `agent` / `item` scopes with **declared
> variable groups**. A group has a name, a member roster (ordinary variable declarations), a
> per-world instance capacity, and a lifecycle (instances present at reset, or spawned and
> removed by declared commands). `global` stays as the world's own group with exactly one
> instance. An agent kind is a group that [AGENTS](AGENTS.md) binds to a brain and an action
> set; an item type is a group with no brain; today's `agent` and `item` scopes become two
> built-in-looking groups that are just declarations.

A sketch, in `text` because none of it parses today:

```text
variables:
  groups:
    - name: villager                      # an agent kind once AGENTS.md binds a brain to it
      capacity_per_world: 8               # fixed at compile: keeps the token ABI fixed
      present_at_reset: 8                 # explicit, no default
      members:
        - {id: health,    type: scalar, bounds: [0.0, 1.0], ...every field, as today...}
        - {id: money,     type: scalar, bounds: [0.0, 100.0], ...}
        - {id: tiredness, type: scalar, bounds: [0.0, 1.0], ...}
        - {id: alive,     type: bool, expression: "health > 0.0", ...}   # an authored predicate
    - name: bread                         # an item type: a group with no brain
      capacity_per_world: 20
      present_at_reset: 0
      members:
        - {id: freshness, type: scalar, bounds: [0.0, 1.0], ...}
        - {id: owner,     type: villager_ref, ...}                         # a typed reference
```

Storage would generalise the item arena: `[num_worlds, capacity, *payload]` per group, plus an
engine presence mask per instance. Presence ("this slot holds an instance") is an engine fact,
like a token's presence flag. Being alive is not: "living" is whatever predicate the designer
declares (`alive` above), and nothing in the engine reads it unless a terminal, a reduction or
a rule names it.

What changes elsewhere:

- **Scope becomes group.** `scope: agent` reads as "a member of the agent kind of this world";
  a pack with two agent kinds names which. References become typed by group (`villager_ref`).
- **Expressions gain a "this instance" context.** A member expression or rule write runs once
  per instance of its group, as an `agent` expression runs once per agent row today.
- **Tokens.** Each group with exposed members publishes per-instance rows, as items do. Other
  agents' exposed state cannot publish *in* the `agent` token row as built: that payload holds
  position and egocentric lanes only (`universe/dto/token_spec.py:429`), and exposed values
  publish as `variable_element` rows (§5.1). **Note (triage of the Gemini review, 11 Dec 2026):** dynamic tokens (`agent`, `item`) carry
  no id of their own, and `slot_identity: learned` embeds static slots only
  (`agent/networks.py:119-130`), so a set encoder cannot tell which `variable_element` row belongs
  to which other agent. Items already have this gap: an item token's `owner_slot` is its
  carrier's slot (`environment/token_publishers.py:701-706`), while the item's state rows name the
  item slot in their descriptor. A join key (an entity-slot coordinate on both kinds of row, or
  the owner's position on the state rows) belongs in the pending hash move (UAC.md §9), so the
  token schema moves once. A group name must not enter the scope one-hot either, or the
  descriptor width would vary by pack and break cross-pack transfer.
  **Update (John's ruling, 12 Dec 2026):** learned slot identity is re-keyed by entity (§5.1), so
  "static slots only" describes main today, not the target. Whether that key also joins an agent's
  or item's state rows to its own token is still to be confirmed.
  **John's ruling (12 Dec 2026, from his local session's v3 design), which settles G-1 for
  today's lane:**
  - **Items:** an item token carries no profile, so item instances are interchangeable to the
    brain, even across profiles. A profile reaches the brain only through its exposed variable
    rows, which are keyed by profile and variable and shared by every owner slot. The join back
    to the item goes through the `owner_slot` number already in the row, not through the
    identity key. Those rows are spelled `profile:id`. Keying by (profile, variable) changes v2,
    which keyed `profile.id[k]` per owner slot: instances of one profile are interchangeable, the
    owner slot is already in the payload, and a target pack with a different item capacity
    carries the whole table instead of the first `min(k)` rows. Item traits stay out for now.
  - **Agents:** no key now, because every world holds exactly one agent. The lane must not build any of these four, so that several agents per world
    can add a key later (v3 §2.4):
    1. a per-slot embedding for any dynamic type. It would have to be torn out when agents
       arrive: whether two agents are interchangeable or play declared roles is that design's
       question.
    2. a key that contains a slot index (owner slot, agent slot). `IdentityKey` has none.
    3. `presence_varies` or the table builder branching on the names `item` or `effect`. Both
       read `TOKEN_TYPE_FILLER_KIND`, so `agent` falls in with no edit.
    4. an assumption that an agent-scope variable has one owner. Today's key for it has
       `owner_kind: none`; another agent's rows would later take `owner_kind: agent`, which is
       why the field is a vocabulary and not a boolean.

  **Defect in the item join, and its ruling (q53a, 13 Dec 2026, option a).** v3 §2.4 says an
  item's `variable_element` rows carry the same `owner_slot` number the `item` token carries. In
  code they do not. The item token's `owner_slot` is the holder's inventory slot, -1 on the
  ground (`environment/token_publishers.py:322`, filled at `environment/vectorized_env.py:1183-1190`
  on 00f971ec), while the rows' `owner_slot` is the item's own slot
  (`universe/dto/token_spec.py:387, 1185-1188`). So a set brain cannot join a ground item's rows
  to its token, and no test covers the join. John ruled that the item token gets its own slot
  field beside the holder's slot, so both facts are kept and the join is explicit. *Not built
  yet:* the field lands with the second schema move (lane 2). The four must-not-build items above
  are all respected at 00f971ec, and rows are keyed `profile:var` as ruled.
- **S1 must go first.** Several instances of an agent group in one world is exactly
  "agents per world", which README lists as intended and the S1 ruling excludes today (recorded
  in the remediation STATUS, which #125 deleted; now `CONTRIBUTING.md:120-123`).
  [AGENTS](AGENTS.md) sets out that path; VFS's part is the world axis no longer equalling the
  agent axis (`vfs/registry.py:188`).

> **Open question for John:** is instance capacity fixed per world at compile (as items are
> now, which keeps the token layout and checkpoint shapes fixed), or do you want instances
> created at run time beyond a declared cap (README's "variables created at run time")?

> **John's ruling (12 Dec 2026, [OBVIOUS] default accepted, CHANGES.md q6):** Instance capacity is a maximum fixed at compile; nothing is created at run time past it.

> **Open question for John:** should items and affordances become groups in the same
> declaration as agents (one mechanism, a brain or no brain), or stay as separate families with
> their own scopes?

> **John's ruling (12 Dec 2026, [OBVIOUS] default accepted, CHANGES.md q5):** One group mechanism for agents, items and affordances.

> **Open question for John:** when an agent instance is removed mid-episode (it "dies" by a
> declared rule), is its brain's episode over for that instance only, with the world running
> on? That is a terminal-per-instance question for [EXPERIMENTS](EXPERIMENTS.md) and
> [AGENTS](AGENTS.md), but it fixes what presence means in VFS.

> **John's ruling (12 Dec 2026, CHANGES.md q7):** What happens to an agent instance that finishes mid-episode is a required setting per agent group, with no default. The first option built is "leaves": presence goes false until the episode ends, and capacity stays fixed. Staying brainless and waiting stay on the list as later options.

> **John's ruling (11 Dec 2026):** "object and object array = primitive". An instance of a group
> is an object; a bounded collection of objects held as state is an object array. Using an object
> array as an inventory (pick up, drop, weight, stacks) is "value add" for the template layer, not
> VFS (`PRIMITIVES.md`). The `owner: villager_ref` sketch above is one way to hold the relation;
> an object-array member on the holder is the other, and `PRIMITIVES.md` §3 asks John which.

### 9.3 Relations between instances

The deleted `pair` scope tried to hold relations ("I trust Alice but fear Bob", "I owe rent to
the landlord") before there was more than one agent. With groups, a relation is better modelled
without a new scope:

> **Proposal (not decided):** a relation is itself a group whose members include two typed
> references (`from: villager_ref`, `to: villager_ref`) and its state (`trust`, `obligation`).
> Capacity bounds the number of relations, rules create and update them, and reductions (§10)
> read them ("mean trust towards me"). This reuses instancing, references, reductions and token
> publication instead of adding dense N×N storage.

---

## 10. Reductions across instances, with filters *(target, not built)*

John's group-fitness example is "the average health of every living agent in the box". That
needs a reduction across instances of a group, with a filter that is itself authored. Issue #117
asks for `sum_agents`; this section generalises it. (*Landed since:* #123 built the narrow form
against q27; see the note after the q27 ruling below.)

### 10.1 Two different reductions

There are two quantities that both get called "group fitness". They must stay separate:

| | In-world reduction | Experiment measure |
| --- | --- | --- |
| Reduces over | the instances of a group **in one world** | worlds, episodes or runs of an experiment |
| Visible to agents | yes, if a variable exposes it; it can drive rules, rewards and terminals | never: it is read outside the simulation |
| Lives in | VFS expressions (this section) | [EXPERIMENTS](EXPERIMENTS.md) measures |
| Leakage rule | must not cross worlds (variables.md's S1 non-goal stays) | may cross worlds by design |
| Needs | §9 (several instances per world) | nothing new in VFS; reads recorded variables |

Under S1, "every living agent in the box" has one member per box, so an in-world mean is just
that agent's health; the batch-wide mean is an experiment measure, and it must not leak into an
agent's observation or reward. Selection for an evolutionary loop (a proposal in
[EXPERIMENTS](EXPERIMENTS.md)) reads the measure, not an expression.

### 10.2 Proposed primitive

> **Proposal (not decided):** a family of reductions over a group's instances in the current
> world, with a filter that is a bool expression in the instance's context and an explicit
> value for the empty set (no hidden default).

```text
mean_over(villager, health, where: alive, empty: 0.0)        # average health of every living villager
count_over(villager, where: alive)                            # empty is 0 by definition
sum_over(villager, money, where: alive and tiredness < 0.5, empty: 0.0)
max_over(bread, freshness, where: owner == self, empty: 0.0)  # an inventory predicate is a reduction
count_over(bread, where: owner == self) > 0                   # has_item, without a special function
```

Rules for it:

- `where:` runs in each candidate instance's context; `self` names the instance doing the
  reading (when there is one), so "the others" is `where: villager != self`.
- `empty:` is required for every reduction whose empty value is not defined by arithmetic
  (`mean`, `min`, `max`), because a silent 0 is a hidden default.
- Allowed in global expressions, group member expressions, rule writes and conditions,
  terminals and drive terms. A reduction never crosses worlds.
- Its result is a scalar per world (from a global context) or per instance (from a member
  context); the shape checker proves which, as it does for every function today.
- Absent instances (presence false) are never candidates; the filter decides the rest.

> **Open question for John:** should `#117`'s `sum_agents` land first as the narrow built-in
> (sum over the agents of one world, no filter), or wait for the general `*_over` family with
> `where:` and `empty:`?

> **John's ruling (12 Dec 2026, CHANGES.md q27):** The general filtered reductions (`*_over` with `where:` and `empty:`, e.g. `mean_over(villager, health, where: alive, empty: 0.0)`) come first; #117's narrow `sum_agents` is not built separately.

*Not built yet: main 00f971ec has `sum_agents` & family (landed 13 Dec, #123, against q27); they
are to be replaced by filtered `*_over` reductions.* The six functions (`sum_agents`,
`min_agents`, `max_agents`, `mean_agents`, `any_agents`, `all_agents`) take one agent-shaped
argument, with no group, no `where:` and no `empty:`; the roster is the world's agents, one under
S1 (`world/expression/functions.py:1582-1638, 2091-2151`). They are admitted only in global
expression variables and in rules with a global or affordance target, a global containing one is
always stored, and a reduction over an agent expression variable is refused. The ruling stands
(13 Dec): lane 3 replaces them with `*_over(group, var, where:, empty:)` as proposed above.

---

## 11. Access control with several agents and brains *(target, not built)*

Today's two actors are enough for one agent per world. Once several agents (of one or more
kinds) share a world, and several brains drive them (a brain scoped to all, half, one or a
random set of the agents, or to pairings the user nominates; see [AGENTS](AGENTS.md)), "who can
read whose variables" has to be stated per variable, and the answer has to be in the
declaration, not in engine code.

### 11.1 What has to be distinguishable

| Observer | Example question |
| --- | --- |
| the engine | everything; writes physics |
| this instance (self) | can I see my own `money`? |
| other instances of my group | can I see another villager's `money`? its `public_reputation`? |
| instances of another group | can a villager see a wolf's `hunger`? |
| a brain | can a brain read state of agents it does not drive (for example a centralised critic at training time)? |
| an observer at a distance | can I see another agent's `health` only when it is within vision range? |

### 11.2 Proposed shape

> **Proposal (not decided):** keep the engine as the only *writer* and widen only the *reader*
> and *exposure* vocabulary, relative to the observing instance:
>
> - `readable_by` / `exposed_to` take `engine`, `self`, `others` (other instances of the same
>   group) and `group:<name>` (instances of another group); `agent` becomes a spelling of
>   `self`.
> - Exposure to `others` publishes the value for the other instance, joined to its `agent`
>   token row by the key that §9.2 calls for (the `agent` payload has no value lanes today), under
>   the stratum's visibility rule, so "visible only within range" is the existing partial-vision
>   mechanism, not a new one.
> - A **brain** sees exactly what its agents observe, one observation per agent. Any read
>   beyond that (a centralised critic, a team-level value function) is a declared brain
>   privilege in [BAC](BAC.md), never an implicit one.
> - Writes to another instance's variables go only through declared mechanics that name the
>   target (a rule or command whose write target is a typed reference such as
>   `target: villager_ref`); a policy never writes, and there is no `writable_by: [agent]`.

> **Open question for John:** does a brain ever get privileged reads beyond its agents'
> observations (centralised training, a shared team critic), or is "a brain sees only through
> its agents" a fixed rule?

> **John's ruling (12 Dec 2026, CHANGES.md q64; he accepted the lean):** Privileged reads are allowed for training only, declared per brain, never when acting; not needed while cooperation uses a shared team reward (q40), so they come with a learner beyond DQN.

> **Open question for John:** do competing brains get an access boundary of their own (brain A
> may not observe brain B's agents' private state even when the variable policy would allow
> it), or is access purely per variable and per observer instance?

> **John's ruling (12 Dec 2026, CHANGES.md q65; he accepted the lean):** Competing brains get no access boundary of their own: access stays per variable and per observer instance, and brains act only through agents.

> **Open question for John:** is a richer actor set in scope before agents-per-world exists?
> Under S1 every new reader would be unobservable, so this pass treats it as design only.

> **John's ruling (12 Dec 2026, CHANGES.md q66; he accepted the lean):** A richer actor set is built with step B (several agents per world), not before.

---

## 12. Known gaps and open questions

Gaps, collected (each is in the status table with evidence):

- S1: one agent per world; no instancing, no relations, no reductions over agents.
- Access: two actors; agent-readable-unexposed has no reader; engine cost paths write around
  `writable_by`.
- Parse-but-inert surface: five normalisation kinds; `clamp` and `last_write_wins`
  compositions; `telemetry_label` and the rule `effect` label; unreachable
  `NotImplementedError` branches. (Outside VFS but the same kind of surface: effects'
  `for_each … as:` and item `tags`; see [RUNTIME](RUNTIME.md).)
- Meter-era assumptions: costs name only meters; thresholds capped at 1.0 but compared raw.
- Exposure cannot vary by level.
- Expressions: no reductions, no inventory predicates, 24-tick `time_in_window`,
  `simplex_noise` aliasing `perlin_noise`.
- The token hash move (§5.3) has not landed.
- No shipped pack declares `rules`, effects or items in a default-pack level, so the
  bitwise-equal traces that gate landings say little about this machinery.

*Landed since (#121-#125; 00f971ec),* the list above reads:

- S1 is unchanged: one agent per world; no instancing, no relations; the only reductions over
  agents are the unfiltered `*_agents` functions, landed against q27 and to be replaced (§10).
- Access: two actors; agent-readable-unexposed has no reader. The cost paths are gone with
  costs, so every engine write of a registry variable is checked (§4.3, q24).
- Parse-but-inert surface: unchanged, except that `for_each … as:` is deleted and
  `for_each: active_effects` refused (#125); item `tags` and budget 0 remain (q25, lane 2).
- Meter-era assumptions: gone with `bars` and `costs` (§3.2).
- Exposure per experiment is built as ruled (q29, §4.4).
- Expressions: `time_in_window` takes an explicit period, against q32; no inventory predicates;
  `simplex_noise` still aliases `perlin_noise`.
- The token hash move landed (§5.3), with the `structure` token against q30; the item join
  field (q53a) and q57 wait for the second schema move.
- `default_curriculum` declares `rules` (the survival dynamics), but its `effects` and `items`
  are empty (`effect_definitions: []`, `item_types: []`), so the same-seed captures that gate
  landings still say little about effects and items.

Open questions for John that belong to VFS (others are inline in §4.4, §9, §10, §11):

> **Open question for John:** should a variable's `writable_by` bind the engine's own
> dynamics (movement costs, affordance costs, bars rates and cascades, effects)? Today authored
> writes and the VTC commit are checked, the cost paths are not, and a meter declared
> `writable_by: []` would drain from costs but silently not from its own depletion (§4.3).
> Either enforce it everywhere, or refuse `writable_by: []` on anything a `bars` or `costs`
> entry names.

> **John's ruling (12 Dec 2026, [OBVIOUS] default accepted, CHANGES.md q24):** `writable_by` binds the engine's own dynamics (costs, rates, cascades, effects) as well as agents.

*Built at 00f971ec (#121):* with costs, rates and cascades authored as rules and commands, every
such write goes through the `writable_by` check (§4.3); only `engine` can be a writer until q66.

> **Open question for John:** build out or cut the surface that parses but can never run? The
> candidates are the five normalisation kinds (`none`, `zscore`, `one_hot`, `rank_scaled`,
> `masked_value`), the `clamp` and `last_write_wins` compositions, and the `telemetry_label` /
> `effect` labels. `rank_scaled` is the one with a real future (ranking among the agents of
> one world, after §9); the labels are worth keeping only if rule-firing telemetry is planned.

> **John's ruling (12 Dec 2026, [OBVIOUS] default accepted, CHANGES.md q25):** Surface that parses but never runs is refused at compile or cut.

*Partly built at 00f971ec:* #125 cut `for_each … as:`; the normalisation kinds, `clamp`,
`last_write_wins` and the labels remain (lane 2).

> **Open question for John:** should cascade and modulation thresholds be fractions of the
> source's bounds (as `fraction(x)` reads a bounded variable) or raw values? Today they are
> capped at 1.0 and compared raw, which is right only for `[0, 1]` meters. Related: should
> costs be able to name any bounded variable, not only meters?

> **John's ruling (12 Dec 2026, [OBVIOUS] default accepted, CHANGES.md q26):** Thresholds are raw values, and costs may name any bounded variable.

*Built at 00f971ec (#121):* a threshold is a raw comparison in a rule's condition, and a price is
a `requires` conjunct plus a command on any bounded variable (§3.2).

---

## 13. Where things live

| Concern | Code | Authoring contract |
| --- | --- | --- |
| Declaration DTO and validation | `config/variables_config.py`, `vfs/access_policy.py`, `vfs/schema.py` | [variables.md](../config-schemas/variables.md) |
| Variable compile and item spawn predicates | `universe/compilers/vfs.py` | |
| Expression check and shape proof | `universe/compilers/expressions.py`, `world/expression/` | [expressions.md](../config-schemas/expressions.md) |
| Reference resolution | `vfs/namespace.py`, `world/expression/references.py` | variables.md "One spelling per reference" |
| Store and access checks | `vfs/registry.py` | |
| Derived variables | `vfs/profiles.py`, `vfs/evaluator.py`, `vfs/history.py`, `vfs/random_draws.py` | |
| Transition compile and run | `vfs/vtc.py`, `vfs/vtc_kernels.py`, `vfs/transition_graph.py`, `vfs/transition_schedule.py` | [rules.md](../config-schemas/rules.md), [terminals.md](../config-schemas/terminals.md) (`bars.md` went with the family, #121) |
| Static write authorisation | `universe/validation/static_access.py` | |
| Token spec and publishers | `universe/dto/token_spec.py`, `universe/token_hashes.py`, `environment/token_publishers.py`, `environment/observation_encoder.py` | |
| Identity | `vfs/schema_hashes.py`, `universe/compiler.py`, `training/checkpoint_utils.py` | |
| Where the engine calls VFS | `environment/vectorized_env.py` (`_run_vtc_transition_phases`, `_commit_vtc_transition_state`, `_evaluate_vfs_profiles`) | [RUNTIME](RUNTIME.md) |

Reference configs: `configs/default_curriculum/variables.yaml` (meters and the `day_phase`
clock), `configs/static_epistemic_access/variables.yaml` (hidden state beside exposed state),
`configs/test/token_set_smoke/variables.yaml` (a `tensor2d` exposed as `variable_element`
tokens), `configs/test/items_smoke/variables.yaml` (item profiles),
`configs/aspatial_test/` (a world with no space).
