# Townlet Variable & Feature System (VFS) — Updated Design and Integration Specification

> **Current authoring and access boundary — 1 October 2026:** the canonical
> [variables declaration](../config-schemas/variables.md) replaces every historical
> environment-variable, VFS-profile and static-overlay authoring example below.
> Type, lifetime, initialization and exposure are explicit in one roster; all variables
> enter common resolution. Internal compiled profiles remain execution products.
> Typed token binding scope selects storage. PRD-0004 adds required finite static role
> policies, checked ordinary/item access, authorized batched publication and attempted-write
> provenance. `VariableRegistry` is the sole runtime registry; the unchecked
> `ScopedVariableRegistry` has been deleted. Read the current schema for explicit actors,
> immutable literal/reset semantics, qualified item identity and artifact schema 1.29.
> Access policies are static. They do not propagate permissions based on ownership,
> proximity or changing world state.
> The dated architecture and audit caveats below are historical where they describe those
> removed authoring languages; they do not supply alternative supported payloads.
> A meter is an ordinary variable: a bounded `agent` scalar in the `variables` declaration,
> read and written by its bare id (`bars` keeps only its rates, cascades and lethal flags).
> The `bar.<m>` spelling named in the dated notes below is refused at compile.

**Document Type**: Design Specification + Integration Specification  
**Status**: Phase 1 Complete; observation path fully VFS-driven in production (shadow migration finished, old path deleted); VTC partially unified (Phase 2.x)  
**Version**: 1.1 Draft  
**Last Updated**: 31 October 2026 (one-spelling sweep: §0, §3.1, §3.2 drop the deleted
`ActionConfig.reads`; §4.2 and §20.8 recast `FeatureDef` as an expression variable; §10.2,
§11.6, §12.3, §13.3, §14.3 examples rewritten to the shipped grammar (`bar.<m>` for meters,
real phase names, every required field, no `reads:`/`kind:`) and checked against the DTOs and
the VTC compilers and by compiling them in a copy of `default_curriculum`; §12.3's temporal
gate recast as an expression variable and its interaction-progress example removed as not
authorable; §14.4 and §21.1 item 8 corrected
(the modulation seam is unreachable from the affordances `modulations` surface); §16.3 rule
masking is per world; §21.1 items 1 and 5 and §24.5 drop the deleted social-residue and
relational-scope wording); 25 August 2026, pass 3 (convergence check: pass-2 corrections re-derived from source — 4 confirmed, 1
sharpened; §7.2 `check_access` is dead in `src/`; §11.4 gains per-phase coverage and the phase-name compile gate the
examples in §10.2/§12.3/§13.3/§14.3 fail; §6.2 load-time item-scope gate; §20.9 item-profile DTO fields; §21.1 item 2
discharged; §4.3 field-UUID role restored from the archive); 25 August 2026, pass 2 (adversarial
re-audit of the pass-1 sweep against `src/townlet/` at HEAD — every pass-1
correction and caveat line reference independently re-derived; §6.2 item-scope mechanism corrected, §9.3 normalization citation
corrected, §7.2 `ScopedVariableRegistry` access-model caveat added, §11.4 phase list marked shipped; lint sweep); 25 August 2026,
pass 1 (re-verified against `src/townlet/` at HEAD after token-obs unit 3 / Task 5 landed: §5.1, §6, §6.2, §6.3, §7.2, §7.4, §9.3,
§12.4, §14.4, §16.3, §18.2, §18.4, §20.9, §21.1, §23 — `set_engine_value` now enforces declared shapes, write-backs raise on
unknown ids, relational-scope exposure refuses at compile, affordance extents joined the preflight; archived-doc path sweep after
the 2026-08-24 docs recut; 22 August 2026: §14.3, §16.3, §16.4, §17 Phase 3+, §20.7, §21.1: social-residue authoring surface
shipped as `transition_rules.yaml` with a no-defaults DTO, examples corrected to the shipped grammar and pinned by
`tests/test_townlet/unit/config/test_vfs_doc_transition_rule_examples.py` (renamed at the 2026-10-31 S8 re-cut: family `transition_rules`, `reads`/`kind` deleted), hamlet-84cf93a1b9; §14.3, §16.3, §16.4: write-level
`target` removed, hamlet-175bff4ed5; 21 August 2026 source audit against `src/townlet/`: status header, §4.3, §5.1, §6.3, §7.4,
§8.1, §8.4, §11.1, §11.4, §13.2, §16.3, §17, §19, §21.1, §23, §24.2; 16 August 2026: §4.1, §4.3, §8.4 semantic-type vocabulary; body otherwise 15 May 2026)
**Original VFS Guide Date**: 7 November 2025  
**Audience**: Engineers integrating VFS into Townlet environments; SDA/Brain-as-Code engineers; curriculum designers; researchers building social, temporal, and multi-agent environments

---

## 0. Executive summary

The Variable & Feature System (VFS) is the formal state, feature, observation, and transition-interface layer for Townlet. It turns the environment from a mostly hardcoded vectorised reinforcement-learning world into a declarative, typed, auditable substrate for software-defined agents.

In its current Phase 1 form, VFS provides:

1. **Schema definitions** for variables and compiled token exposure.
2. **One required pack-scope canonical variable declaration** with explicit state/exposure semantics.
3. **Internal compiled global, agent and item profiles**, produced from that same declaration roster.
4. **A runtime variable registry** that stores state tensors and enforces read/write access control.
5. **TokenSpec compilation** that binds agent-facing token slots from declarative exposures.
6. **Action writes** through declared `writes` (`WriteSpec` entries); what an action reads is
   derived from its write expressions (the authored `reads` list was deleted 2026-10-31).
7. **Token schema/layout regression tests** that protect checkpoint compatibility.
8. **Integration tests** proving that the schema → registry → token pipeline works end to end.

The Phase 2 goal is a general **VFS Transition Compiler (VTC)**. Actions are only one part of the world transition. To fully realise Universe as Code, the compiler should eventually execute action effects, passive decay, cascades, temporal rules, interaction progress, occupancy, reward components, terminal checks, and telemetry side effects through one typed, declarative, hashable transition graph.

The strategic role of VFS is:

```text
Universe as Code
    declares world rules, affordances, cascades, terminal conditions, values, and scenario packs

VFS
    declares typed state, features, scopes, visibility, observation contracts, and write permissions

VFS Transition Compiler
    executes declared relationships between variables over time as efficient batched tensor operations

Brain as Code
    declares the agent cognition that consumes VFS observations and chooses actions
```

In one sentence:

> VFS is the formal ABI for software-defined society: it says what exists, who can see it, who can change it, how it is exposed to agents, and how world rules compile into tensor-safe transitions.

---

## 1. Design intent

### 1.1 Why VFS exists

Townlet’s earlier runtime had hardcoded assumptions about:

- which meters exist,
- the order of those meters in tensors,
- how observations are concatenated,
- which world variables an agent can see,
- how actions read and update state,
- and where dimension compatibility is enforced.

That worked for early Hamlet curriculum levels, but it becomes brittle once Townlet expands into:

- partial observability,
- temporal mechanics,
- multi-tick actions,
- multi-zone spatial hierarchy,
- multi-agent competition,
- theory-of-mind modelling,
- emergent communication,
- role-specific visibility,
- relationship graphs,
- dynamic needs,
- and social residue effects such as trust, obligation, reputation, shame, and norm enforcement.

VFS addresses this by making the state interface explicit.

The old model was:

```text
hardcoded tensors + hardcoded observations + imperative update logic
```

The VFS model is:

```text
declarative variables + scoped registry + declarative exposures + declared dependencies + compiled transitions
```

### 1.2 Core design principles

VFS inherits and extends the two main Universe-as-Code principles:

1. **Physics are data.** The engine enforces rules; configuration specifies them.
2. **Values are data.** Rewards, terminal conditions, moral framing, and compliance policies are explicit, diffable, and auditable.

VFS adds several additional principles:

3. **State is typed.** Variables have declared type, shape, scope, access rules, and observation semantics.
4. **Visibility is modelled.** Read access is not only an anti-cheat mechanism; it represents epistemic access, partial observability, privacy, role privilege, self-knowledge, and social inference.
5. **Observation layout is an ABI.** Observation dimensions are generated and regression-tested rather than hand-counted.
6. **Relationships are first-class.** Cascades, temporal gates, affordance effects, occupancy, and social effects should be expressible as typed relationships between variables.
7. **Compiled transitions are hashable.** The compiled transition graph should be part of run provenance, just like the cognitive graph in Brain as Code.
8. **Agents learn over affordances, not hidden Python.** A trained policy should experience a consistent, inspectable relationship between internal pressures, available actions, world constraints, and future consequences.

---

## 2. System context

### 2.1 Relationship to Universe as Code

Universe as Code defines the simulated world as configuration rather than imperative logic. It already treats meters, cascades, affordances, temporal rules, terminal conditions, and reward shaping as world data rather than hardcoded gameplay tweaks.

VFS should be the typed state and feature layer underneath that world. In practical terms:

```text
bars.yaml / universe_as_code.yaml
    becomes VariableDef declarations for survival meters and lifecycle state

cascades.yaml
    becomes RuleSpec / RelationshipSpec declarations over VFS variables

affordances.yaml
    becomes ActionConfig + affordance variables + transition rules

time-of-day, operating hours, multi-tick progress
    become global, agent, or affordance-scoped VFS variables

terminal conditions and reward components
    become compiled evaluators over VFS variables
```

### 2.2 Relationship to Brain as Code

Brain as Code defines the agent’s cognition as three YAML layers:

```text
cognitive_topology.yaml
agent_architecture.yaml
execution_graph.yaml
```

VFS should be treated as the bridge between world and mind:

```text
VFS observation spec → Brain as Code input interface
VFS action definitions → Brain as Code action-space interface
VFS variable metadata → world model / social model grounding
VFS transition graph → consequence prediction target
```

The cognitive hash should eventually include the VFS observation schema and action-space schema, because changing what the agent can see or do changes the effective mind-in-world configuration even if the neural weights are unchanged.

### 2.3 Relationship to Hamlet curriculum levels

VFS supports the Hamlet progression:

| Level | VFS contribution |
| --- | --- |
| L0 / L1 | Fixed observation ABI, full visibility, baseline meters |
| L2 | Partial observability through exposure config rather than hardcoded observation branches |
| L3 | Time variables, operating-hour masks, interaction progress variables |
| L4 | Zone-scoped variables, hierarchical features, travel costs |
| L5 | Pairwise and affordance-scoped variables for contention, trust, proximity, blocking |
| L6 | Message variables, communication buffers, shared reward features, group scopes |

The compiled observation artifact is `TokenSpec`. It declares a canonical token-type roster,
fixed payload schemas, per-universe capacities and deterministic slot bindings. The runtime
serializes compact rows with presence first; there is no observation-field activity mask.

`TokenSpec.total_dims` is the width of the compact flat transport. Do not copy a literal into
documentation: inspect `token_spec.total_dims`, `token_spec.census`, and
`token_spec.row_layout()` on the compiled level.

Partial visibility does not select another layout. Token publishers pass `vision_range` to
`substrate.visible()` and clear both presence and payload for out-of-range spatial entities.
Full and partial levels therefore share the same token schema and serialization shape when the
rest of their compiled declarations match.

The long-term aim is that level changes are expressed primarily by changing variables, exposures, scopes, rules, action definitions, and brain configuration — not by rewriting environment code.

---

## 3. Phase 1 status

### 3.1 Implemented components

Phase 1 implementation is complete.

Variables have one authoring surface (declaration-store Cut B, 2026-10-01; corrected here
2026-10-31):

- One required pack-scope `variables:` declaration (conventionally `variables.yaml` at the pack
  root; discovery identifies it by content) lists every registry variable explicitly, plus the
  named `item_profiles`. Its contract is `docs/config-schemas/variables.md`; its DTO is
  `townlet.config.variables_config.VariablesConfig` (`extra="forbid"`).
- Global and agent variables that carry an `expression`, and item state grouped by `profile`,
  lower into internal compiled profiles (`CompiledUniverse.compiled_vfs_profiles`). The
  profiles are compiler products, not an authoring language.
- `variables` is a pack-only family: a copy under `levels/<level>/` is refused with
  `DECLARATION_SCOPE`. Per-level observation differences come from the level's compiled
  `TokenSpec`.
- The former `vfs_profiles.yaml`, `variables_reference.yaml` and `environment.yaml` variable
  languages are deleted. An old payload fails at compile; there is no reader, alias or
  translation.

| Component | Status | Primary verification source |
| --- | ---: | --- |
| Variable declaration and schema (`VariableDeclaration`, `VariableDef`) | Complete | `tests/test_townlet/unit/config/test_variables_dto.py`, `tests/test_townlet/unit/vfs/test_schema.py`, `tests/test_townlet/unit/universe/test_canonical_variable_compilation.py` |
| Variable Registry runtime storage + access control | Complete | `tests/test_townlet/unit/vfs/test_registry.py`, `tests/test_townlet/unit/vfs/test_scoped_registry.py`, `tests/test_townlet/unit/vfs/test_variable_registry_tensor.py` |
| `TokenSpec` compilation (`universe/dto/token_spec.py`: exposure, capacity and identity refusals; slot bindings) | Complete | `tests/test_townlet/unit/universe/test_token_spec.py`, `tests/test_townlet/unit/universe/test_compiled_token_coherence.py`, `tests/test_townlet/unit/universe/test_token_numeric_contract.py`, `tests/test_townlet/unit/universe/test_evaluation_marks.py` |
| Token publishers (`environment/token_publishers.py`: one per token type, normalization, partial observability) | Complete | `tests/test_townlet/unit/environment/test_token_publishers.py`, `tests/test_townlet/unit/environment/test_token_binding_scope.py`, `tests/test_townlet/unit/environment/test_token_partial_observability.py` |
| `ActionConfig` extension with `writes` (authored `reads` deleted 2026-10-31; reads are derived) | Complete | `tests/test_townlet/unit/vfs/test_vtc_action_writes.py`, `tests/test_townlet/unit/vfs/test_schema_hashes.py` |
| Token schema and layout hashes for checkpoint compatibility (`token_type_schema_hash`, `layout_hash`, `variable_schema_hash`) | Complete | `tests/test_townlet/integration/test_token_transfer_contract.py`, `tests/test_townlet/unit/vfs/test_schema_hashes.py` |
| Integration coverage for end-to-end VFS flows | Complete | `tests/test_townlet/integration/vfs/`, `tests/test_townlet/integration/test_vfs_runtime_evaluation.py` |

Use the current pytest and coverage artifacts as the source of truth for verification metrics. This spec intentionally does not freeze point-in-time metric snapshots.

### 3.2 What Phase 1 proves

Phase 1 proves that VFS can:

- define state variables in configuration,
- initialise runtime storage for those variables,
- enforce read/write permissions,
- generate observation specifications,
- calculate observation dimensions before runtime,
- preserve checkpoint compatibility through regression tests,
- and attach declared writes to action definitions, whose reads the compiler derives.

The repo no longer has "no transition compiler." The implemented VFS read path already parses profile expressions into ASTs, type-checks them, topologically sorts profile dependencies, and evaluates derived variables through `VFSEvaluator` by mark-and-sweep (the marked expressions and their in-profile dependencies, in dependency order, once per instant; statics are storage and are never re-evaluated). There is one evaluation mode: the former `eager` mode and its `evaluation_mode` field are deleted. The action-write path also has an initial VTC slice: `ActionConfig.writes` compile into parsed, phase-ordered `VTCActionWriteProgram` rules that execute masked tensor writes during `env.step`.

The remaining VTC gap is full transition unification: write-expression type/shape validation, passive dynamics, cascades, temporal rules, rewards, terminal checks, telemetry, and non-action world physics still need to move into one validated transition graph.

---

## 4. Core concepts

### 4.1 Variables

A **variable** is stored state. It may represent a survival meter, position, time, progress counter, affordance occupancy, hidden motivation, public reputation, relationship trust, message buffer, or any other stateful element of the world or agent.

A variable is one entry in the pack's `variables.declarations`
(`townlet.config.variables_config.VariableDeclaration`, `extra="forbid"`; contract in
`docs/config-schemas/variables.md`). Every entry declares `id`, `scope`, `type`, `lifetime`,
`semantic_type`, an initializer, `bounds` (`[low, high]` on a stored numeric scalar of any scope, or `null`),
and `readable_by` / `writable_by` / `exposed_to`. An exposed
variable also declares `normalization`:

```yaml
- id: "stamina"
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
  description: "Ability to move and act"
```

Notes against the design-era shape this replaced:
- The access vocabulary is closed: readers `engine`/`agent`, writer `engine` (or none), exposure
  `agent`. Role names such as `bac` or `vtc` fail validation.
- There is no `range` field. A stored scalar's range is its `bounds`; a write's `clamp`
  and the exposure normalization are separate.
- A variable id must be an expression identifier (`[A-Za-z_][A-Za-z0-9_]*`, not a keyword such
  as `true`/`false`/`and`), must be unique in the roster (a meter is a variable, so this
  example is not called `energy` beside the `energy` meter), and may not take a reserved engine
  name (`tick`, `agent_id`, `self`, `target`, `intensity`, `elapsed_ticks`,
  `duration_remaining`).

Future versions could extend metadata so variables describe more of their causal role. This is
a proposal: `metadata` is not a field today and fails at parse.

```text
metadata:
  tags: ["need", "pivotal", "survival", "normalised"]
  semantic_class: "survival_meter"
  observation_priority: "core"
  checkpoint_critical: true
  clamp: [0.0, 1.0]
```

Note the distinction, because the names are close: `semantic_class` above is *proposed variable
metadata* — the variable's causal role, for the research/generalisation side, and it must never
be used to select compiler or runtime behaviour. The **semantic type** (`semantic_type` in code) is a required declaration with a closed
vocabulary, `temporal | custom` since VFS WP6 (2026-10-24). It is consumed in two places: as a
one-hot in an exposed variable's token descriptor, and by the clock detector (a global
`temporal` variable with `expression: tick`). The group slices this paragraph used to cite,
and the `bars`/`spatial`/`affordance`/`effects` members that named them, are deleted.

### 4.2 Features

A **feature** is a derived observation component. It may be computed from stored variables but not stored as authoritative state.

The shipped form of a feature is an **expression variable**: an entry in the pack's
`variables.declarations` that carries an `expression` (global or agent scope only). Its reads
are derived from the expression; there is no authored `reads` list and no separate `features`
block. Example (compiles as an entry in `default_curriculum`'s roster):

```yaml
- id: "need_pressure"
  scope: "agent"
  type: "scalar"
  lifetime: "episode"
  semantic_type: "custom"
  initial_value: 0.0
  bounds: null
  expression: "max(1.0 - energy, 1.0 - satiation)"
  readable_by: ["engine", "agent"]
  writable_by: ["engine"]
  exposed_to: ["agent"]
  normalization: { kind: "minmax", min: 0.0, max: 1.0, clip: true }
```

The design-era example here was "distance to nearest food". It is declarable as an
`agent`-scope expression variable, `expression: 'distance_to_affordance("EAT")'` (or
`min(...)` over several affordances), live from the first observation: the profile shape
proof derives a position function's row axis (one per agent) from the function registry
(2026-10-31, re-review A3). There is still no category query ("nearest food" names the
affordances). A transition write or rule is handed no positions and reads the stored
expression variable instead.

The design-era split below still describes the intent:

```text
VariableDef = stored world state
FeatureDef  = derived model input or diagnostic signal
RuleSpec    = transition relationship over variables
```

`FeatureDef` was never built; an expression variable fills its role. A separate feature
declaration remains a possible future extension.

### 4.3 Token exposure

An exposed variable contributes a compiled `variable_element` token slot when its declaration
has an executable, finite token payload. Engine-owned state uses the other closed token types:
`self`, `meter`, `affordance`, `agent`, `item`, and `effect`.

The compiler owns token order and capacity. Authors declare state, exposure and semantics; they
do not declare flat offsets or semantic-group slices. The token-type schema hash is the transfer
contract for token-native networks. The layout hash covers the universe-specific capacities,
slot bindings and compact serialization used by flat readers.

Token exposure is therefore checkpoint-relevant through compiled token hashes and brain identity,
not observation-field UUIDs.

Changing which fields are exposed can create a new observation ABI and may break existing checkpoints.

### 4.4 Rules / relationships

A **rule** or **relationship** is a typed operation that reads variables and writes variables.

Examples include:

- passive depletion,
- threshold cascades,
- continuous modulations,
- action costs,
- action effects,
- operating-hour gates,
- multi-tick progress,
- occupancy claims,
- terminal checks,
- reward components,
- social visibility effects,
- reputation updates,
- obligations,
- and message propagation.

This is the most important conceptual expansion:

> The ontology is not just “needs” or “bars”. The ontology is variables plus relationship operators over time.

### 4.5 Actions and affordances

An **action** is a selected operation available to the policy. An **affordance** is a world opportunity that can be used by an action under certain preconditions.

Examples:

```text
Action: INTERACT
Affordance at tile: Hospital
Result: apply hospital interaction rules if open, affordable, and capacity available
```

In VFS terms, actions and affordances should declare:

- variables they read,
- variables they write,
- preconditions,
- costs,
- effects,
- operating hours,
- interaction type,
- capacity / exclusivity,
- interruptibility,
- and special effect handlers.

---

## 5. Variable scopes

### 5.1 Current scopes

The current repo defines **four** scopes (`VariableScope` in `vfs/schema.py`; corrected
2026-10-31, VFS WP15):

| Scope | Use case | Example |
| --- | --- | --- |
| `global` | World state | `time_sin`, `day_of_week`, `weather_state` |
| `agent` | Per-agent state | `energy`, `position`, `health` |
| `item` | Per-item-instance state compiled from item profiles | `durability`, `charges`, `spoilage` |
| `affordance` | Per-affordance-instance occupancy state | `occupied_by` |

**The batch is N independent single-agent worlds** (owner ruling S1, 2026-10-25). No scope
relates two agents, because no two agents share a world. `pair` and `message` were deleted in
VFS WP15: a pair had no partner and a message no addressee, `append_event` wrote the sender's own
row, and nothing read either. `agent_private` was deleted with them: `agent` with
`readable_by: [engine]` and `exposed_to: []` is the same privacy and keeps every consumer.
`zone` and `group` were deleted in VFS WP2. A declaration naming any deleted scope fails at
parse. A multi-agent world is a future declared parameter (agents per world), not a
reinterpretation of an existing scope. `global` is world state, one value per world (VFS
WP13): registry storage is `[num_worlds, *payload]` with `num_worlds == num_agents`, so world
`i` is agent `i`'s. The axis is engine-internal; authors read a global as one value in their
world, and the checked expression records its leading row shape as `Expr.rows == "scalar"`. Interactions and agent-scoped
effects write their own world's row; item-scoped effects write their item's world (items are
per world); a global- or affordance-scoped effect lives in the world whose event spawned it and
writes that row only; transition rules and effects mask a global row by its own agent's activity; the token publisher, DAC and
persistent snapshots read per row. The engine `tick` is written into every row at once
(lockstep). No reader reduces across worlds (item spawn predicates are evaluated per world);
cross-world quantities have no spelling by design (`docs/config-schemas/variables.md`).

`item` scope is profile-based and per world. The registry allocates a profile-agnostic
`item_vfs[num_worlds * items_per_world, max_profile_vars]` tensor (world `w` owns rows
`[w * items_per_world, (w + 1) * items_per_world)`; `item_world(row)` recovers `w`), records
`item_profile_map[profile_name][var_name] -> tensor_index`, and masks unused profile slots.
Item profiles are named in the variables declaration's `item_profiles` list.

`affordance` scope storage is dense and per world: `[num_worlds, affordance_count, *payload]`
(corrected 2026-10-31, S1 — it was one `[affordance_count]` store shared by every world, so
world 0's claim took world 1's bed). The affordance count is the level's
(`metadata.affordance_count`); there is no authored extent, and the variables declaration has
no `extents` block (a stale one fails at parse). Its one action writer is an occupancy claim
(`claim_if_free` / `capacity_claim` at `resolve_affordance_access_and_occupancy`, from an
action that declares `source_affordance`), which writes the acting agent's own world's row;
a claim composition on any other target is refused at compile. Transition rules may read and
write it: a world's rows advance while its agent is active, and a global the rule reads is
that world's value, broadcast along the world's affordance rows (`world_columns` on the
compiled rule; the former "no single world" refusal is gone). An effect cannot name it (it is
not in the effect schema). It has no reward reduction; persistent snapshots carry every
world's rows. An affordance's own commands, `available_when` and `requires` read it as that affordance's
row (one value per world) and cannot write it; an affordance-scope scalar may declare one
initial value per affordance (a mapping keyed by affordance name, lowered per level onto its
rows). Exposed, it publishes one `variable_element` row per affordance slot, reusing the
affordance token's slot binding and visibility: a row is present exactly when its affordance
token is (`AffordanceVariableElementPublisher`, `affordance_slot_visibility`).

References stay in their world: an `agent_ref` in world w is w or -1, an `item_ref` a row of
world w or -1, checked on every registry write, item-arena write and restore (an engine defect
otherwise); constant reference initial values and constant reference writes are refused at
compile. `gather`/`scatter` index a vector's element axis, never the batch.

### 5.2 Recommended future scopes

For serious multi-agent and small-society modelling, VFS should still add richer institutional and communication scopes:

| Scope | Shape intuition | Use case | Example |
| --- | --- | --- | --- |
| `household` | `[household]` | Shared domestic resources | `shared_food`, `rent_due`, `household_mood` |
| `faction` | `[faction]` | Political or social blocs | `legitimacy`, `territory_claim` |
| `institution` | `[institution]` | Rules and enforcement | `sanction_probability`, `rule_legitimacy` |

There are no relational or communication scopes today (§5.1). Pair, message and sparse-pair
storage were deleted (VFS WP6, WP15); relational state, addressed delivery, sender metadata and
message age belong to the multi-agent world design, after agents-per-world is declarable.

### 5.3 Social observability and privacy

> **Superseded 2026-10-31.** The 2026-08-24 caveat that stood here said privacy, hidden state
> and `lifetime` could not be authored: `vfs_profiles.yaml` and `environment.yaml` had no access
> fields, `exposed_to` failed open, and `variables_reference.yaml` never reached the symbol
> table. Cut B deleted all three surfaces. Every variable in the one `variables` declaration now
> declares `readable_by`, `writable_by`, `exposed_to` and `lifetime`. The access vocabulary is
> closed (§6), and the registry enforces it. What is still design intent is the *role* model
> this section sketches: readers other than `engine` and `agent` (a doctor role, a perception
> model, other agents) do not exist. Under S1 a world has one agent, so there is no
> "other agent" to read anything.

Read access should represent what an actor may know, not merely what code may inspect.

Examples in the shipped shape. The vocabulary can express engine-only ground truth beside an
agent-visible perception of it. It cannot express role-based readers (a doctor role, a
perception model) or a signal other agents read:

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

- id: "public_distress_signal"
  scope: "agent"
  type: "scalar"
  lifetime: "episode"
  semantic_type: "custom"
  initial_value: 0.0
  bounds: null
  readable_by: ["engine", "agent"]
  writable_by: ["engine"]
  exposed_to: ["agent"]
  normalization: { kind: "minmax", min: 0.0, max: 1.0, clip: true }
```

`perceived_health` is written by the engine, through an action write, an effect or a transition
rule; there is no "perception model" writer. `public_distress_signal` is visible only to its own
agent until agents-per-world exists.

This allows divergence between:

```text
true state
self-perceived state
publicly signalled state
socially inferred state
engine-only ground truth
```

That divergence is the basis for partial observability, role-based knowledge, misperception, privacy, deception, and social inference.

---

## 6. Access control

> Corrected 2026-10-24 (review F12). The 2026-08-24/25 caveat that stood here — "the
> observation path bypasses the checked accessor", "no call site passes a role other than
> `engine`", "no authoring surface for `readable_by`/`writable_by`" — described a system
> that no longer exists. What exists: every registry variable declares `readable_by`,
> `writable_by` and `exposed_to` in the pack's `variables` declaration; the vocabulary is
> closed by `vfs/access_policy.py` (`validate_static_access`: readers `engine`/`agent`,
> writers `engine` or empty, exposure `agent`, `engine` always a reader, exposure ⊆
> readers); the registry freezes one policy per variable at construction and checks it in
> `get()`/`set()`/`set_engine_value()` and the item accessors; and the `variable_element`
> token publisher binds each exposed slot through `authorize_read(reader="agent")` plus the
> `exposed_to` check at construction, so an unexposed or engine-only variable never reaches
> an observation. Effect-command writes preflight every resolved target with
> `authorize_write(writer="engine")` before mutating anything.

### 6.1 Purpose

VFS access control serves four roles:

1. **Engineering safety** — prevent invalid writes such as an agent directly setting its own energy.
2. **Epistemic modelling** — represent who is allowed to know what.
3. **Governance** — make visibility and authority auditable.
4. **Curriculum control** — expose or hide variables by level.

### 6.2 Reading variables

```python
# Agent reads energy meter (access control enforced)
energy = registry.get("energy", reader="agent")
# Returns: torch.Tensor shape [num_agents] on correct device

# Engine reads position for rendering
position = registry.get("position", reader="engine")
# Returns: torch.Tensor shape [num_agents, 2]

# Attempt unauthorized read (raises PermissionError)
try:
    private_reward = registry.get("internal_motivation", reader="agent")
except PermissionError as e:
    print(f"Access denied: {e}")
```

Key points:

- `reader` enforces access control.
- `PermissionError` is raised if access is denied.
- Runtime cost is dictionary lookup plus permission check.
- Access policies should be part of run provenance.
- **`item`-scoped variables never enter this surface at all**: item state is never a
  registry `VariableDef` — the VFS compiler keeps item declarations out of the registry
  roster and the registry refuses one at construction; compiled item-profile state lives in
  the separate `item_vfs` arena. `registry.get()` on an item variable id therefore raises
  `KeyError`. Item state is reached through `read_item(profile, var, vfs_index, *,
  reader=...)` / `write_item(profile, var, value, vfs_index, *, writer=...)`, which are
  checked against the profile variable's `readable_by`/`writable_by` by
  `authorize_item_read` / `authorize_item_write` exactly as `get()`/`set()` are.

### 6.3 Writing variables

```python
# Update energy after action costs
new_energy = current_energy - action_costs
registry.set("energy", new_energy, writer="engine")

# Update position after movement
new_position = current_position + action_delta
registry.set("position", new_position, writer="actions")

# Attempt unauthorized write (raises PermissionError)
try:
    registry.set("energy", hacked_values, writer="agent")
except PermissionError as e:
    print(f"Write denied: {e}")
```

Key points:

- `writer` enforces write permissions.
- Tensors are automatically moved to the registry device.
- `registry.set()` validates shape and dtype against the declaration and raises on mismatch.
- `set_engine_value()` — the engine/VTC writeback path (§7.2) — runs the same shape-and-dtype
  check as `set()` (one shared `_validate_write`, VFS WP7); it differs from `set()` only in
  that the writer role is fixed to `"engine"`. Nothing in the registry coerces dtype.
- A VTC action write or transition rule whose expression (or condition) type-checks against
  a target of another declared type is a located compile error (`VTC-WRITE-TYPE`,
  `actions.yaml` / `rules.yaml` `file:line`); `townlet.vfs.storage_dtype` holds
  the admitted result types per declared type and the one runtime conversion, an
  integer DSL result widening into float32 storage.

### 6.4 Principle of least privilege

The role vocabulary is closed, so "least privilege" is a choice among three shapes:

```yaml
# Engine-mutable, agent-observable
- id: "public_state"
  readable_by: ["engine", "agent"]
  writable_by: ["engine"]
  exposed_to: ["agent"]

# Engine-only state: readable by the engine, never observed
- id: "hidden_score"
  readable_by: ["engine"]
  writable_by: ["engine"]
  exposed_to: []

# Runtime-immutable literal: no writer at all (every write path refuses, VTC included)
- id: "immutable_scale"
  readable_by: ["engine"]
  writable_by: []
  exposed_to: []
```

`writable_by: ["agent"]` or `["engine", "vtc"]` is refused at parse by
`validate_static_access`: agents never write registry state directly, and engine-side
writers (effects, VTC, cascades) all act as the one `engine` role.

---

## 7. Registry initialisation and runtime storage

### 7.1 Initialising the registry

```python
from pathlib import Path

from townlet.universe.compiler import UniverseCompiler
from townlet.vfs import VariableRegistry

# Compile the pack: its one `variables` declaration lowers to the registry roster.
compiled = UniverseCompiler().compile(
    Path("configs/default_curriculum"),
    primary_level="L1_full_observability",
    use_cache=False,
)

# Initialize registry from compiled VFS variables, not by reopening YAML at runtime.
level = compiled.get_level("L1_full_observability")
registry = VariableRegistry(
    variables=list(level.vfs_variables),
    num_agents=population_size,
    device=device,  # torch.device("cuda" if cuda_available else "cpu")
)

# Registry is now ready for get/set operations
```

Key points:

- Registry manages GPU tensors automatically.
- Access control is enforced at runtime.
- Shape management is handled by scope semantics.
- Registry initialisation should be deterministic and hashable.

### 7.2 Repo-side registry surfaces

The runtime has one registry: `VariableRegistry`, used by `VectorizedHamletEnv`,
observation fixtures and component benchmarks. The old unchecked utility registry
and its access-error type are deleted. Convenience and item APIs require explicit
reader/writer actors; item reads/writes also require a live matching profile.
Checked access and publisher plans use the same frozen policy snapshot. Dynamic
addition validates a new policy and cannot replace an existing variable's authority.

Runtime VFS evaluation uses `VariableRegistry.set_engine_value()` for evaluator writeback. This
method is deliberately narrower than direct storage mutation: it requires the variable to exist
and requires `engine` write permission, and validates shape and dtype exactly as `set()` does
(VFS WP7). The evaluator settles each expression result into the declared storage dtype first
(`to_storage_dtype`), so an int-typed scalar expression widens into float32 and anything else
mismatched refuses.

> **Corrected 2026-08-25** (`hamlet-d970ef83f0`, token-obs unit 3 Task 5b). This paragraph
> previously said `set_engine_value()` "bypasses declaration-shape checks so derived global VFS
> variables may store batched per-agent results". That carve-out is gone:
> `set_engine_value()` now validates `value.shape` against the declared element shape for
> **every** variable (`registry.py`, `_validate_write`), which previously let storage drift
> permanently from the declared schema (`hamlet-2ca2cb373f`). Since VFS WP13 (2026-10-31) the
> declared shape of a global scalar is `[num_worlds]` (one value per world, S1), so the check
> refuses a 0-d, world-less write; the global profile write-back expands a literal-only
> (world-invariant) expression result into every world's row before writing. A variable whose expression is genuinely per-agent must be
> declared agent-scoped; `configs/test/vfs_bar_access` was re-scoped exactly this way as part
> of the fix (zero-backcompat: old configs fail loudly and get corrected).


### 7.3 Recommended registry invariants

The registry should guarantee:

- all declared variables exist after initialisation,
- all tensors are on the configured device,
- global variables have leading dimension `num_worlds` (S1: equal to `num_agents`),
- agent variables have leading dimension `num_agents`,
- affordance variables have leading dimensions `[num_worlds, affordance_count]`,
- all values respect declared dtype,
- optional clamps are applied after transition phases,
- access control is enforced consistently, including `set_engine_value()` engine permission checks,
- variable definitions are immutable during a run (runtime add/remove was deleted in VFS WP6).

### 7.4 Shape validation

Current state (VFS WP7): `registry.set()` and `set_engine_value()` share one strict
shape-and-dtype check against the declaration. Write **types** are checked at compile: each
VTC write expression and condition is type-checked against its target's declared type
(`VTC-WRITE-TYPE`). The remaining gap is compile-time **shape**: VTC write expressions validate
their candidates against the **phase-snapshot tensor's** shape mid-phase, not the declared
schema (`_coerce_expression_tensor`). Because the commit boundary enforces declared shapes, a
mis-shaped candidate can no longer be silently stored — it raises at commit — but that error
surfaces at the first `env.step`, not at compile.

Rule:

```text
Manual registry.set() in engine code:
    strict (shape + dtype against the declaration)

Engine/VTC writeback (set_engine_value):
    the same strict check; writer fixed to "engine"

Compiler-generated writes:
    validate against the declared schema at compile time (still open);
    today they fail loudly at the commit boundary instead

External tooling / tests:
    always strict
```

---

## 8. Token specifications

### 8.1 Building the TokenSpec

```python
from pathlib import Path

from townlet.universe.compiler import UniverseCompiler

u = UniverseCompiler().compile(
    Path("configs/default_curriculum"),
    primary_level="L1_full_observability",
)

token_spec = u.get_level("L1_full_observability").token_spec
obs_dim = token_spec.total_dims
census = token_spec.census
rows = token_spec.row_layout()
```

At runtime, `TokenObservationEncoder` dispatches compiled token-type publishers. Exposed
registry variables publish through `variable_element` slots: global and agent scope through
the registry arena, affordance scope one row per affordance slot (present when its affordance
token is), item-profile state one row per item slot.

Key points:

- The TokenSpec is generated at compile time.
- Compact transport width is known before network construction.
- Exposure normalization is compiled into token value/context payloads.
- Token schema and layout hashes protect checkpoint compatibility.

### 8.2 Generating observations from registry

```python
def get_observations(registry, obs_spec):
    """Generate observations from VFS registry using observation spec."""
    obs_tensors = []

    for field in obs_spec:
        # Read variable from registry
        value = registry.get(field.source_variable, reader="agent")

        # Apply normalization if specified
        if field.normalization:
            value = apply_normalization(value, field.normalization)

        # Flatten if needed (registry tensors are [num_agents] or [num_agents, dims])
        if len(value.shape) == 1:
            value = value.unsqueeze(-1)  # [num_agents] → [num_agents, 1]

        obs_tensors.append(value)

    # Concatenate all observation components
    observations = torch.cat(obs_tensors, dim=-1)  # [num_agents, obs_dim]
    return observations
```

Key points:

- Each field is read with access control.
- Normalisation is applied as specified.
- Outputs concatenate into `[num_agents, obs_dim]`.
- The sketch above is illustrative; the production implementation of this loop is
  `ObservationEncoder._get_observations` (`src/townlet/environment/observation_encoder.py`).
- Future versions may cache derived features or precompile observation generation.

### 8.3 Observation exposure as curriculum

Observation exposure is not only a data-pipeline concern. It is a curriculum mechanism.

The same world can be presented through different exposure specs:

```text
full observability
partial observability
hidden health
noisy health
hidden money
visible exact time
cyclical time features only
public reputation only
private relationships visible
relationship graph hidden but inferable
```

This enables controlled experiments:

```text
same world, different epistemic access
same brain, different observation schema
same variable definitions, different exposure policies
same policy architecture, different visibility rules
```

Curriculum partial visibility preserves the TokenSpec and clears out-of-range token presence and
payload. It does not allocate an inactive field block or activity mask.

### 8.4 Token ABI and schema hashes

The compiled level carries two observation identities:

- `token_type_schema_hash` covers the token payload schemas and their closed vocabularies. Brains
  with `encoder.type: token_set` use it as their observation compatibility contract.
- `layout_hash` covers universe-specific capacities, slot bindings and compact serialization.
  Brains with `encoder.type: flat_mlp` use it because each input dimension is positional.

Checkpoints also compare `vfs_hash`, brain identity and the other compiled content hashes. A
schema mismatch refuses before network or optimizer state mutates.

---

## 9. Normalisation

### 9.1 Current strategy

Inputs should generally be normalised to `[0, 1]` or `[-1, 1]` for stable learning. Two entries
of a pack's `variables.declarations`:

```yaml
# Exposed: a meter-derived value normalised to [0, 1]
- id: "obs_energy"
  scope: "agent"
  type: "scalar"
  lifetime: "episode"
  semantic_type: "custom"
  readable_by: ["engine", "agent"]
  writable_by: ["engine"]
  exposed_to: ["agent"]
  initial_value: 0.0
  bounds: null
  expression: "energy"
  normalization:
    kind: "minmax"
    min: 0.0
    max: 1.0
    clip: true

# Hidden: no normalization (it is refused on a hidden variable). An unbounded value cannot
# be exposed raw: exposure admits only bounded kinds (§9.3).
- id: "raw_money"
  scope: "agent"
  type: "scalar"
  lifetime: "episode"
  semantic_type: "custom"
  readable_by: ["engine"]
  writable_by: ["engine"]
  exposed_to: []
  initial_value: 0.0
  bounds: null
  expression: "money"
  normalization: null
```

The existing Townlet convention keeps survival meters in `[0.0, 1.0]`. Money is also normalised in baseline packs, where `1.0` approximates `$100`.

### 9.2 Normalisation kinds

`NormalizationSpec` (`vfs/schema.py`) parses this vocabulary; exposure admits the four bounded
kinds of §9.3 (`minmax`, `log_scaled`, `cyclical_sin_cos`, `binary`) and refuses the rest:

```text
none
minmax
zscore
cyclical_sin_cos
one_hot
binary
log_scaled
rank_scaled
masked_value
```

Examples, as entries of `variables.declarations` (normalisation is a field of the exposed
variable; there is no separate `source_variable` mapping):

```yaml
- id: "hour_of_day"
  scope: "global"
  type: "scalar"
  lifetime: "episode"
  semantic_type: "custom"
  readable_by: ["engine", "agent"]
  writable_by: ["engine"]
  exposed_to: ["agent"]
  initial_value: 0.0
  bounds: null
  expression: "tick % 24"
  normalization:
    kind: "cyclical_sin_cos"
    period: 24

- id: "wealth"
  scope: "agent"
  type: "scalar"
  lifetime: "episode"
  semantic_type: "custom"
  readable_by: ["engine", "agent"]
  writable_by: ["engine"]
  exposed_to: ["agent"]
  initial_value: 0.0
  bounds: null
  expression: "money"
  normalization:
    kind: "log_scaled"
    min: 0.0
    max: 1000.0
    clip: true
```

> Clamping is a parameter, not a separate normalization kind. Declare `clip` on
> `minmax` and `log_scaled`. Other kinds do not accept it. For a bounded linear
> transform, use `minmax` with `clip: true`.

Normalisation must be part of the observation schema hash.

### 9.3 Where normalisation lives (corrected 2026-10-31)

Normalisation belongs to a variable's exposure. In the `variables` declaration it is required
exactly when `exposed_to` is non-empty and refused on a hidden variable (`VariableDeclaration`).
At exposure, `require_exposure_normalization` (`universe/dto/token_spec.py`) admits four bounded
kinds: `minmax` and `log_scaled` (both with `clip`), `cyclical_sin_cos` and `binary`.
`CompiledValueNormalizer` (`environment/token_publishers.py`) applies them to token payloads in
whole-tensor ops. The complete declared normalization (kind and every parameter) enters
`variable_schema_hash` (`_normalization_payload`, `vfs/schema_hashes.py`). The 2026-08-25 note
here described the deleted `ObservationField` / `observation_builder.py` path and a dead
`VariableDef.normalization` on `variables_reference.yaml` variables. Both are gone.

---

## 10. ActionConfig dependency tracking

### 10.1 Current use

Action definitions may carry compiled VTC write rules. The write path parses `WriteSpec.expression` and optional `condition` into ASTs, orders writes by the transition phase graph, and applies masked tensor updates for selected active agents during `env.step`. There is no authored dependency list: `ActionConfig.reads` was deleted 2026-10-31 (VFS round-2 S8) — nothing consumed it, the compiler always emitted an empty tuple, and what an action reads is what its write expressions name.

```python
from townlet.environment.action_config import ActionConfig
from townlet.vfs import WriteSpec

# Movement action with VFS dependencies
action = ActionConfig(
    id=0,
    name="MOVE_UP",
    type="movement",
    delta=[0, -1],
    costs={"energy": 0.005},
    effects={},
    enabled=True,
    description="Move up one cell",
    icon="⬆️",
    source="substrate",
    source_affordance=None,

    # VFS Integration (Phase 1)
    writes=[
        WriteSpec(
            variable_id="position",
            expression="position + delta",  # Parsed and executed by the action-write VTC slice
        ),
    ],
)

# Validation: Ensure all written variables exist in registry
for write_spec in action.writes:
    assert write_spec.variable_id in registry.variables, \
        f"Variable {write_spec.variable_id} not found in registry"
```

Key points:

- The write expressions are the dependency record; the compiler type-checks every name they read.
- The implemented action-write path covers selected-action writes with phase ordering, composition, clamps, and masks.
- The remaining VTC work is broader than action writes: unified type/shape validation and non-action transition rules still need compiler coverage.

### 10.2 WriteSpec fields

Every `WriteSpec` (`townlet.vfs.schema.WriteSpec`, `extra="forbid"`) declares all of the
fields below; none has a default, so "no condition" and "no clamp" are written as `null`. A
target, a meter included, is spelled by its bare variable id. A write runs only
for the agent that selected the action, so the action mask is not part of the condition.
`additive_delta` expressions are deltas, not post-update values:

```yaml
writes:
  - variable_id: "energy"
    expression: "-0.005"
    condition: null
    composition: "additive_delta"
    clamp: [0.0, 1.0]
    priority: 10
    phase: "after_access"
    telemetry_label: "movement_energy_cost"
```

Fields:

| Field | Purpose |
| --- | --- |
| `variable_id` | Target: a variable's bare id (a meter is a variable) |
| `expression` | Safe DSL expression |
| `condition` | Predicate gating the write, or `null` |
| `composition` | How to combine with other writes (a reference target admits only `overwrite` and `claim_if_free`) |
| `phase` | Transition phase where the write occurs (one of `DEFAULT_TRANSITION_PHASES`; an action write must be at or before `after_completions`) |
| `priority` | Ordering within phase where required |
| `clamp` | Post-write bounds `[low, high]`, or `null` |
| `telemetry_label` | Human-readable audit label |

---

## 11. VFS Transition Compiler naming and scope

### 11.1 Naming note

The repo standard is **VFS Transition Compiler (VTC)** for transition-rule compilation. **BAC** remains reserved for **Brain as Code**, so transition compiler documentation, telemetry, hashes, and code reviews should use VTC terminology.

Recommendation:

```text
Use: VFS Transition Compiler (VTC)
Do not introduce aliases for this component.
```

This document uses **VTC** for the compiler family that executes VFS transition rules.

Current implementation is partial but real:

- `VFSProfileCompiler` compiles profile expressions on the read/derived-variable path: AST parsing, dependency graph construction, topological sorting, cycle detection, and expression type checking.
- `VFSEvaluator` evaluates compiled profile variables by mark-and-sweep — the marked expressions and their in-profile dependencies, in dependency order — once per instant, after the transition phases that write VFS state. There is one evaluation mode: `eager` and the `evaluation_mode` field are deleted.
- `VTCActionWriteProgram` executes the first write-path slice for `ActionConfig.writes`: parsed expressions, phase ordering, composition modes, clamps, conditions, active-agent masks, and atomic per-phase commit batches.
- Generated VTC programs own passive depletion, threshold cascades, affordance modulation, operating-hour gates, interaction progress, bounds clamps and terminal checks. Rewards are not a VTC program: each level's compiled reward program (`universe/compilers/rewards.py`) evaluates them after the transition (§11.4).
- `vtc_kernels.py` contains TorchScript kernels for generated hot transition paths: masked action-write commits, passive depletion, threshold cascades, linear affordance modulation, and terminal-condition checks. Arbitrary action-write expressions still evaluate through the typed expression AST before entering scripted tensor composition.
- Generated transition programs have no interpreter fallback helpers. Unsupported generated-rule forms fail loudly instead of silently routing through an old imperative executor.

The remaining VTC work is now scope expansion and hardening: full action write validation, occupancy and contention, relational/social scopes, dynamic variables, and telemetry side-effect compilation.

### 11.2 Why the compiler should cover transitions, not only actions

The current VTC action-write compiler handles declared action writes. That is useful but incomplete.

Townlet world physics also includes:

- passive decay,
- cascade effects,
- depletion modulations,
- time-of-day updates,
- operating-hour masks,
- multi-tick progress,
- interaction completion bonuses,
- occupancy and contention,
- terminal checks,
- reward components,
- lifecycle progression,
- social residue effects,
- and telemetry side effects.

If only action writes are compiled, the system risks becoming split:

```text
compiled actions
+ imperative legacy logic for everything else
```

The stronger target is:

```text
current VFS state
+ selected actions
+ world rules
→ next VFS state
+ observations
+ rewards
+ dones
+ telemetry
```

### 11.3 VTC architecture

Implemented pieces already cover the front half of this architecture for profile reads and the first action-write slice. The target architecture below is the full transition compiler, where all world updates share the same validated graph.

```text
World / Action / Rule Definitions (YAML)
    ↓
Expression Parser
    ↓
Type + Shape Inference
    ↓
Dependency Analysis
    ↓
Transition Phase Graph
    ↓
Tensor Operation Compiler
    ↓
Batched Execution
    ↓
Registry Updates + Rewards + Dones + Telemetry
```

### 11.4 Transition phases

The phase graph is the executed schedule (corrected 2026-10-24, WP1 of
`docs/remediation/vfs.md`): `DEFAULT_TRANSITION_PHASES` (`vfs/transition_graph.py`) lists
exactly the eleven phases `VectorizedHamletEnv.step()` runs, in order, and no others.

```text
0. before_movement
1. after_movement
2. resolve_affordance_access_and_occupancy
3. after_access
4. advance_interaction_progress
5. after_interactions
6. after_completions          <- last_action_phase
7. tick
8. after_tick
9. after_effects
10. clamp_and_validate
```

Execution order materially changes the world, so the graph (phases, edges and
`last_action_phase`) is hashed into `transition_graph_hash`.

`step()` runs phases 0-6 with the tick's actions, and the engine's own steps at their
phases: movement, velocity and item actions open phase 1 (`after_movement`), and
interaction resolution opens phase 2 (`resolve_affordance_access_and_occupancy`), each
before that phase's rules and action writes. Phases 0, 1 and 2-6 are three runner calls,
each snapshotting and committing on its own. Phases 2-6 all run after the engine has resolved
this step's interactions (INTERACT's base cost, then per affordance its availability, cost
gate, `requires` and effects, then multi-tick progress and completion), in this order. Their
names are historical labels for sequencing slots, not separate engine events; each is a fresh
snapshot point, so a rule at a later one reads what an earlier one wrote, and rules within
one phase read that phase's entry snapshot. Then 7, then 8, then the scheduled-effects
tick, then 9-10. Every phase reads the `tick` the step began on: the clock advances after
phase 9 (`after_effects`). Profile expressions and terminal checks follow
outside the phase graph. Every phase is
requested exactly once (`tests/test_townlet/unit/vfs/test_phase_graph_truth.py` pins this
against the recorded runner calls).

**Deleted phases.** `apply_modulations`, `compute_rewards`, `emit_observation_features` and
`emit_telemetry` were in the graph but never requested by `step()`: a write or rule
scheduled there compiled green and never applied (F1). They are gone, and with them the
compiled reward-component rules (`reward_component_program`), which were hashed but never
read: rewards are the level's compiled reward program and run after the transition. Modulation rules, which the
affordance engine reads while applying affordance effects, carry `after_interactions`.

**Admission is checked at compile.** Action writes are admitted only at
`TransitionPhaseGraph.action_phases` (phases 0-6, the phases that run with the action
batch). A write scheduled later, or at a name not in the graph, is refused with a
`file:line` origin (`VTCWriteRefusalError`, located by the universe compiler); the runtime check in
`VTCTransitionRunner._run_action_writes` remains only as an engine-defect assertion.
Transition rules apply at any phase; an unknown phase name is refused with its
`rules` origin; a phase once named for content refuses naming its new name. The shorthand names in this document's design examples
(`action_costs`, `action_effects`, `emergency_relocation`, `passive_depletion`,
`threshold_cascades`) are illustrative and would be refused; author the canonical names.

**Expressions run after the transition phases.** Profile evaluation happens after
`clamp_and_validate` and before [terminal checks](../config-schemas/terminals.md), so expressions read this
tick's action writes, effect writes and transition-rule writes. A transition write that
reads an expression variable sees the previous tick's value (`variables.md`, "Transition
phases and evaluation order").

`clamp_and_validate` carries compiled bounds rules: one `bounds_clamp:<variable>` rule per
bounded variable (every variable that declares `bounds: [low, high]`, meters first), compiled
into `VTCBoundsClampProgram`, hashed into `transition_graph_hash`, and dispatched by
`VTCTransitionRunner` at the already-scheduled slot after the effect-manager tick. It is the
end-of-transition invariant net — before it, an effect's write could carry a bounded variable
past its declared bounds into terminal/reward/observation reads. The per-write clamps
(`action_executor`, `affordance_engine`, and the per-rule VTC clamps) clamp only the rows of
the worlds where the write occurred. The per-write clamp takes effect before later
operations in the same tick. A 0.5 ceiling followed by `passive: 0.01` reads back as 0.49.

### 11.5 Remaining Phase 2 capabilities

The remaining Phase 2 compiler work should complete:

1. **Expression compilation**
   - Profile read expressions already parse, type-check, and evaluate through the VFS profile compiler/evaluator.
   - Action write expressions already parse and execute for selected actions.
   - Finish write-expression type/shape validation and generated/batched operations for all transition rule sources.

2. **Dependency resolution**
   - Profile variables already build a dependency graph, topologically sort, and reject cycles.
   - Extend dependency analysis across action writes, passive rules, cascades, temporal rules, reward components, and terminal checks.
   - Optimise full phase execution order for minimal memory overhead.

3. **Type checking**
   - Preserve existing profile-expression type checking.
   - Add full type checking for write expressions and cross-rule targets.
   - Ensure shape compatibility such as scalar + scalar, vector + vector, mask + tensor.
   - Reject invalid operations before runtime.

4. **Effect composition**
   - Resolve multiple writes to the same variable.
   - Support additive, multiplicative, overwrite, priority, min/max, and claim-style composition.
   - Apply atomic updates for consistency.

5. **Batched execution**
   - Apply rules to all agents in parallel.
   - Use masks for selected actions, active agents, occupancy winners, open affordances, and non-terminal agents.

6. **Telemetry generation**
   - Emit structured records for applied rules, vetoed writes, terminal triggers, reward components, and social side effects.

### 11.6 Example: compiling an interaction

Input YAML, a custom action in the pack's `actions` declaration
(`townlet.config.actions_config.CustomActionConfig`; `comfort` is an illustrative agent-scope
variable the pack would declare). The action reads `comfort`; the compiler derives that from
the expressions, and the meters are written as `energy` and `mood`.
Include `REST_IN_BED` in `curriculum.enabled_actions.custom` on each level where it is available.

```yaml
custom_actions:
  - name: "REST_IN_BED"
    description: "Recover energy and mood, scaled by comfort"
    writes:
      - variable_id: "energy"
        expression: "0.3 * comfort"
        condition: null
        composition: "additive_delta"
        phase: "after_interactions"
        priority: 0
        clamp: [0.0, 1.0]
        telemetry_label: "rest_energy"
      - variable_id: "mood"
        expression: "0.1 * comfort"
        condition: null
        composition: "additive_delta"
        phase: "after_interactions"
        priority: 0
        clamp: [0.0, 1.0]
        telemetry_label: "rest_mood"
```

Compiled tensor operation, conceptually (the shipped path is `VTCActionWriteProgram`: one phase
snapshot, the typed expression AST, then scripted masked composition; the names below are
illustrative, not the registry API):

```python
def execute_REST_IN_BED(snapshot, chose_action: Tensor):
    comfort = snapshot["comfort"]          # derived read
    energy = snapshot["energy"]
    mood = snapshot["mood"]

    # additive_delta, only for agents whose selected action is REST_IN_BED
    new_energy = torch.where(chose_action, energy + 0.3 * comfort, energy).clamp(0.0, 1.0)
    new_mood = torch.where(chose_action, mood + 0.1 * comfort, mood).clamp(0.0, 1.0)

    # committed together at the end of after_interactions
    return {"energy": new_energy, "mood": new_mood}
```

### 11.7 Phase 2 milestone plan

| Milestone | Description | Estimated Effort |
| --- | --- | ---: |
| M1: Expression Parser | Parse arithmetic expressions and variable references | 2–3 days |
| M2: Type System | Static type checking and shape inference | 2–3 days |
| M3: Dependency Graph | Topological sort and circular dependency detection | 1–2 days |
| M4: Tensor Compiler | Generate PyTorch operations | 3–4 days |
| M5: Effect Composition | Multi-action conflict resolution | 2–3 days |
| M6: Optimisation | JIT compilation and memory optimisation | 2–3 days |
| M7: Integration Testing | End-to-end validation with training | 2–3 days |

Original estimated effort: 14–21 days. With the broadened transition-compiler scope, the first production compiler should still target action effects plus simple passive rules. Full transition unification should be staged.

### 11.8 Revised implementation phases

| Phase | Goal |
| --- | --- |
| 1.0 | VFS state and observation ABI, already complete |
| 1.5 | Shadow-mode equivalence against hardcoded observations |
| 2.0 | Compile action writes and simple masks |
| 2.1 | Compile passive decay and simple cascades |
| 2.2 | Compile temporal rules and multi-tick progress |
| 2.3 | Compile terminal conditions and reward components |
| 2.5 | Optimise, JIT, benchmark, and delete old imperative update paths |
| 3.0 | Add relational scopes for multi-agent social state |
| 3.5 | Add social residue effects and role-based visibility |
| 4.0 | Dynamic variables / variable-token observations |

---

## 12. Safe expression language

### 12.1 Avoid arbitrary Python

The VTC expression language must not evaluate arbitrary Python. It should be a small, typed, closed DSL.

Disallow:

```text
eval
exec
imports
reflection
attribute access to arbitrary objects
unregistered function calls
filesystem access
random runtime code generation
```

Allow a controlled operator set.

### 12.2 Recommended operator set

Arithmetic:

```text
+  -  *  /  abs  min  max  clamp
```

Comparison:

```text
<  <=  >  >=  ==  !=
```

Boolean:

```text
and  or  not  all  any
```

Tensor/mask:

```text
where
masked_add
masked_set
gather
scatter
one_hot
argmin
argmax
```

Spatial:

```text
distance
manhattan_distance
within_radius
nearest
```

Temporal:

```text
time_in_window
phase_sin
phase_cos
elapsed_ticks
```

Social / relational future operators:

```text
visible_to
observed_by
pair_value
group_value
claim_if_free
capacity_remaining
```

### 12.3 Expression examples

The first two examples are entries of a `rules` declaration
(`RulesConfig`, `docs/config-schemas/rules.md`). A rule's reads are
derived from its condition and expression; `condition`, `clamp` and `effect` are required
(write `null` for none). The shipped packs declare the same two mechanics in `bars.yaml`
(`depletion`, `cascades`), which compile to generated VTC programs. A transition rule is the
general form for state that is not a meter.

Passive depletion:

```yaml
- id: "energy_base_depletion"
  phase: "tick"
  condition: null
  writes:
    - variable_id: "energy"
      expression: "-0.005"
      composition: "additive_delta"
      condition: null
      clamp: [0.0, 1.0]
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
      clamp: [0.0, 1.0]
      effect: null
```

Temporal gate. Derived state is an expression variable, not a rule write: a write to a
variable that carries an `expression` is refused at compile (`UAC-STATIC-WRITE`). As an entry
in the pack's `variables.declarations`:

```yaml
- id: "job_is_open"
  scope: "global"
  type: "bool"
  lifetime: "episode"
  semantic_type: "custom"
  initial_value: false
  bounds: null
  expression: "time_in_window(tick, 9, 18)"
  readable_by: ["engine", "agent"]
  writable_by: ["engine"]
  exposed_to: []
```

(`time_in_window` takes the hour modulo a 24-tick day. To gate when an affordance can be used,
the shipped surface is `opening_hours` in `affordances.yaml`, which compiles to the generated
operating-hours program.)

Interaction progress has no authored form. The engine generates its VTC program from each
affordance's declared interaction (§11.4). The design-era rule shown here before
(`advance_interaction_progress`, over `same_affordance`, `affordance_is_open` and
`chosen_interact`) named state that no pack declares. It was removed 2026-10-31.

### 12.4 One spelling per reference (2026-10-31, VFS round-2 S5)

The 12.3 examples use the shipped grammar. The rule: every consumer (variable expressions, action writes, transition
rules, effects, affordance and item interactions, item spawn predicates) resolves references
through one resolver, `townlet.vfs.namespace.Namespace`, fed by the compiler's symbol table,
whose type schema and the runtime contexts share one grammar
(`townlet.world.expression.references`). A variable, a meter included, is its bare id, read in
this world by its declared scope; the bound item's state is `item.<name>`. The engine
provides `tick` everywhere and `agent_id` in transition writes and rules; an active effect binds
`intensity`, `elapsed_ticks` and `duration_remaining`. Every other spelling refuses at compile,
naming the one to write (`bar.energy`, `env.energy` and `vfs.energy` name `energy`). `tick` is a registry global like any other: it is no dependency edge
(`ENGINE_TICK`, `vfs/namespace.py`). Canonical table: `docs/config-schemas/variables.md`
("One spelling per reference").

---

## 13. Effect composition and conflict resolution

### 13.1 Why composition matters

Multiple rules may write to the same variable in the same tick:

```text
movement drains energy
sleep restores energy
low mood drains energy
hunger drains energy
panic relocates position
movement also writes position
two agents attempt to claim the same bed
```

Conflict semantics must be explicit.

### 13.2 Recommended composition modes

| Composition mode | Meaning | Example |
| --- | --- | --- |
| `overwrite` | Set target to expression result | `position = new_position` |
| `additive_delta` | Add expression as delta | `money += wage - cost` |
| `multiplicative_modifier` | Multiply current value | `health_decay *= fitness_factor` |
| `min` | Take minimum | Cap maximum access |
| `max` | Take maximum | Emergency stabilisation floor |
| `clamp` | Apply bounds after writes | Bars remain `[0,1]` |
| `priority_write` | Highest-priority writer wins | Panic relocation beats movement |
| `last_write_wins` | Later phase wins | Rare; use sparingly |
| `claim_if_free` | First valid claimant gets resource | Bed occupancy |
| `capacity_claim` | Up to N agents acquire slots | Hospital beds, queue slots |

The action-write VTC slice implements these advanced modes inside the normal
per-phase snapshot/accumulator boundary:

- `claim_if_free` writes only rows that are still free in the phase accumulator.
  Boolean rows are free when false; numeric/reference rows are free when every
  row element is negative, matching `-1` reference sentinels. Later same-phase
  claim writes therefore cannot overwrite an earlier successful claim.
- `capacity_claim` uses binary/numeric slot rows and requires `clamp` with an
  integer high value declaring the capacity of each affordance row. Both claim
  compositions are admitted only as affordance occupancy claims (below); on an
  agent row `capacity_claim` counted claims across the whole batch, one world's
  claim spending another world's capacity, and it is refused at compile.

Affordance occupancy uses the same action-write machinery with source-affordance
row targeting. `compile_vtc_affordance_occupancy(...)` resolves each
`source_affordance` to an affordance-scope row before runtime, exposes `agent_id`
as an action-batch payload expression, and applies writes scheduled in
`resolve_affordance_access_and_occupancy`, each world's claim in its own world's
row (S1: a world has one agent, so claims never contend across worlds):

- `claim_if_free` writes the world's active claimant's payload into the targeted
  affordance row of its world only when that row is still free.
- `capacity_claim` targets `[worlds, affordances, slots, ...]` storage, requires an
  integer `clamp` high value declaring capacity, and gives the world's claimant the
  first free slot of its world's row without over-allocation.

**Wiring status (2026-08-21, second pass).** Wired end-to-end (hamlet-ef6699ab2a).
`build_vtc_transition_schedule` compiles ALL action writes through
`compile_vtc_affordance_occupancy_with_phase_graph`, so any action carrying a
`source_affordance` gets its claim writes bound to that affordance's registry row.
The authoring surface is `actions.yaml`: a custom action declares `source_affordance`
plus `writes` (WriteSpec entries); claim compositions without a `source_affordance`
are rejected at parse, unknown affordances and unknown write targets are rejected at
compile. `env.step` executes the writes in `resolve_affordance_access_and_occupancy`
through the generic VTC runner. Config-in/behaviour-out coverage:
`tests/test_townlet/unit/vfs/test_occupancy_wiring.py` (two agents contending for a
capacity-1 affordance resolve deterministically through a real `env.step`).

### 13.3 Example

One custom action whose writes use three compositions across three phases. `ambulance_cost`
(a global scalar) and `occupied_by` (an affordance-scope `agent_ref`) are illustrative
variables the pack would declare. `DOCTOR` is a `default_curriculum` affordance. The claim
needs `source_affordance`, and the reference target admits only `overwrite` or
`claim_if_free`. (The design-era version also relocated the agent with a `priority_write` to
`position`. An agent's position is substrate state, not a registry variable, so a write
cannot move the agent and that write is gone.)
Include `CALL_AMBULANCE` in `curriculum.enabled_actions.custom` on each level where it is available.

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

### 13.4 Atomic update semantics

Within a phase, the compiler should distinguish:

```text
read snapshot variables
compute all writes
resolve conflicts
commit writes atomically
```

This prevents one rule from accidentally seeing another rule’s partial update unless the phase ordering explicitly allows it.

The action-write VTC path implements this as a mechanical boundary: one phase
snapshot feeds all write-mask and expression evaluation, candidate tensors are
validated against their target shape, composition resolves against a phase
accumulator, and the completed accumulator becomes visible only to the next
phase.

---

## 14. Relationship operators

### 14.1 Relationships as operator classes

Relationships can be more than simple value deltas. A relationship can:

```text
A drains B
A gates B
A delays B
A unlocks B
A masks B
A modifies B's rate
A changes B only if a threshold is crossed
A changes B only during a time window
A changes B only while action is sustained
A changes B only if another agent observes it
A changes B only if an affordance has capacity
A changes B only if a norm applies
```

### 14.2 Core relationship types

| Type | Description | Example |
| --- | --- | --- |
| `depletion` | Passive reduction over time | hygiene decays per tick |
| `modulation` | Source changes target rate | fitness modifies health decay |
| `threshold_delta` | Penalty/bonus once source crosses threshold | low satiation hits health |
| `temporal_gate` | Time controls availability | job open 09:00–18:00 |
| `capacity_gate` | Affordance use limited by occupancy | one bed user only |
| `progress_accumulator` | Multi-tick commitment | sleep progress |
| `completion_bonus` | Reward after sustained progress | work shift bonus |
| `terminal_condition` | Ends run or marks state | health <= 0 |
| `reward_component` | Adds reward term | retirement score |
| transition rule | Any declared per-tick dynamic: an observation changes social state, an action leaves a relationship/norm trace, a rule alters legality/sanction | theft witnessed by neighbour; debt, trust loss; ambulance abuse penalty — one family (`transition_rules`), no `kind` (S8, 2026-10-31) |
| `communication_event` | Message or symbol update | broadcast token |

### 14.3 Transition-rule examples

The design-era `RelationshipSpec` proposal (a `rules:` list whose entries carried `kind:` and
`reads:`) shipped as the `rules` declaration. It has no `kind`, because there is one
rule family, and no `reads`, because reads are derived. A threshold relationship between two
meters (this rule reads `health`, writes `mood` with a delta, and runs in the
threshold-cascade phase):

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
          clamp: [0.0, 1.0]
```

Transition-rule example, in the shipped `rules` grammar
(a level family with a pack default; schema `townlet.config.rules_config.RulesConfig`,
`extra="forbid"` — `condition`, `clamp`, `effect` are required-nullable
per the No-Defaults Principle; a write is masked by its target's declared scope;
the rule's reads are derived from its ASTs, and it has no `kind` — S8, 2026-10-31):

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

A rule gated on meters (the condition reads them as `health` and `mood`; one spelling
per reference, VFS round-2 S5):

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

### 14.4 Modulation rules are narrower than transition rules

Transition rules take `condition:` and any non-claim composition. The **modulation** family
does not. It is generated from the `modulations` list of the affordances declaration
(`ModulationParamConfig`: `bar`, `affordances`, `type: linear_multiplier`, `threshold`,
`min_multiplier`, `extra="forbid"`), and `compile_vtc_modulations_with_phase_graph` always
emits `condition=None` and `composition="multiplicative_modifier"`. A conditioned or
differently composed modulation therefore cannot be authored. The `NotImplementedError`
branches in `compute_affordance_multiplier` (`vtc.py:1300-1303`) are unreachable from a pack.
(Corrected 2026-10-31. The 2026-08-25 caveat here said such a modulation "compiles green and
raises at the first `env.step`"; the authoring surface no longer has the fields to reach it.)

---

## 15. Software-defined needs

### 15.1 Bars are variables, not the whole ontology

The current eight canonical bars are a stable baseline ABI for early worlds:

```text
energy
hygiene
satiation
money
mood
social
health
fitness
```

VFS allows these to be represented as config-defined variables, but the long-term design should not treat them as the only possible needs.

A need can be modelled as an ordinary variable with an abstract name. In the shipped shape:

```yaml
- id: "N_042"
  scope: "agent"
  type: "scalar"
  lifetime: "episode"
  semantic_type: "custom"
  initial_value: 0.0
  bounds: null
  readable_by: ["engine", "agent"]
  writable_by: ["engine"]
  exposed_to: ["agent"]
  normalization: { kind: "minmax", min: 0.0, max: 1.0, clip: true }
```

Its causal role (proposal only; there is no `metadata` field, and the keys below fail at
parse) would be tags such as `need`, `recurring`, `socially_visible`, `status_mediated` and
`mimetic`, a growth trigger such as `triggered_by_observation`, and a satisfaction selector
such as `displayable` / `peer_recognised`. Today that role is expressed by the rules that write
the variable (action writes, effects, transition rules), not by declared metadata.

The agent does not need to know that `N_042` means “fashion novelty” or “makeup desire”. It needs to learn:

```text
this variable grows under certain observations
this class of affordance reduces it
reduction depends on visibility
satisfaction may affect reputation
attempts cost money
norms may judge it
```

### 15.2 Need dimensions

Dynamic needs should be describable by causal dimensions rather than human labels:

| Dimension | Meaning |
| --- | --- |
| `intensity` | Current pressure |
| `growth_rate` | How fast pressure increases |
| `urgency` | How soon action is required |
| `recurrence` | Whether the need returns |
| `substitutability` | Whether multiple affordance classes satisfy it |
| `exclusivity` | Whether one agent’s satisfaction blocks another’s |
| `visibility` | Whether satisfaction is observed |
| `status_value` | Whether satisfaction affects rank/reputation |
| `social_mediation` | Whether another agent is required |
| `contagion` | Whether observing satisfaction creates similar need |
| `catastrophe_curve` | What happens if unmet |
| `dependency` | Whether satisfying it creates future reliance |
| `satisfaction_tags` | Affordance tags that can resolve it |

### 15.3 Dynamic variable strategy

There are two implementation approaches. There is no `dynamic_needs` YAML block in the current
schema; the snippets in earlier revisions of this document were design sketches, not authoring
syntax.

1. **Fixed dynamic slots:** one vector lane per causal dimension.
2. **Variable-element tokens:** an exposed profile tensor whose elements become compiled tokens.

Fixed slots make replay and checkpoint dimensions simpler. Token/set representations are more
flexible for arbitrary software-defined needs.
Option 1 is authored as one agent-scoped `vecNf` variable per causal field, with
`dims=max_slots`, so storage and observations stay shape-stable while individual slots can
represent abstract software-defined needs. (A Python factory for these declarations,
`vfs/dynamic_needs.py`, had no caller and was deleted in VFS WP6.)
Option 2 is authored through ordinary exposed profile variables. A `tensor2d` variable such
as `need_tokens` in `configs/test/token_set_smoke/variables.yaml` compiles to
`variable_element` tokens. `TokenSetEncoder` consumes the compiled roster and pools the mixed
typed set, so no dynamic-need-specific factory or parallel token layout is needed.


### 15.4 Experiment enabled by VFS

A clean research experiment:

```text
Train worlds:
    random variable names
    stable operator grammar
    varied surface affordance labels
    shared causal profiles

Test worlds:
    unseen variable names
    unseen affordance labels
    held-out relationship combinations
    same underlying operator types
```

If the agent generalises, it is learning relationship structure rather than labels.

There is no repo support for this experiment today. A test-only split checker
(`townlet.vfs.generalisation`) existed with no caller in `src/` and no pack or compiler
surface feeding it; it was deleted in VFS WP6 (2026-10-24).

---

## 16. Social-state modelling

### 16.1 From social meter to relationship graph

A scalar `social` meter can model loneliness or social deficit. It cannot fully model:

```text
I trust Alice but fear Bob.
I owe rent to the landlord.
The hospital is occupied.
My family shares food access.
This group punishes norm violations.
That agent saw me steal.
```

For small-society simulation, social state should include:

```text
agent internal social need
pairwise relationships
public reputation
group membership
group norms
institutional rules
observation / witness state
communication messages
```

### 16.2 Suggested relational variables

> **Design intent, not authorable (2026-10-31, VFS WP15).** The batch is N independent
> single-agent worlds (§5.1), and the `pair` and `group` scopes this sketch uses do not exist.
> It describes a future multi-agent world, after agents-per-world is declarable.

```yaml
variables:
  - id: "trust"
    type: "scalar"
    scope: "pair"
    range: [0.0, 1.0]
    initial: 0.5
    readable_by: ["engine", "social_model"]
    writable_by: ["vtc"]

  - id: "obligation"
    type: "scalar"
    scope: "pair"
    range: [0.0, 1.0]
    initial: 0.0
    readable_by: ["engine", "social_model"]
    writable_by: ["vtc"]

  - id: "public_reputation"
    type: "scalar"
    scope: "agent"
    range: [0.0, 1.0]
    initial: 0.5
    readable_by: ["agent", "other_agents", "social_model", "engine"]
    writable_by: ["vtc"]

  - id: "norm_legitimacy"
    type: "scalar"
    scope: "group"
    range: [0.0, 1.0]
    initial: 0.5
    readable_by: ["engine", "social_model"]
    writable_by: ["vtc"]
```

This relational set is design history: the `pair`, `message` and `group` scopes and
their extents were deleted (owner ruling S1, 2026-10-25: the batch is N independent
single-agent worlds). It returns only when agents-per-world becomes declarable.

### 16.3 Transition rules and effect labels

The VTC transition-rule compiler (`compile_vtc_transition_rules`) accepts
declarative rules at any phase of the closed graph, canonically
`after_effects`. A rule has no `kind` (the former three-valued
label changed nothing but a telemetry prefix; deleted 2026-10-31, S8) and no
authored `reads` (derived from the expression and condition ASTs). Rule-level
conditions and write-level conditions are combined before commit. A write is masked by its target's
declared scope: an agent target on each active agent's row, and a global or
affordance target in each world while that world's agent is active (S1). There is no pair scope (§5.1),
so no rule relates two agents. The former write-level `target` role annotation
(e.g. `observer -> actor`) was removed 2026-08-22 (hamlet-175bff4ed5).
Agent-scope writes use agent vectors such as `chosen_action` or derived
visibility vectors such as `was_observed`. As with other VTC writes,
`additive_delta` expressions are deltas, not post-update values.

The authoring surface is the `rules` declaration (a document whose root carries a
`rules:` wrapper; a level family with a pack default, so a level may replace the pack's
rules whole), validated at load by the no-defaults DTO `townlet.config.rules_config.RulesConfig`
(`extra="forbid"`: a stray or typo'd key fails at parse — `reads`, `kind` and the
old `social_residue:` family key included; `condition`, `clamp` and `effect` must
be set explicitly, `null` included) and compiled by the universe compiler through
`compile_vtc_transition_rules` into the transition schedule. Telemetry labels a
write `id:effect` (or `id:variable_id`). The compiler and the `after_effects` phase
are wired into `env.step`'s executed phase range;
`tests/test_townlet/integration/test_vtc_transition_schedule_runtime.py`
proves a declared rule mutates an agent-scope variable during `env.step`. No
shipped pack declares rules yet, so current scenarios still compile an empty
rule set (see §21.1, item 7).

**Composition coverage (corrected 2026-10-31, VFS WP15):** a rule write admits the 8
non-claim §13.2 composition modes (`RULE_WRITE_COMPOSITIONS` in `vtc.py`). The occupancy
claims `claim_if_free` and `capacity_claim` are action-write only (a rule has no claimant and
no source affordance); a rule naming one fails at parse. The former compile-green /
`NotImplementedError`-at-step seam is gone.

| Effect | Description |
| --- | --- |
| `trust_delta` | Increase/decrease directed trust |
| `fear_delta` | Increase/decrease directed fear |
| `obligation_create` | Create debt/favour relation |
| `obligation_discharge` | Clear debt/favour relation |
| `reputation_delta` | Change public reputation |
| `status_signal` | Emit status-bearing signal |
| `shame_signal` | Emit norm-violation signal |
| `norm_reinforce` | Strengthen perceived norm |
| `norm_violate` | Weaken or challenge perceived norm |
| `imitation_seed` | Increase chance other agents develop similar need |
| `gossip_event` | Add event to communication/rumour buffer |

### 16.4 Example: helping another agent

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

---

## 17. Migration path: hardcoded to VFS-driven environment

> **Corrected 2026-08-21.** This migration is complete. The environment is fully VFS-driven;
> the hardcoded path in §17.1 and the shadow system of Phase 1.5 were deleted. The section is
> kept as the record of what was replaced and why; per-phase status is marked below.

### 17.1 Pre-migration hardcoded observation generation (historical)

Before the cutover, `VectorizedHamletEnv` used hardcoded concatenation:

```python
def _get_observations(self):
    # Hardcoded substrate encoding
    substrate_obs = self.substrate.get_observation(...)  # 66 dims for L1

    # Hardcoded meters
    meter_values = torch.stack([
        self.meters["energy"],
        self.meters["health"],
        # ... 8 meters total
    ], dim=-1)  # 8 dims

    # Hardcoded affordance at position
    affordance_one_hot = self._get_affordance_at_position()  # 15 dims

    # Hardcoded temporal features
    time_features = torch.stack([
        self.time_sin,
        self.time_cos,
        self.interaction_progress,
        self.lifetime_progress,
    ], dim=-1)  # 4 dims

    # Concatenate (66 + 8 + 15 + 4 = 93 dims for L1)
    return torch.cat([substrate_obs, meter_values, affordance_one_hot, time_features], dim=-1)
```

Problems:

- Observation dimension calculation is scattered.
- Checkpoint compatibility is hard to verify.
- Adding/removing observations requires code changes.
- Dependency tracking is unclear.
- Observability curriculum is harder to configure.

### 17.2 Shipped token observation generation

The compiler emits a `TokenSpec` and the runtime constructs one `TokenObservationEncoder` from
it. Engine token publishers fill compact dynamic rows; the input assembler attaches immutable
compiled context at the network boundary. A simplified call shape is:

```python
token_spec = compiled_level.token_spec
encoder = TokenObservationEncoder(token_spec, publishers, device)

context = TokenPublishContext(
    positions=positions,
    vision_range=curriculum.vision_range,  # declared null under global vision
    # meter, affordance, item, effect and variable state omitted here
)
observations = encoder.encode(num_agents, context)
assert observations.shape[1] == token_spec.total_dims
```

The publishers use `substrate.visible()` for presence and `substrate.egocentric_delta()` for
relative position payloads. Registry-owned state remains governed by VFS access control and
compiled transition scheduling; exposure into the agent observation occurs through compiled
token slots rather than a second observation-field path.

### 17.3 Migration strategy

#### Phase 1.5: Parallel/shadow systems — completed, then dismantled

1. Keep current hardcoded observations in production.
2. Add VFS observation generation as a shadow system.
3. Compare outputs for equivalent configs.
4. Validate dimension compatibility.
5. Run training experiments with both systems.
6. Store observation schema hash in telemetry.

#### Phase 2.0: Initial compiler integration — completed

1. Replace hardcoded observation generation with VFS.
2. Compile simple action writes.
3. Keep old meter update logic for non-action world physics.
4. Run equivalence tests.

#### Phase 2.1–2.3: Transition unification — completed (rewards are the level's compiled reward program; the compiled reward-component rules were deleted 2026-10-24, §11.4)

1. Move passive depletion into VTC.
2. Move cascades and modulations into VTC.
3. Move temporal gates and multi-tick progress into VTC.
4. Move terminal conditions and reward components into VTC.

#### Phase 2.5: Optimisation and cutover — largely completed (kernels scripted, fallbacks deleted, benchmark guardrail in place)

1. Profile registry get/set overhead.
2. Cache static observation fields.
3. JIT compile hot transition paths. Current scripted kernels cover generated passive
   depletions, threshold cascades, linear modulations, terminal checks, and masked
   action-write commits.
4. Benchmark against hardcoded baseline.
5. Delete old imperative paths after equivalence is proven. Generated transition interpreter
   fallbacks are removed; equivalence evidence remains as tests.

#### Phase 3+: Social/relational expansion — storage landed, wiring open (§5.1, §16.3)

1. Add pair/group/affordance/zone scopes. Only `affordance` survives; pair/group/zone (and message) were deleted (VFS WP2, WP15) until agents-per-world is declarable.
2. Add social residue rules. **Done 2026-08-22**: authorable via pack-root `transition_rules.yaml` (§16.3).
3. Add communication variables.
4. Add dynamic needs or variable-token observations.

---

## 18. Provenance, hashes, and run identity

### 18.1 Why VFS must be hashed

Brain as Code already treats a mind as a snapshot plus compiled cognitive graph. VFS must participate in the same provenance boundary.

Changing any of these can change behaviour:

```text
variable definitions
variable scopes
read/write permissions
observation exposures
normalisation rules
action definitions
compiled transition phases
relationship rules
terminal conditions
reward components
```

Even with identical neural weights, these are different experimental objects:

```text
same weights + health exact
same weights + health noisy
same weights + health hidden
same weights + money visible
same weights + money hidden
```

### 18.2 Recommended hashes

| Hash | Contents | Purpose |
| --- | --- | --- |
| `variable_schema_hash` | Variable definitions: scopes, types, shapes, lifetimes, initializers, permissions, exposure and normalization | State ABI identity |
| `token_type_schema_hash` | Token payload schemas and closed vocabularies | Token-network transfer compatibility |
| `layout_hash` | Token capacities, bindings and compact layout | Flat-reader checkpoint compatibility |
| `action_schema_hash` | Action IDs, names, masks, dependencies | Policy/action-space compatibility |
| `transition_graph_hash` | Compiled rules, phases, expressions, composition | World physics identity |
| `vfs_hash` | Combined VFS schema + observation + action + transition hashes | VFS identity |
| `run_hash` / `cognitive_hash` extension | Brain configs + world configs + VFS hash | Mind-in-world identity |

Initial values are part of the state ABI (corrected 2026-10-31). `variable_schema_hash`
hashes every registry variable's `id`, `type`, `scope`, `dims`, `shape`, `lifetime`,
`semantic_type`, `initial_value`, `initial_value_mode`, `initial_value_params`, access lists and
complete `normalization` (`_canonical_variable_entry`, `vfs/schema_hashes.py:386-411`). Every
item-profile variable contributes its `initial_value`, access lists and normalization as well
(`canonical_variable_schema`, `schema_hashes.py:53-86`). Changing an initial value therefore
moves `variable_schema_hash` and `vfs_hash`. The expression is identity too, through
`expression_schema_hash` (`canonical_expression_schema`). The 2026-08-24 audit finding that
stood here ("not the `default`/initial value", citing `schema_hashes.py:140-150`) described an
earlier version of the hash.

### 18.3 Snapshot layout

Recommended run bundle:

```text
configs/<run_name>/
  actions.yaml
  brain.yaml
  environment.yaml
  experiment.yaml
  items.yaml
  stratum.yaml
  variables.yaml            # the one required variables declaration
  effects.yaml
  levels/<level_name>/
    curriculum.yaml
    bars.yaml
    affordances.yaml
    drive.yaml
    training.yaml
    items.yaml              # optional level appearance state
  rules.yaml
  cognitive_topology.yaml
  agent_architecture.yaml
  execution_graph.yaml
```

Snapshot:

```text
runs/<run_name>__<timestamp>/
  config_snapshot/
    actions.yaml
    brain.yaml
    environment.yaml
    experiment.yaml
    items.yaml
    stratum.yaml
    variables.yaml
    effects.yaml
    levels/
    rules.yaml
    cognitive_topology.yaml
    agent_architecture.yaml
    execution_graph.yaml
  compiled/
    observation_spec.json
    action_spec.json
    transition_graph.json
    hashes.json
  checkpoints/
  telemetry/
  logs/
```

### 18.4 Resume rule

Resume must use checkpoint snapshot and compiled specs, not mutable live configs.

If any VFS component changes, the run is a fork, not a continuation.

The shipped gate (verified 2026-08-25): both checkpoint consumers — `DemoRunner` (training
resume) and `LiveInferenceServer` (serving) — route through the shared
`assert_checkpoint_identity()` (`training/checkpoint_utils.py:224`), which composes the
format-version check, `assert_checkpoint_vfs_hash()` (`:197`), the dimension/field-UUID/
`drive_hash`/`brain_hash`/per-level content-hash checks, and the `primary_level` equality
check. Every identity mismatch, `vfs_hash` included, fails loudly with no override.

---

## 19. Testing and validation

### 19.1 Existing Phase 1 tests

Unit tests:

```bash
# Schema validation
uv run pytest tests/test_townlet/unit/vfs/test_schema.py -v

# Registry operations
uv run pytest tests/test_townlet/unit/vfs/test_registry.py -v

# Observation builder
uv run pytest tests/test_townlet/unit/vfs/test_observation_builder.py -v

# Dimension regression (critical)
uv run pytest tests/test_townlet/unit/vfs/test_observation_dimension_regression.py -v
```

Integration tests:

```bash
# End-to-end pipeline
uv run pytest tests/test_townlet/integration/vfs/test_variable_to_observation_flow.py -v

# Runtime evaluation
uv run pytest tests/test_townlet/integration/test_vfs_runtime_evaluation.py -v

# Full VFS suite
uv run pytest tests/test_townlet/unit/vfs/ tests/test_townlet/integration/vfs/ -v
```

### 19.2 VTC tests

> **Corrected 2026-08-21.** The file names previously listed here were the planned names;
> the suites landed under different names. The commands below are the ones that exist.

Compiler and expression tests:

```bash
uv run pytest tests/test_townlet/unit/vfs/test_expression_integration.py -v
uv run pytest tests/test_townlet/unit/vfs/test_expression_spatial.py tests/test_townlet/unit/vfs/test_expression_temporal.py tests/test_townlet/unit/vfs/test_expression_noise.py -v
uv run pytest tests/test_townlet/unit/vfs/test_vfs_evaluator.py -v
uv run pytest tests/test_townlet/unit/vfs/test_transition_graph.py tests/test_townlet/unit/vfs/test_phase_graph_truth.py -v
uv run pytest tests/test_townlet/unit/vfs/test_vtc_action_writes.py -v
```

Per-domain VTC rule tests (these carry the equivalence coverage):

```bash
uv run pytest tests/test_townlet/unit/vfs/test_vtc_passive_depletions.py tests/test_townlet/unit/vfs/test_vtc_threshold_cascades.py tests/test_townlet/unit/vfs/test_vtc_modulations.py -v
uv run pytest tests/test_townlet/unit/vfs/test_vtc_affordance_gates.py tests/test_townlet/unit/vfs/test_vtc_interaction_progress.py -v
uv run pytest tests/test_townlet/unit/vfs/test_vtc_terminal_conditions.py tests/test_townlet/unit/vfs/test_vtc_reward_components.py -v
uv run pytest tests/test_townlet/unit/vfs/test_vtc_passive_dynamics_equivalence.py -v
```

Provenance tests:

```bash
uv run pytest tests/test_townlet/unit/vfs/test_schema_hashes.py -v
uv run pytest tests/test_townlet/integration/test_checkpointing.py tests/test_townlet/integration/test_content_hash_checkpoint_guard.py -v
```

Multi-agent tests:

```bash
uv run pytest tests/test_townlet/unit/vfs/test_wp15_scope_surface.py -v
uv run pytest tests/test_townlet/unit/vfs/test_vtc_affordance_occupancy.py -v
uv run pytest tests/test_townlet/unit/vfs/test_vtc_transition_rules.py -v
uv run pytest tests/test_townlet/integration/test_l5_multi_agent_config.py -v
```

### 19.3 Behavioural equivalence tests

When migrating old environment logic into VFS/VTC, preserve legacy behaviour unless explicitly changing it.

Test pattern:

```text
Given same initial state
and same action sequence
and same config pack
old imperative engine and VTC engine should produce equivalent:
    variables
    rewards
    done flags
    legality masks
    telemetry-critical events
within tolerance
```

Equivalence should cover:

- base depletion,
- cascade order,
- health decay modulation,
- multi-tick progress,
- operating-hour masks,
- affordability failure,
- hospital/doctor/ambulance effects,
- terminal conditions,
- lifecycle and retirement semantics.

### 19.4 Property tests

Useful invariants:

```text
normalised variables stay in range after clamp
terminal agents do not continue changing unless explicit post-terminal mode is enabled
unauthorised reads fail
unauthorised writes fail
observation dimensions match spec
compiled and interpreted expressions agree
transition graph hash changes when rule order changes
same snapshot gives same schema hashes
capacity_claim never over-allocates affordance capacity
```

### 19.5 Performance benchmarks

```python
# Benchmark registry access
def benchmark_registry_get(registry, iterations=10000):
    start = time.time()
    for _ in range(iterations):
        value = registry.get("energy", reader="agent")
    elapsed = time.time() - start
    print(f"Registry get: {elapsed / iterations * 1e6:.2f} µs/call")

# Benchmark observation generation
def benchmark_observation_generation(env, iterations=1000):
    start = time.time()
    for _ in range(iterations):
        obs = env._get_observations()
    elapsed = time.time() - start
    print(f"Observation generation: {elapsed / iterations * 1e3:.2f} ms/call")
```

Additional VTC benchmarks:

```python
def benchmark_transition_step(env, iterations=1000):
    start = time.time()
    for _ in range(iterations):
        actions = env.sample_actions()
        env.step(actions)
    elapsed = time.time() - start
    print(f"VTC env.step: {elapsed / iterations * 1e3:.2f} ms/call")
```

Implemented guardrail:

```bash
uv run pytest tests/test_townlet/performance/test_vtc_kernels.py -q
```

This compares the eager threshold-cascade kernel against the equivalent hardcoded tensor equation
and fails if eager execution exceeds the configured tolerance (`EAGER_KERNEL_TOLERANCE = 1.50`).

---

## 20. Best practices

### 20.1 Checkpoint compatibility

Always run dimension regression tests before committing variable or exposure changes:

```bash
uv run pytest tests/test_townlet/unit/vfs/test_observation_dimension_regression.py -v
```

If tests fail:

- fix the variable/exposure change,
- create a new config version and treat existing runs as forks,
- or document the intentional breaking change and update all in-repo references.

### 20.2 Stable IDs

Do not rename variable IDs casually. A rename is usually a schema break.

Use:

```yaml
id: "satiation"
label: "Food level"
```

Rather than treating `id` as presentation text.

### 20.3 Types

Prefer compact and semantically correct types:

```yaml
# Good: integer coordinates for grid positions
- id: "grid_position"
  type: "vec2i"
  dims: 2

# Less good: float vector for discrete coordinates
- id: "grid_position"
  type: "vecNf"
  dims: 2
```

Suggested type set:

```text
scalar
bool
int
categorical
vec2i
vec2f
vecNf
one_hot
mask
matrix
```

### 20.4 Access control

Only grant required permissions.

Use role-specific readers/writers:

```text
agent
other_agents
engine
vtc
renderer
world_model
social_model
ethics_filter
panic_controller
doctor_role
auditor
```

Avoid broad permissions such as `*` except in debug tooling.

### 20.5 Observation dimensions

Treat observation dimensions as an ABI.

Any change to field count, order, shape, or normalisation must be considered checkpoint-relevant.

### 20.6 Transition rule safety

- Use a closed DSL.
- Reject unknown functions.
- Reject circular dependencies.
- Require explicit composition mode.
- Require explicit transition phase.
- Hash compiled graphs.
- Prefer debug-mode runtime assertions until the compiler matures.

### 20.7 Social effects

Social effects should not be hidden inside action handlers.

Prefer explicit rules (`rules.yaml`):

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

This keeps social meaning inspectable and teachable.

### 20.8 Derived features

Do not store every computed quantity as authored state. Declare a derived observation as an
expression variable (§4.2); its reads are derived and the evaluator recomputes it each tick.
`FeatureDef` was never built.

Store state when it must persist or be authoritative. Derive features when they are observation conveniences.

### 20.9 Extension recipes

Condensed from the archived implementation overview
(`archive/vfs-current-implementation.md`, "How To Extend VFS Safely"), with the current
caveats bound in:

**Add authored state:** use the canonical `variables.declarations` roster with explicit
`id`, `scope`, `type`, `lifetime`, `semantic_type`, `bounds`, `exposed_to` and initialization.
Add `expression` for supported global/agent derived state, and `profile` for item state.
Declare `readable_by` (`[engine]` or `[engine, agent]`) and `writable_by`
(`[engine]` or `[]`) explicitly. Exposure requires agent-read permission.
See [the current variable schema](../config-schemas/variables.md) for validation and consumer limits.

**Add a new transition rule family** (`vtc.py`): compile source config into immutable
`CompiledVTC...` records with parsed expression ASTs; sort by
`TransitionPhaseGraph.sort_key()`, priority, stable tiebreaker; execute with
read-snapshot/commit-batch phase semantics (§13.4); include the family in
`canonical_transition_graph_schema()` / `compute_transition_graph_hash()`; test compilation,
execution, hash movement, and failure modes. Refuse unsupported rule shapes at **compile**
time — §14.4 and §16.3 document the two families that currently get this wrong.

**Add runtime dynamic variables**: not supported. Variables are fixed at compile time; the
registry's gated add/remove mode had no authoring reach and was deleted in VFS WP6.

---

## 21. Known limitations

### 21.1 Phase 1 limitations

1. **Remaining VTC coverage gaps.** Profile reads, action writes, passive dynamics, cascades,
   temporal gates, interaction progress, rewards, terminal checks, occupancy/contention, and
   transition rules now run through VFS/VTC components. Remaining gaps are action-write
   type/shape validation depth, telemetry side-effect compilation, and dynamic variables.
   Relational exposure and message communication wait on agents-per-world (the `pair` and
   `message` scopes were deleted, S1, 2026-10-25).
2. **Manual observation generation — discharged** (struck 2026-08-25, pass 3). This item
   predated the cutover in §17: observation construction is driven entirely by the compiled
   `observation_spec` through `ObservationEncoder._get_observations` (§8.1, §17.2); no
   hand-written registry read/concatenate path remains.
3. **Partial write validation.** `WriteSpec` expressions are parsed and executed for action
   writes, but full write-path type/shape validation is still incomplete.
4. **Compile-time write-shape validation is still missing** (narrowed 2026-08-25). The runtime
   half of this item is discharged: `set_engine_value()` now enforces the declared element
   shape for every variable (`hamlet-d970ef83f0`, §7.2), so storage can no longer drift from
   the declared schema. What remains is that VTC write expressions are validated mid-phase
   against phase-snapshot shapes only (`vtc.py:504-513`); a mis-shaped candidate now fails
   loudly at the commit boundary rather than at compile (§7.4).
5. **No relational scopes.** The batch is N independent single-agent worlds (§5.1); `pair`
   and `message` were deleted in VFS WP15. Transition rules (formerly social residue) compile
   as VTC programs over agent, global and affordance state.
6. **No dynamic variables.** Variables are fixed at compile time. The registry's gated
   `dynamic_variable_mode` had no config surface and was deleted in VFS WP6 (2026-10-24).
7. **Transition rules are authorable but not yet authored.** Rules are declarable in
   the `rules` declaration (no-defaults DTO, 2026-08-22, hamlet-84cf93a1b9; family
   renamed and `reads`/`kind` deleted 2026-10-31, S8; a level family with a pack default since
   2026-12-08), compile
   into the transition schedule, and mutate agent-scope variables
   during `env.step` (proven config-in/behaviour-out). No shipped pack declares rules yet.
   Group, pair and message scopes are deleted (S1, 2026-10-25).
8. **Modulation has a narrow fixed shape.** The 2026-08-24 audit's runtime seam is no
   longer reachable: the modulation authoring surface carries no `condition` or composition,
   and the compiler fixes both (§14.4, corrected 2026-10-31). The rule-write claim
   compositions fail at parse (§16.3).

### 21.2 Design risks

| Risk | Mitigation |
| --- | --- |
| Compiler becomes too permissive | Small closed DSL, no arbitrary Python |
| Observation ABI churn breaks checkpoints | Schema hashes and dimension regression tests |
| VFS overhead slows training | JIT, caching, batched reads, compiled transition graph |
| Dynamic variables break network shapes | The compiler fixes token capacities; compact dynamic rows are expanded per type only at the token-network projection boundary |
| Meaning becomes hidden in config complexity | Telemetry labels, rule IDs, documentation, visual rule inspector |
| BAC naming collision | Use VTC for compiler; reserve BAC for Brain as Code |

---

## 22. Future enhancements

### 22.1 Dynamic variables

Variables that can be added, removed, activated, or deactivated during runtime.

Use cases:

- new needs induced by observation,
- diseases or injuries,
- debts and obligations,
- temporary goals,
- rumours,
- event memory,
- institutional states.

### 22.2 Hierarchical scopes

Nested scopes:

```text
world → zone → institution → group → household → agent → private
```

This supports richer social and spatial simulations.

### 22.3 Variable versioning

Track schema evolution:

```yaml
id: "energy"
schema_version: "1.2"
previous_ids: []
compatible_with: ["1.1"]
```

### 22.4 Observation caching

Cache derived features that are expensive but stable across ticks or phases.

### 22.5 Multi-agent communication

Not authorable. The `message` scope and `append_event` were deleted in VFS WP15 (§5.1): they
stored a sender's own buffer with no addressee and no reader. Communication returns with the
multi-agent world design, as addressed delivery plus a reader.

### 22.6 Intrinsic reward shaping

Track novelty, curiosity, uncertainty, and exploration through VFS-visible or VFS-private state.

### 22.7 Curriculum progression

Gradually expose variables:

```text
L1: exact meters
L2: local spatial observations
L3: time and progress
L4: zone summaries
L5: other-agent positions and occupancy
L6: messages and inferred relationship features
```

### 22.8 Visual rule inspector

A developer tool that renders:

```text
variables → rules → writes → token publishers → telemetry
```

This would make VFS teachable and debuggable.

---

## 23. Resources

### Documentation

- `internal/docs/architecture-archive/vfs-current-implementation.md` — implementation overview, accurate
  per the 2026-08-24 audit except its access-control and `agent_private` claims
- `internal/docs/architecture-archive/REVIEW-2026-08-24-vfs-implementation-vs-spec.md` — the two-auditor
  claim-by-claim verdict tables behind this document's §5/§6 caveats
- `docs/config-schemas/variables.md` — current canonical variable authoring contract
  introduced by declaration-store Cut B
- `internal/docs/archive-2025/plans/archive/vfs_uplift/2025-11-18-items-and-vfs-profiles.md`
- `internal/docs/archive-2025/plans/archive/vfs_uplift/master_requirements.md`
- `CLAUDE.md` VFS section
- `Townlet v2.5: Universe as Code`
- `Townlet v2.5: Brain as Code`
- `Hamlet Training Levels - Formal Specification`

### Code

- `src/townlet/config/variables_config.py`
- `src/townlet/universe/declarations.py`
- `src/townlet/config/rules_config.py`
- `src/townlet/universe/raw_configs_v21.py`
- `src/townlet/universe/compilers/vfs.py`
- `src/townlet/universe/compilers/observation.py`
- `src/townlet/universe/compiled.py`
- `src/townlet/vfs/schema.py`
- `src/townlet/vfs/semantic_type.py`
- `src/townlet/vfs/registry.py`
- `src/townlet/vfs/namespace.py`
- `src/townlet/universe/dto/token_spec.py`
- `src/townlet/environment/token_publishers.py`
- `src/townlet/vfs/profiles.py`
- `src/townlet/vfs/evaluator.py`
- `src/townlet/vfs/vtc.py`
- `src/townlet/vfs/vtc_kernels.py`
- `src/townlet/vfs/transition_schedule.py`
- `src/townlet/vfs/schema_hashes.py`
- `src/townlet/vfs/transition_graph.py`
- `src/townlet/environment/action_config.py`
- `src/townlet/environment/observation_encoder.py`
- `src/townlet/training/checkpoint_utils.py`

### Tests

- `tests/test_townlet/unit/vfs/`
- `tests/test_townlet/unit/config/test_variables_dto.py`
- `tests/test_townlet/unit/universe/test_canonical_variable_compilation.py`
- `tests/test_townlet/unit/universe/test_item_profile_compilation.py`
- `tests/test_townlet/unit/universe/test_evaluation_marks.py`
- `tests/test_townlet/integration/test_vfs_runtime_evaluation.py`
- `tests/test_townlet/integration/test_item_vfs_observations.py`

### Reference configs

- `configs/default_curriculum/variables.yaml` — includes the authored `day_phase` clock
- `configs/reference/model_pack/variables.yaml`
- `configs/simple/variables.yaml`
- `configs/aspatial_test/variables.yaml`
- `configs/test/token_set_smoke/variables.yaml` — a `tensor2d` exposed as `variable_element` tokens
- `configs/test/items_smoke/variables.yaml` — item profiles
- `configs/static_epistemic_access/variables.yaml` — hidden engine-only state beside exposed state

---

## 24. Revised success criteria

### 24.1 Phase 1 success: achieved

- VFS schema definitions implemented.
- Variable registry implemented.
- Observation spec builder implemented.
- ActionConfig dependency tracking implemented.
- VFS regression tests cover schema definitions, runtime storage, observation generation, action write compilation, checkpoint dimensions, and integration flows.
- All five current curriculum configs dimension-validated.

### 24.2 Phase 1.5 success: achieved (shadow system since deleted)

- VFS observations run in shadow mode.
- VFS and hardcoded observations match for equivalent configs.
- Observation schema hash appears in telemetry.
- No training regression from VFS observation generation.

### 24.3 Phase 2 success

- VTC compiles simple action expressions.
- Type and shape errors are caught before runtime.
- Multiple writes to the same variable require explicit composition.
- Compiled action execution matches old imperative action execution.
- Transition graph hash is stored in run metadata.

### 24.4 Phase 2.5 success

- Passive depletion, cascades, temporal rules, multi-tick progress, terminal checks, and rewards can be run through VTC.
- Old imperative update paths are deleted; equivalence evidence remains as tests, not runtime compatibility branches.
- Performance is within acceptable tolerance of the hardcoded baseline.

### 24.5 Phase 3 success

- Pair, affordance, zone, and group scopes exist. *(Superseded 2026-10-31: `affordance` exists; `pair`, `zone` and `group` were deleted and return only when agents-per-world is declarable.)*
- Multi-agent occupancy and contention compile through VTC.
- Social residue rules can update trust, obligation, reputation, and norm variables.
- L5 multi-agent worlds can be configured without bespoke environment rewrites.

### 24.6 Phase 4 success

- Dynamic need variables or variable-token observations exist.
- Agents can train on abstract software-defined needs.
- Held-out variable names / affordance labels can be used to test generalisation over causal structure.

---

## 25. Conclusion

VFS Phase 1 is a strong foundation for declarative RL environment configuration. It already delivers typed variable schemas, registry-backed state, access control, observation-spec generation, action dependency tracking, compiled profile read evaluation, initial action-write execution, dimension regression, and integration tests.

The key architectural refinement is to treat VFS not merely as an observation system but as the **state and transition ABI** for Townlet.

The next major step should complete the VFS Transition Compiler so all declared relationships between variables compile into safe, efficient tensor operations. Action writes are the first implemented write-path slice, but the complete system should eventually compile passive dynamics, cascades, temporal gates, interaction progress, occupancy, social residue, terminal conditions, and reward logic.

The strongest long-term interpretation is:

```text
Universe as Code declares the society.
VFS declares its typed state, visibility, and observation/action ABI.
The VFS Transition Compiler executes the society’s relationships.
Brain as Code defines the minds that learn inside it.
```
