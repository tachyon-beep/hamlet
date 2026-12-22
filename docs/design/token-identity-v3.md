# Token identity: build spec (v3)

**A44 update, 19 December 2026.** The original v3 specification and its
measurements describe the pin below. [Section 2.4](#24-items-and-agents) records
the current group keys, selector and member join. It supersedes P4, the old
`item_profile` and `affordance` key vocabulary in §2.1 and the original
dynamic-table and trait assumptions elsewhere. See [VFS §9](../architecture/VFS.md#9-variable-groups-and-instancing)
for the storage and observation contracts.

**Status, 13 Dec 2026.** Built in PR #121 (12 Dec): learned identity keyed by declaration, the
per-level twin rule and its stamps, effect tables, traits and keyed transfer. Kept here as the
build spec. Rulings made after it was written supersede it where they differ (decisions log:
[OPEN_QUESTIONS](../architecture/OPEN_QUESTIONS.md), group G and 13 Dec):

- **A:** a recurrent set brain with `slot_identity: none` compiles twins, with warning R6 and a
  `history_only` stamp, as §4.2 says; the fallback in §4.1 and §4.2 does not apply.
- **B:** on a linear row encoder under mean pooling, the `sums_only` stamp fires whenever report
  R1 fires, per token type with two or more value-carrying slots.
- **D:** traits are one root mapping per family, `traits: {role: [entity, ...]}` (`traits: {}`
  when none), replacing §3.1's per-entity list.
- **Item join, §2.4 (q53a, built in 0.2.1).** Use `item_slot` on an item token to match
  `owner_slot` on that item's state rows. The item's `owner_slot` describes its holder.
- **Effect association (token 2.2).** An effect can publish an authorised
  [subject coordinate](../config-schemas/effects.md#subject_disclosure-required)
  for a visible item or affordance. Each world has its own association.
- **Structure (q30, built in 0.2.1).** The per-cell examples below predate
  [blocked regions](../architecture/STRATA.md#74-walls-and-the-structure-token). A learned
  whole-region identity is keyed by the complete set of cells. With
  `structure_disclosure: local`, learned keys identify the order of visible fragments.

Pin: `/home/john/hamlet/.claude/worktrees/id-design` at `edae10bd2d3`. v1 and v2 are unchanged
and are cited here only for evidence tables. The dated updates take precedence.

Labels: **[measured]** run here, CPU, real `TokenSetEncoder`; **[read]** read in the source at
the pin; **[inferred]** reasoned, not run; **[unmeasured]**; **[judgement]**.

## 0. What the lane builds

1. **Learned identity keyed by declaration.** `slot_identity: learned` gives one embedding per
   declared thing (variable, affordance, effect, blocked cell), not per slot index, and transfer
   carries it by key.
2. **Traits.** A designer names roles (`traits: [...]`) in `variables`, `effects` and
   `affordances` and lists them on each entity. Each trait is one learned vector per token type,
   read by every `token_set` brain, carried between packs by name.
3. **One rule per brain** for things declared alike (§4), with a warning in place of a refusal
   where a separation would do nothing, and a **degraded-run stamp** in every record a comparison
   reads (§5).
4. **`check()` reports** for what a brain cannot bind, near-twins and anonymous affordances (§6).

Rulings this spec implements: S11 (traits now; linear + mean warns and refuses only inert
separations; 373 moved for always-present twins on that brain), S12 / entry 705 (the stamp), S13
(N20 moved for the static, categorical half: affordance traits), 666 extended to the recurrent
templates. P4 stands: no item-type facts and no item traits.

### 0.1 Closure table

| Item | Where closed | Test, mutant |
|---|---|---|
| Ruling 1, traits first-class | §3 | T12–T15 |
| Ruling 2, linear + mean | §4 | T1, T6 |
| Ruling 3, affordance traits | §3.1, §3.3 | T13 |
| Ruling 4, recurrent templates | §9 | T10 |
| Ruling 5, degraded stamp | §5 | T11 |
| X1 steps, tests, movers, migration for traits | §9, §10, §11, §12 | |
| X2 affordance traits against N20 | ruled S13; §3.1 | |
| S-T1 traits inert on linear + mean | §4.3: report R5, not a refusal; `learned` still refused when inert | T6 |
| S-T2 R1–R3, T1 and refusal texts know traits | §6, §7, T1 | T1, T8 |
| S-T3 membership in `canonical_observation_schema` | §3.5: only when a published token carries a trait | T9 |
| S-T4 a parameter only for published traits; `clip_grad_norm_` | §3.4, §11 | T13 |
| S-T5 roster report trait fields | §2.3 | T15 |
| S-v2-1 `parse_filler_ref` | §2.1: `filler_ref` untouched; keys are a separate derived product | T7 |
| S-v2-2 partly carried tables; the raw path | §2.3 | T3, T4 |
| S-v2-3 R2 as a distance with explicit scope | §6 R2 | T8 |
| S-v2-4 T9, T2, T1 mutants | §10 (rewritten; what was wrong is stated per test) | |
| Note: effect selector plumbing | §2.2 | T2 |
| Note: R1's divisor | §6 R1 | T8 |
| Note: docs row after the 373 move | §8 | |
| Note: many-to-one offset | §3.6, §8, §11 | |
| New gap 1: `[TOKEN-IDENTITY]` under `none` per brain; recurrent measured | §4, §13 | T1, T6 |
| New gap 2: item and agent instances | §2.4 | T3 |

### 0.2 Needs another ruling

Four points. The lane can start without them: A is one row of step 2, B one predicate of step
3, D one DTO shape in step 5.

- **A. Recurrent `token_set` + `none` with twins (§4.2).** Effect E: such a level compiles with
  a warning and a stamp. P: entry 373, which S11 moved only for linear + mean. Measured (§13):
  the brain does recover the binding from history. Against `learned` on the same shape it
  is 1.25× slower on linear + attention (5 of 5 seeds) and 10.5× slower on interaction_mlp + mean
  (3 of 5 seeds in the budget). Spec'd as warn + stamp (the coordinator's reading of
  "refuse only inert"); the fallback is "keep refusing", one branch and one test row.
- **B. Stamp scope on linear + mean (§5.1).** As ruled, the stamp fires for always-present
  twins. Measured (v1 M5): linear + mean cannot tell which token holds which value for **any**
  two tokens, twins or not. An unstamped linear + mean run with distinct variables is degraded
  in the same way. Spec'd as ruled; my pick is to stamp every linear + mean level on which R1
  fires. One predicate.
- **D. The entity `traits` field is conditionally required (§3.1).** Effect E: an entity omits
  `traits` when its family's vocabulary is empty and must write it otherwise. P: the No-Defaults
  rule and its lint, which see `tuple[str, ...] | None = None` as a default (CLAUDE.md lists
  "field made Optional that should be required" as an antipattern), so `.defaults-ratchet` rises
  by 3. Options: (i) as spec'd, three whitelist entries; absence has exactly one legal meaning
  and is refused whenever it could mean anything else; (ii) required on every entity in every
  pack, `traits: []` on each of several hundred declarations; (iii) no entity field: the root
  becomes a mapping, `traits: {burned_by_moving: [fuel, reserve_fuel]}`, `traits: {}` when none,
  which needs no Optional and no E4/E5 but moves a thing's roles away from its declaration.
  Spec'd as (i), the shape v2 §9 was ruled on.
- **C. Notice, no action asked.** A profile that exposes no variable is invisible to every
  brain: the `item` token carries no profile fact (§2.4). That is P4's gap, restated because the
  question was asked.

## 1. Terms

- **Twin group:** same-type tokens whose static payloads are equal **and** whose trait sets are
  equal.
- **Binding brain:** a `token_set` encoder with `row_encoder.mode: interaction_mlp` or
  `aggregator.type: attention`. **Linear + mean** is the one `token_set` encoder that is not.
- **Recurrent:** `memory.type: lstm`.
- **`presence_varies(slot binding, level)`**, per slot binding:
  - a dynamically bound slot (`effect`, `item`, `agent`: by `TOKEN_TYPE_FILLER_KIND`, no type
    names in the predicate): always;
  - an item-profile variable row: always. It is present exactly when its owner item slot is
    occupied by that profile and visible [read: `environment/token_publishers.py:936-946`];
  - an `affordance`, `structure` or affordance-scope variable row: when the level declares
    `active_vision: partial`;
  - every other variable row, and `self`: never.

## 2. Learned identity, keyed by declaration

### 2.1 Keys

`filler_ref` does not change. `parse_filler_ref` has four callers that split `id[n]` into an id
and an integer [read: `observation_encoder.py:166`, `token_publishers.py:813, 985, 1157`]; v2's
`id[<affordance name>]` would have broken them (S-v2-1). `layout_hash` therefore moves nowhere.

A new derived product per level, `identity_keys: {token type: tuple[IdentityKey, ...]}`, built
beside the slot bindings in `universe/dto/token_spec.py`, serialised with the level and
recomputed on load (`require_product`, as `token_advisories` is). It enters no hash.

`IdentityKey` is a frozen dataclass, not a string:

| Field | Values |
|---|---|
| `kind` | `variable`, `affordance`, `effect`, `structure`, `self` |
| `name` | variable id; affordance name; effect id; `""` for `self`; the cell's coordinates joined by `,` for `structure` |
| `element` | element index of a tensor variable; `0` otherwise |
| `owner_kind` | `none`, `item_profile`, `affordance` |
| `owner` | profile name; affordance name; `""` |

| Token | Key | Rendered in reports |
|---|---|---|
| scalar variable | `(variable, id, 0, none, "")` | `energy` |
| tensor element | `(variable, id, i, none, "")` | `grid[3]` |
| item-profile row, **every owner slot** | `(variable, id, i, item_profile, profile)` | `default_item:charge` |
| affordance-scope row | `(variable, id, 0, affordance, affordance name)` | `yield_amount@EAT` |
| affordance | `(affordance, name, 0, none, "")` | `EAT` |
| blocked cell | `(structure, "3,4", 0, none, "")` | `cell 3,4` |
| effect catalog entry | `(effect, id, 0, none, "")` | `poison` |
| self | `(self, "", 0, none, "")` | `self` |

A structured key removes the collision between `id[3]` (element 3) and an affordance-scope row,
and leaves `owner_kind` open for a later `agent` owner (§2.4).

### 2.2 Tables

- `encoder.slot_embeddings.<type>` becomes `[distinct keys of that type, width]`, zero-initialised
  with no RNG draw, injected where it is today (inside the interaction MLP before its
  activation; after the projection for a linear row encoder).
- A non-persistent buffer `_slot_key_index_<type>` (`[capacity]`, long) maps each slot to its key
  row. The embedding of slot `s` is `table[key_index[s]]`.
- **On every shipped `token_set` level the distinct keys equal the capacity, one per slot**
  [measured: `keycheck.py`, all 17 levels, every static type], so the table has today's shape
  and name and the gather returns today's rows. Captures are EQUAL [inferred from that: no
  parameter, RNG draw or value changes]. The only many-to-one keys are item-profile rows, and
  the only exposed item-scope variable at the pin is in `test/items_smoke`, a `flat_mlp` pack
  [measured by grep].
- **Effects.** Under `learned` the `effect` type gets a table `[catalog entries, width]` under
  the same `ParameterDict`, key `effect`. **Selector plumbing** (the 706 note):
  `TokenInputAssembler` already reads the compact `context_index` lane and validates it before
  the catalog gather [read: `agent/token_input.py:50-98`]. It gains
  `context_indices(type_name, dynamic_rows) -> LongTensor [batch, capacity]`, returning the
  indices that gather used, with absent rows as 0. `TokenSetEncoder._embed_tokens` passes that
  tensor to `_encode_rows(type_name, payload, selector)`; `_encode_rows` adds
  `table[selector]` for a type with a selector and `table[key_index]` otherwise. An absent row's
  embedding is discarded by the existing output-side presence mask. The same selector serves
  effect traits (§3.4).
- **`[TOKEN-IDENTITY]` under `learned`** checks nothing: every declared thing and every effect
  catalog entry has a key of its own. Owner-slot copies of one item-profile variable share a key
  by design and differ in the `owner_slot` lane.

### 2.3 Transfer

- `TransferIdentity` gains `identity_keys` and `trait_names: {type: tuple[str, ...]}`, both read
  from the compiled level it already imports.
- `load_token_network_state_by_type_with_policy` loses `same_slot_bindings` and takes four
  required keyword arguments: source and target `identity_keys`, source and target
  `trait_names`. No defaults.
- **Slot tables.** For each type and each target key row, the source row with an equal key is
  copied. A target key the source lacks stays zero (cold). A source key the target lacks is
  dropped. A table is written whole: carried rows and zero rows in one tensor, so a partly
  carried table is a normal outcome and needs no special state (S-v2-2).
- **Traits.** `encoder.trait_embeddings.<type>.trait_<name>` is carried where the target has
  the same name under the same type; otherwise cold or dropped.
- **`TokenRosterReport`** gains, per type: `carried_keys`, `cold_keys`, `dropped_keys`,
  `carried_traits`, `cold_traits`, `dropped_traits` (rendered strings, sorted) (S-T5). A type is
  `matched` only when all four cold and dropped lists are empty; otherwise `partial`.
  `strict_complete` refuses a `partial` type; order is free.
- **The raw headerless path** (`load_token_network_state_by_type`) takes no keys. It carries no
  `encoder.slot_embeddings.*` tensor, the effect table included, and reports each as dropped
  (today's prefix exclusion). It **does** carry `encoder.trait_embeddings.*` by exact state-dict
  name (§3.4), because the name is the key and the shape is always `[width]`. A width mismatch is the
  existing shape refusal. That is the whole argument for why the raw path needs no keys
  argument: a slot table without keys cannot be carried safely (equal shapes can hide different
  bindings), and a trait vector needs none.
- **An id is a promise between packs.** Two packs that both say `energy` and mean different
  things get silent negative transfer (v1, mislabelled pair: 0.659 against a null of 0.167
  [measured]). The report lists every carried key and trait so the operator reads what was
  assumed equal.
- **Carry holds only as far as the other declared parameters match** (699 S3, the reviewer's
  measurement; the embedding is added to a row whose payload carries bounds, normalization and
  initial value). Stated in the report line and the docs.

### 2.4 Items and agents

**Current contract, 19 December 2026.** The original rule at the pin treated
all item instances as interchangeable on the item token and deferred group
traits (P4). The [#135 decision](../architecture/OPEN_QUESTIONS.md#item-identity)
and the [A44 rulings](a44-groups-and-capacity.md#rulings-18-december-2026)
replace that rule. Schema 5 declares identity on the group. Item behaviour
still lives under `items.item_types`.

The current [identity builder](../../src/townlet/universe/dto/token_spec.py)
uses the following keys. The five fields are `kind`, `name`, `element`,
`owner_kind` and `owner`. The display label never affects equality.

| Entity | Example key |
| --- | --- |
| Observer's own variable or a world variable | `(variable, energy, 0, none, "")` |
| Affordance | `(group, EAT, 0, none, "")` |
| Affordance member | `(variable, yield_amount, 0, group, EAT)` |
| Observed item catalog entry | `(group, medkit, 0, none, "")` |
| Interchangeable entry in a mixed catalog | `(group, *, 0, none, "")` |
| Exposed item member, every owner slot | `(variable, durability, 0, group, medkit)` |

**Catalog.** With at least one observed item group, compact item rows carry
`context_index`. The catalog follows declared item group order for observed
groups and appends `*` if interchangeable groups also exist. Each present
row selects the entry of its live instance. An all-interchangeable pack has
no item catalog, selector lane or item identity table. A mixed catalog has
one learned row for `*` under `slot_identity: learned`. Interchangeable
groups can still differ in the state they expose.

**Traits and twins.** `groups.traits` maps roles to observed item groups.
`groups.member_traits` uses `group:member` for agent, affordance and item
variables. These member traits share the `variable_element` vocabulary with
`variables.traits` on world variables. Effect and affordance token traits stay
with their families. A set encoder gathers identity and traits by catalog
index, with presence masking. Under `none` the item entry signature is its
trait set. Two equal signatures, including a traitless observed entry paired
with `*`, trigger the per-brain twin policy in §4 as amended above. Flat
brains expand each present item selector to a one-hot vector at network input.

**Binding.** An item's `item_slot` matches `owner_slot` on its present state
rows in the same world. The item's own `owner_slot` describes the holder's
bag slot. A `token_set` encoder must declare `item_join`. With `coordinates`
it receives the separate tokens. With `members` it also injects a sum of
value-weighted member projections into the item encoding. The network uses
compiled row bindings for this operation and retains both coordinates.
For a binding encoder (`interaction_mlp` or `attention`) with `members`,
the exact and near-twin checks on member rows also compare the owning
groups' published trait sets. Equal member descriptors can be distinguished
by different owner traits in a single frame. A shared owner supplies the
same traits to each of its members. Neither the group's name nor an
interchangeable entry adds a role. The selector twin rule still applies.

Linear rows with mean pooling retain the `sums_only` classification in §4.
When `members` reaches exposed item state, the warning accounts for weighted
projections. A member swap can change the pooled result through the member's
descriptor, owner slot, traits or identity. Item positions and group roles
still enter the mean separately from the member contribution. They cannot
resolve a member twin on this encoder.

The [M1 and P3 study](../experiments/a44-encoder-join.md) found strong
binding for `members` on seen slots and large errors on some withheld slots.

**Transfer.** Keyed transfer matches learned rows by key and trait vectors
by type and name. A capacity change alone adds no new key for copies of
the same member. A rename or an identity change can add or remove keys.
`TransferReport.group_changes` records groups added, removed or switched
between identity settings. `trait_changes` records changes of published
carriers, including effects. Membership alone leaves the parameter match
intact. New or dropped parameter rows prevent `strict_complete`. The
source and target brain hashes must still agree, including `item_join`.

**Agents.** There is one observer per world. Its `self` row and variable
keys retain their original meaning. Other-agent capacity is zero. The key
builder supports a `group:<name>` agent binding and `owner_kind: group` for
another instance's members. How another agent becomes visible is still
pending. The four v3 constraints remain in force.

1. Dynamic instances never get a per-slot embedding.
2. No key contains an arena, owner or agent slot index.
3. Presence and table selection use filler and catalog metadata, without
   branching on `item` or `effect` by name.
4. The key model represents owners beyond the observer.

## 3. Traits

### 3.1 Declaration

- `traits: [...]` at the root of `variables`, `effects` and `affordances`. **Required**; `[]` is
  legal. Three vocabularies, one per family; the same word in two families is two traits.
- Each entity (variable declaration, effect definition, affordance) carries `traits: [...]`,
  **required exactly when its family's vocabulary is non-empty**, and refused when it is empty.
  `[]` is legal on an entity.
- Names follow the expression identifier grammar. No cap on the vocabulary or on a list.
- Allowed on an unexposed variable and an unobservable effect; the list is simply not published,
  so exposing or hiding a thing stays a one-line edit.
- `affordances` is a level family with a pack default; a level that replaces it replaces the
  vocabulary with it [read: `universe/families.py`].
- **Scope of affordance traits (S13).** A trait is a static, categorical fact on the
  `affordance` token. Affordance-scope variable rows carry their **variable's** traits, never the
  affordance's: the live half of N20 stays out.
- An item-profile variable is a variable declaration and carries traits like any other. The
  `items` family gets no `traits` field (P4).

DTO shape: the root field is required with no default. The entity field is
`traits: tuple[str, ...] | None = None`, validated at the family root against the vocabulary.
That is one whitelisted default per family; `.defaults-ratchet` moves 329 → 332 [inferred from
the lint's rule; the count at the pin is measured]. **This needs ruling D (§0.2).**

### 3.2 Refusals

- E1 `variables.traits is required. Write traits: [] if this pack names none.`
- E2 `Trait 'vital ' is not an identifier ([A-Za-z_][A-Za-z0-9_]*).` and
  `Trait 'vital' is listed twice.`
- E3 `Variable 'energy' lists trait 'vitl', which variables.traits does not name. Named: vital, spendable.`
- E4 `variables.traits names vital, spendable, but these variables list no traits: energy, gold, weather. Write traits: [] on a variable that carries none.`
  One refusal naming every entity.
- E5 `Variable 'energy' lists traits, but variables.traits is empty. Name the traits there first.`
- E6 `[TOKEN-IDENTITY]`, §7.

The same six for `effects` ("Effect") and `affordances` ("Affordance").

### 3.3 What a token carries

| Token | Its trait set |
|---|---|
| `variable_element` row, any kind | the variable declaration's list |
| `effect` | the catalogued effect's list |
| `affordance` | the affordance's list |
| `self`, `structure`, `item`, `agent` | none |

A new derived product per level, `trait_membership: {type: (trait names, rows)}`, where `rows` is
one tuple of trait indices per slot (static types) or per catalog entry (effect). **Trait names
are the traits carried by at least one published token of that type on this level, in vocabulary
order**; a trait nothing published carries is absent (S-T4).

### 3.4 Storage and reading

- `encoder.trait_embeddings` is a `ModuleDict` of `ParameterDict`s. The state-dict name is
  **`encoder.trait_embeddings.<type>.trait_<name>`**, each `[width]`, the width of the
  slot-embedding injection point, zero-initialised, no RNG draw. The `trait_` prefix is
  required: a `ParameterDict` refuses a key that is one of its own attributes [measured on the
  venv's torch: `items`, `update`, `type`, `train`, `half`, `keys`, `values`, `pop`, `get`,
  `copy`, `clear`, `float` all raise `KeyError: attribute already exists`], and a designer may
  name a trait any identifier.
- A parameter exists only for a name in `trait_membership[type]`. A trait no published token
  carries has no parameter: it would never receive a gradient, and it would enter the roster as a
  carried name that means nothing.
- A token's vector is the sum of its traits' vectors: a non-persistent 0/1 buffer
  `_trait_member_<type>` (`[capacity or catalog entries, traits]`) times the stacked parameters,
  gathered by `context_index` for effects (§2.2), added at the same point as the slot embedding.
- No payload lane, no first-layer change, no `token_type_schema_hash` move.
- Read by every `token_set` brain, under `none` and `learned` alike. A `flat_mlp` brain does not
  read them (R7).
- **Gradient clipping.** `clip_grad_norm_` runs over `online.parameters()`
  [read: `training/dqn_learner.py:265`]. A trait or effect-table parameter adds its gradient to
  the total norm, so on a level that has one, the clip scale changes for **every** parameter
  from the first clipped update. Traces on such a level are not comparable to the same level
  without the declaration; they are EQUAL on every level without one. Declared in the prediction
  (§11).

### 3.5 Hashes

- `canonical_observation_schema` gains, per type, `trait_names` and `trait_rows` **only when
  that type's `trait_names` is non-empty**. With `traits: []`, or with traits that nothing
  published carries, the payload is byte-identical to today's, so `observation_schema_hash` and
  `vfs_hash` (which composes it [read: `token_hashes.py:118`]) do not move (S-T3). The reason is
  not hash thrift: the hash describes what the brain reads, and an empty vocabulary adds nothing
  to read.
- `variables_hash`, `effects_hash`, `affordances_hash` move on **every** pack: the resolved
  declaration gains a root field [inferred].
- `brain_hash`, `layout_hash`, `token_type_schema_hash`: unmoved by traits.

### 3.6 What traits buy, as measured

Supervised, 10 seeds, two architectures (v2 §2, `h2h10.py`, `bias.py`):

- Same ids in both packs: no gain over declaration keys (0.022 against 0.020 untrained).
- **One role under several declarations:** untrained, a shared trait predicts the target up to
  **one constant offset**: raw error is no better than the null (0.31–0.38 against 0.249); with
  the offset removed it is 0.004 (correlation 1.000, slope 0.875) against 0.094 for declaration
  keys on interaction_mlp + mean, and 0.047 against 0.081 on linear + attention. Fine-tuning is
  2.5× faster on the first and about equal on the second.
- Whether a Q-network's greedy action survives that offset is **[unmeasured]**. An offset common
  to every action cancels in an argmax; one that differs per action does not.
- A wrong trait is worse than none (0.659 against a null of 0.167).

## 4. The rule, per brain

### 4.1 Table

"Twins" are a twin group (§1). The compiler cannot know whether twins' rules differ, so no text
claims they do.

| Brain | `none`, twins present | `learned` | Traits | Evidence |
|---|---|---|---|---|
| `flat_mlp`, any memory | compiles; no check, no warning, no stamp. Reads slots by position | no such field | declared traits are not read: R7 | [read] |
| Feedforward binding `token_set` | **refuses** `[TOKEN-IDENTITY]`. Every frame is symmetric in the twins and there is no history | checks nothing | a trait one twin lacks separates them | value swap of twins ≤ 1.6e-13 for random weights (v1 M5); trained control stays at the frame floor (§13) [measured] |
| Recurrent binding `token_set` | compiles with warning R6 and a `history_only` stamp. **Needs ruling A**; fallback: refuses as the row above | checks nothing | as above | recovers the binding from history, 1.25× to 10.5× slower than `learned` on the same shape (§13) [measured] |
| Linear + mean, feedforward or recurrent | twins **whose presence varies** refuse. Twins always present compile with R1 and a `sums_only` stamp (S11, 373 moved) | refused at compile where no embedded slot has varying presence (`BRAIN-SLOT-IDENTITY-INERT`); otherwise compiles. Always-present twins are stamped under `learned` too | separate presence-varying twins; inert on always-present tokens: R5 | value swap ≤ 7e-15 with embeddings; which twin is present 3.1–7.6 with, 0.00 without (v2 §4.1); an LSTM over it stays at the sum-and-time floor (§13) [measured] |

"Refuse only where a separation would be inert" runs in both directions: no separation is
demanded that the brain cannot use, and a declared one that does nothing is refused when it is a
**brain** declaration (`learned`) and reported when it is a **world** declaration (a trait),
because the same pack may be read by another level's brain (S-T1).

### 4.2 The recurrent row (ruling A)

- **E:** a recurrent binding `token_set` level with `slot_identity: none` and a twin group
  compiles, with R6 and a stamp.
- **P:** entry 373. S11 moved it for always-present twins on linear + mean only.
- **For compiling:** the configuration runs and learns (§13: on linear + attention 5 of 5
  seeds, 1.25× slower than `learned`; on interaction_mlp + mean 3 of 5, with all 5 below the
  binding-free floor). Refusing a configuration that works removes a real experiment ("can
  memory find which is which").
- **For refusing:** `learned` is one line and, on interaction_mlp + mean, 10.5× faster and
  reliable; on a recurrent brain it is not inert, so "refuse only inert" does not by itself
  compel the move. The compiler also
  cannot tell twins whose rules differ (recoverable) from twins whose rules are equal (never).
- **Spec'd:** compile + R6 + stamp. If ruled otherwise, the recurrent row equals the feedforward
  row: delete the `history_only` kind, R6 and one T6 row.

### 4.3 Where the predicates live

- `slot_identity_can_bind` and the parse refusal `refuse_slot_identity_that_cannot_bind`
  (`config/brain_config.py:54, 88`) are **deleted**. The parse layer cannot see the level.
- `universe/compilers/observation.py` gains `binding_findings(spec, brain, level) ->
  BindingFindings`, the one function that decides: `refusals`, `degradations` (§5), and the
  report inputs for R1, R5, R6. `build_token_spec` returns the degradations beside the
  advisories.
- `identities_the_encoder_cannot_separate` compares payload **and** trait set.

## 5. The degraded-run stamp

### 5.1 The product

`BindingDegradation` (frozen dataclass): `kind` (`sums_only` | `history_only`), `token_type`,
`members` (rendered keys, sorted). One per twin group.

- `sums_only`: a linear + mean level, any `slot_identity`, with a twin-by-payload group among
  slots whose presence never varies. (Traits do not separate these, so the group is by payload.)
- `history_only`: a recurrent binding level under `none` with a twin group (ruling A).

Carried as `LevelMetadata.binding_degradations: tuple[BindingDegradation, ...]`, serialised
beside `token_advisories` and recomputed on load through the same `require_product` path
[read: `universe/compiled.py:794-810`]. It is not an identity input: it enters no hash, and
resume is not gated on it (brain and content are already hashed).

One renderer, `degraded_lines(level) -> tuple[str, ...]`:

- `degraded: a linear row encoder under aggregator mean cannot tell variable_element energy, health apart`
- `degraded: a recurrent set encoder under slot_identity none can tell variable_element energy, health apart only from history`

Ruling B (stamp scope): as ruled the `sums_only` stamp needs a twin group. If B is taken, the
condition becomes "R1 fires" and the line reads `degraded: a linear row encoder under aggregator
mean reads sums: it cannot tell which variable_element token holds which value`.

### 5.2 The records

| Record | Where | Form |
|---|---|---|
| Compiled level | `binding_degradations` | the tuple; `[]` when none |
| `compile`, `inspect`, `check` output | printed after the token census; `inspect --json` gains the key | one `degraded:` line each |
| Run's DB record | `system_state` key `binding_degradations`, written in `DemoRunner.run()` beside `effective_telemetry` [read: `demo/runner.py:1650`]. The DB has no run table [read: `demo/database.py:279-319`]; `system_state` is where run-level facts live | JSON list of the lines; `[]` when none, always written |
| TensorBoard run text | `Training/Degraded`, written where `Training/Effective_Settings` is [read: `runner.py:2142`] | the lines joined by newlines; not written when none |
| Checkpoint metadata | key `binding_degradations`, set by one helper, `attach_binding_degradations(checkpoint, level)`, called beside each of the three `attach_universe_metadata` calls [read: `runner.py:950`, `transfer.py:90`, `transfer.py:220`], so a transfer-made checkpoint carries the **target** level's lines. **Not inside** `attach_universe_metadata`: that function stamps only what `assert_checkpoint_identity` compares, and this is never compared | list of the lines; `[]` when none |
| Evaluation report | top-level `degraded`, from the compiled level the evaluation resolves. `EVALUATION_SCHEMA` moves `policy-evaluation-v6` → `v7` [read: `demo/policy_evaluation.py:36`] | list of the lines; `[]` when none |
| Evaluation and comparison output | `scripts/evaluate_policy.py` prints each line to stderr (stdout is the JSON). `scripts/l2_token_regression.py`, the only script that sets architectures side by side [measured: grep for "compar" in `scripts/` and `src/townlet/demo/` finds no comparison tool], carries `degraded` per architecture in its summary and prints the lines | `degraded: …` |

Not in `<db>.run.json`: that file is the run's identity record with an exact key set
[read: `demo/run_identity.py:36`], and a field there would gate resume.

On resume the lines are recomputed from the compiled level, never read back from the checkpoint.

## 6. `check()` reports

All read from the compiled level, added to `CheckFindings` under "Read from the compiled level",
printed with the existing reports. None changes the exit code.

- **R1** (linear + mean) `Brain reads sums only: a linear row encoder under aggregator mean adds
  every present token's projected lanes together and divides by the number of present tokens of
  all types. It sees totals and how many tokens are present, never which token holds which
  value. On this level that merges 9 variable_element and 14 affordance tokens.`
  The divisor is the count of present tokens across **all** types [read: the mean aggregator
  pools one set]; v2's "per-type mean" was wrong.
- **R2** (binding `token_set`, `none`) `Near-twins under slot_identity none: energy, health
  differ by at most 0.1 in any lane (declared_initial: 1 vs 0.9). A set encoder may not learn to
  tell them apart. Declare slot_identity: learned, or give one a trait the other lacks.`
  - **Criterion.** Two tokens of one type with equal trait sets whose static payloads are at
    L∞ distance d, 0 < d < 0.5; or three or more tokens of one type with equal trait sets whose
    pairwise differences all lie in one lane, at any spacing.
  - **Scope.** Compared: `variable_element` rows with different `(name, owner_kind, owner)`;
    `affordance` tokens on an aspatial substrate; effect catalog entries. **Not** compared:
    elements of one tensor variable (they differ in the coordinate lanes by construction);
    `structure` cells (walls differ only by position, by construction); affordances on a spatial
    substrate (position separates them; R3 covers what position cannot say); owner-slot copies
    of one item-profile variable.
  - **Basis.** 0.5 is the smallest measured gap that trained like the reference; 0.2 costs 2.7×,
    0.1 costs 4.3×, 0.05 fails on 3 of 5 seeds; three tokens on one lane cost 2.25× at the widest
    spacing and six never trained (v2 §5) [measured on one lane, `declared_initial`, one encoder
    size, a supervised target]. Taking the largest lane difference generalises that to several
    lanes [inferred]. A one-hot lane differs by 1, so a pair that differs in kind is never
    flagged. The text says "may not".
- **R3** (`token_set`, `none`, spatial) `Anonymous affordances under slot_identity none: EAT,
  SLEEP, … have equal declared lanes and equal traits, and random placement. The brain can
  separate them by position but cannot know which is which. Declare slot_identity: learned, or
  give them traits.`
- **R4** (after a transfer; the report line) `Carried by id: energy, health. Cold: extra.
  Dropped: threat_level. Traits carried: burned_by_moving. Cold: none. Dropped: lost_to_hazards.
  This matches ids and names only, not what each pack declares under them.`
- **R5** (linear + mean) `Traits this brain cannot use: vital (on energy, health). A linear row
  encoder under aggregator mean reads a trait only through which tokens are present, and these
  tokens are always present.`
- **R6** (recurrent binding, `none`; ruling A) `Twins under slot_identity none: energy, health
  are identical in every frame. A recurrent brain can tell them apart only from how they change
  over time, if your rules treat them differently. Declare slot_identity: learned.`
- **R7** (`flat_mlp`) `Traits never read: this level's brain is flat_mlp, which reads slots by
  position. variables.traits, affordances.traits are declared.`
- **R8** (any) `Trait carried by one thing: vital (energy). A trait on one thing is a name, not a
  role; slot_identity: learned does that without a declaration.` and `Trait nothing published
  carries: spendable.`
- **R9** (any; added in 0.2.1 by the [item identity review](item-identity-review.md) §5, not
  part of the v3 lane) `Aliased item types: apple, coin differ in what they do (on_pickup,
  on_use), and this brain's observation cannot tell them apart: an item token carries no type,
  and neither item profile (food, currency) exposes a variable. Custom-verb action names are
  per type, so the action mask may still separate them where either declares one. On flat_mlp,
  an exposed variable on a profile only one of them uses separates them by row position.`
  - **Criterion.** Two catalogued item types, both of:
    - *they act differently:* the structural identity of `exclusive`, `duration`, `cooldown`,
      the lowered `on_pickup`, `on_use` and `on_drop` commands, or the lowered commands of a
      custom verb (by verb name, local and inventory separately) differs. Not compared: `id`,
      `name`, `icon`, `description`, `item_profile`, appearance rules.
    - *this brain observes them as the same:* under `token_set` with `slot_identity: none`,
      the tokens their profiles' exposed variables publish are equal as a multiset of (static
      payload signature, traits), the signature `token_identities` builds. Under `learned` and
      under `flat_mlp`, they share a profile or neither profile exposes a variable.
  - **Scope.** Every catalogued type, whether or not the level places or spawns it: what a
    level can spawn is not a compiled fact. A `linear` + `mean` set brain is treated as any
    other set brain.
  - **Text.** The cause is one of "both use item profile p", "neither item profile (p, q)
    exposes a variable" and "item profiles p, q expose variables equal in every declared
    parameter and trait". On a set brain the last sentence is `On a set brain, an exposed
    variable separates them by row presence only: set brains did not learn to bind such a row
    to its item with today's slot coordinate (measured in
    docs/design/item-identity-review.md, sections 2.3 and 2.4).`

## 7. Refusal texts

`[TOKEN-IDENTITY]`, variables or aspatial affordances, a feedforward binding brain with `none`:

> `[TOKEN-IDENTITY]` Variable 'energy' and Variable 'health' are identical as this brain sees
> them. A token_set encoder reads tokens as a set, and a variable's token carries its declared
> parameters (scope, semantic type, normalization, bounds, dtype, lifetime, initial value, shape)
> and its traits, not its name. Every one of those is equal here, so the brain cannot know which
> of the two holds which value. Either declare `encoder.slot_identity: learned`: each declaration
> then gets its own learned embedding, carried to another pack wherever the declaration has the
> same id. Or give one of them a trait the other lacks, if they play different roles. Do not
> change a bound or an initial value to make them differ; that changes your world. A `flat_mlp`
> encoder reads slots by position and compiles this pack unchanged.

Effects (a feedforward binding brain with `none`; on linear + mean the last text below applies, since an effect's presence always varies):

> `[TOKEN-IDENTITY]` Effect 'poison' and Effect 'energy_regen' are identical as this brain sees
> them: an effect's token carries its scope, duration, reapply policy and traits, not what its
> commands do. Declare `encoder.slot_identity: learned`, or give one a trait the other lacks. A
> `flat_mlp` encoder reads the catalog index and compiles this pack unchanged.

Linear + mean, raised only for twins whose presence varies; the ways out become:

> … Declare `encoder.slot_identity: learned`, or give one a trait the other lacks. On this brain
> (a linear row encoder under aggregator mean) either tells the agent which of the two is
> present, not which holds which value; for that, also declare `row_encoder: {mode:
> interaction_mlp, hidden_width: <n>}` or `aggregator: {type: attention, num_heads: <n>}`.

`BRAIN-SLOT-IDENTITY-INERT` (new code, compile):

> `slot_identity: learned` does nothing on level 'L1': a linear row encoder under aggregator mean
> reads a slot embedding only through which tokens are present, and on this level every token
> with an embedding is always present. Declare `slot_identity: none`, or a row encoder or
> aggregator that can bind: `row_encoder: {mode: interaction_mlp, hidden_width: <n>}` or
> `aggregator: {type: attention, num_heads: <n>}`.

Transfer, `strict_complete`:

> Token transfer strict_complete: the source and target declare different `variable_element`
> identities. Only in the source: ['stamina']. Only in the target: ['energy', 'extra']. Traits
> only in the source: []. Only in the target: ['vital']. Learned identity is carried by
> declaration id and traits by name. Use the partial policy to carry the shared ones and
> cold-start the rest.

## 8. Designer docs

For `docs/config-schemas/brain.md#slot-identity`; trait declaration syntax in `variables.md`,
`effects.md`, `affordances.md`; `variables.md`'s "Token identity and the brain" paragraph
shrinks to two sentences and a link.

> ### Does my brain know which variable is which?
>
> A variable reaches a `token_set` brain as a token: its value, its declared parameters and its
> traits. Not its name, and not your rules. Two variables you declared alike are the same token
> twice.
>
> | Your brain | What it knows | What you do |
> |---|---|---|
> | `flat_mlp` | Everything by position. | Nothing. It cannot be moved to another pack, and it does not read traits. |
> | `token_set`, `slot_identity: none` | Only what you declared about each thing. Two things declared alike are refused on a feedforward brain. A recurrent brain compiles them with a warning: it can only work out which is which from how they change. | Use it when your variables, affordances and effects really are told apart by their parameters or traits. Its weights move to any pack. |
> | `token_set`, `slot_identity: learned` | Each variable, affordance and effect also gets its own learned embedding. | Use it when two things are alike on paper and different in your rules. The embeddings move to another pack wherever the thing has the same id. |
> | `token_set` with traits | Each trait is a learned vector shared by everything that carries it. | Use them when a role recurs under different names between packs, or several things play one role. |
> | A linear row encoder with a mean aggregator | Totals, and which tokens are present. Never which token holds which value. | A baseline. Things declared alike compile with a warning, and every record of the run says `degraded`. |
>
> (The recurrent sentence in row 2 follows ruling A.)
>
> A ship with two gauges, `fuel` and `hull`, both 0 to 1 and both starting full. Moving burns
> fuel; hazard cells damage the hull. Under `none` the compiler refuses the pair, because the
> brain would see "one gauge at 0.2, one at 0.9" and not which. Do not start one of them at 0.9
> to get past this: that changes your world, and `check` will report the pair as near-twins.
> Declare `slot_identity: learned`.
>
> Moving a trained brain to a second ship pack: its `fuel` embedding is carried to the new pack's
> `fuel`. A gauge the new pack adds starts cold. A gauge you renamed starts cold. And the carry
> is only as good as the match: if the new pack's `fuel` runs 0 to 100 where the old ran 0 to 1,
> the brain meets a token it never trained on.
>
> **Traits.** The second ship has `fuel`, `reserve_fuel` and `armor`. Name the roles once,
> `traits: [burned_by_moving, lost_to_hazards]`, and list them: both fuels carry
> `burned_by_moving`, `hull` and `armor` carry `lost_to_hazards`. What a shared trait does, as
> measured: a brain trained on the first ship reads the second ship's roles correctly **up to one
> constant offset** before any training there, and on one of two brain shapes it then trains 2.5
> times faster. It does not make the second pack work untrained, and whether the offset changes
> which action the agent picks has not been measured. A trait on the wrong thing is worse than no
> trait. Traits help only as far as the other declared parameters match.
>
> Two things with the same parameters **and** the same traits are still twins: under `none` the
> second ship's `fuel` and `reserve_fuel` are refused. Declare `slot_identity: learned` as well;
> the trait is then what the two share and the embedding is what tells them apart.

## 9. Migration

| What | At the pin | Becomes |
|---|---|---|
| Every `variables`, `effects`, `affordances` root | | gains `traits: []`. Config files: **49, 45, 55** [measured: `grep -rlE "^<family>:" configs`]. Docs with a root example: 5, 2, 2. Test files with an inline root: 42 across the three [measured: `grep -rlE "^\s*(variables\|effects\|affordances):\s*$\|[\"'](…)[\"']: *\{" tests`; 1 of them under `tests/test_townlet/helpers`]; v2's wider pattern counted 35, 38, 14 per family. The suite is the authority: E1 names every miss |
| `token_transfer_a/b/c` | linear + mean, `none`, `health: 0.9` | interaction_mlp (hidden 16) + mean, `learned`; `health: 1.0`. They exercise carry by key |
| Benchmark templates, feedforward ×2 and recurrent ×2 | `none`, linear | `learned` + interaction_mlp, each keeping its aggregator and memory (666, extended) |
| `separate_meter_twins` | 2 call sites [measured]: `test_bac_telemetry.py:59`, `test_static_epistemic_checkpoint_identity.py:86` | deleted. `test_bac_telemetry._TOKEN` declares `learned`; the other uses the `token_feedforward_mean` template and follows it |
| `bac_remediation` ×10, `token_set_smoke` ×2, `affordance_yield` ×2 | `learned` | unchanged but for the root field |
| default_curriculum | flat | unchanged but for the root field |
| New `test/effect_twins` | | two observable effects equal in scope, duration and reapply policy, different commands; `token_set` + `learned` |
| New `test/token_none_distinct` | | three exposed variables that differ in kind (a [0, 1] gauge, a log-scaled counter, a cyclical clock), binding `token_set` + `none`. After this migration it is the only shipped `none` level that is not degraded |
| New `test/token_sums_only` | | two always-present twin variables, linear + mean, `none`. The shipped degraded level (T6, T11). A second level lists one trait on both twins (R5) once step 6 lands |
| New `test/item_profile_rows` | | a spatial pack with one item profile exposing one variable, `max_items_in_world: 2`, binding `token_set` + `learned`. The only `token_set` level with item-profile rows (T1, T3). T3's capacity-4 target is a test-local copy with `max_items_in_world: 4` |
| New `test/trait_roles_a`, `test/trait_roles_b` | | the two ships of §8, aspatial, binding `token_set`. `a`: `fuel`, `hull`. `b`: `fuel`, `reserve_fuel`, `armor`. Each has two affordances equal in interaction type and duration, separated by `affordances.traits`, and one effect with a trait. Pack brain: `learned` (transfer needs equal `brain_hash` [read: `training/transfer.py`]). `a` also has a level whose brain declares `none`: `fuel` and `hull` are payload twins separated only by their traits, so it compiles. `b` under `none` must refuse: `fuel` and `reserve_fuel` have equal payloads and equal traits |

## 10. Tests

Each test names the mutant it must fail. Where v2's test could not bite, the defect is stated.

| # | Test | Mutants it must fail |
|---|---|---|
| T1 | **The rule table agrees with the encoder, and the compiler agrees with the rule table.** A literal table in the test, one row per (row encoder, aggregator, memory, slot identity, fixture), with three expected columns: compile outcome (`ok`, `refuse`, `sums_only`, `history_only`, `inert`), "value swap is blind", "which twin is present is blind". Fixtures: always-present variable twins; twins separated only by a trait; effect twins; affordance twins under partial vision; item-profile rows. Assertion 1: compiling each row gives the literal outcome. Assertion 2: float64, every parameter random **including every embedding table and trait vector**, 5 seeds, the two probes give the literal blind/not-blind (blind is < 1e-9). *v2's defect: the expected columns were computed from the predicates under test, so a wrong predicate moved both sides.* | `presence_varies` false for `effect`; false for an item-profile row; twins compared by payload without traits; `[TOKEN-IDENTITY]` skipped under `none`; the recurrent branch applied to a feedforward brain; `learned` accepted on linear + mean at full vision |
| T2 | **Effect table.** `test/effect_twins`, table set to random values. Two present twin effects A and B with different `remaining_fraction` (0.2 and 0.9). Exchange their `context_index` while each slot keeps its dynamic lanes: the pooled output moves (> 1e-6). With the table zeroed it does not move. *v2's defect: it swapped two effects with equal dynamic lanes, which is a permutation of the set and moves nothing in a correct build; and a zero-initialised table moves nothing either.* | table gathered by slot index; table not created; the selector taken from a lane other than `context_index` |
| T3 | **Carry by key.** Packs `token_transfer_a`, `b` (slots reordered) as migrated by step 7 (`learned`), a test-local copy with one more variable, and `test/item_profile_rows` at capacities 2 and 4. Source tables random. After `prepare_transfer`: every target row equals the source row of the same key bitwise; a new key's row is zero; a partly carried table is one tensor with both; the capacity-4 target's item-profile row equals the capacity-2 source's; the report lists carried, cold and dropped | rows copied by index; a cold row given the source row at its index; item-profile rows keyed per owner slot |
| T4 | **Raw headerless path.** Carries no row of any `encoder.slot_embeddings.*` tensor, the effect table included, and reports each dropped. Carries `encoder.trait_embeddings.<type>.<trait>` bitwise where the name exists in the target, leaves a new trait zero, reports a missing one dropped | the effect table registered outside the prefix; trait vectors excluded with the slot tables; a trait matched by position in the `ParameterDict` |
| T5 | `strict_complete` refuses unequal key sets and unequal trait sets, and accepts equal sets in another order. The loader raises `TypeError` without the four keyword arguments | comparison by list; trait comparison removed; a default for any of the four |
| T6 | **Per-brain outcomes on real packs.** `learned` on linear + mean refuses (`BRAIN-SLOT-IDENTITY-INERT`) at full vision and compiles at partial vision. `test/token_sums_only` compiles; `check` prints R1 naming both types. From step 6: its trait level prints R5 and still compiles. The same pack with a recurrent binding brain and `none` compiles with R6 (ruling A); with a feedforward binding brain it refuses | `presence_varies` ignores `active_vision`; R5 reported as a refusal; the parse refusal left in `brain_config.py` |
| T7 | **`filler_ref` untouched; keys follow the declaration.** On `test/affordance_yield`: `layout_hash` and every `filler_ref` equal the pin's; reorder the affordances and each `yield_amount` row's key still names its affordance; T3 holds across the reorder. `parse_filler_ref` round-trips every `variable_element` ref of every shipped level | the key built from the slot index; `filler_ref` rewritten to the affordance name |
| T8 | **R1–R3, R8.** R2 flags: a pair 0.1 apart in one lane; a pair 0.3 and 0.4 apart in two lanes; three tokens on one lane 0.5 apart. R2 does not flag: a pair 0.5 apart; a pair differing in a one-hot lane; two elements of one vector variable; the walls of `two_rooms`; a pair with different trait sets. R1's text contains the count of present-token types it merges and the words "of all types". R8 names a trait carried once and a trait nothing published carries | the threshold removed; the group rule removed; L∞ replaced by "exactly one lane"; the vector-element exclusion removed; traits ignored in R2 |
| T9 | **Nothing else moved** (a detector, read at adoption, not a target). (a) Unit: build the encoder for `test/trait_roles_a` and for the same pack with traits stripped under one seed; every shared parameter is bitwise equal and `torch.get_rng_state()` is equal after each. Same for `test/effect_twins` under `learned` and `none`. (b) Unit: `canonical_observation_schema` of a pack with `traits: []`, and of one whose only trait is on an unexposed variable, has no `trait_names` key; with a published trait it has. (c) Adoption capture: per step, the hashes and captures of §11, compared by the integrator against the previous step. *v2's defect: no shipped level had an effect table, so "the table draws RNG" changed no capture; and a test that hard-codes hashes is a pin, not a check.* | a trait or effect table initialised with a draw; a payload lane added; membership hashed when empty; a parameter created for an unpublished trait |
| T10 | `grep -r separate_meter_twins` is empty. In each of `token_transfer_a/b/c`, `energy` and `health` have bitwise-equal static payloads on the compiled slots. `test/token_none_distinct` compiles under `none` with no R2 and no stamp. All four benchmark templates compile on L2 | `health: 0.9` restored; one distinct variable made a copy of another; a recurrent template left on `none` |
| T11 | **The stamp reaches every record.** Run `test/token_sums_only` for one checkpoint, then evaluate it. The line `degraded: a linear row encoder under aggregator mean cannot tell variable_element <a>, <b> apart` is present in: the compiled level; the reloaded artifact; `system_state['binding_degradations']`; the TensorBoard text `Training/Degraded`; the checkpoint; the evaluation report's `degraded`; `evaluate_policy.py`'s stderr. The same run with `test/token_none_distinct`: `[]` in the level, DB, checkpoint and report, and no TensorBoard text. Not gating: `assert_checkpoint_identity` passes on an in-memory copy of that checkpoint whose `binding_degradations` is replaced by `[]` and by another line (the published file is not edited: its sha256 is checked); the degraded run resumes, and its next checkpoint carries the line recomputed from the level. A transfer-made checkpoint into `test/token_sums_only` carries the line | the stamp dropped from the evaluation report (705's mutant); from the checkpoint; from the DB; the artifact loader trusting the stored tuple instead of recomputing; resume comparing the key |
| T12 | **Trait declaration.** E1–E5 for each of the three families, text asserted. `traits: []` at the root with no entity lists compiles. A trait on an unexposed variable compiles and is absent from `trait_membership` | the root field given a default; E4 raised per entity; E5 not raised |
| T13 | **Traits in the encoder.** On `test/trait_roles_a` (`none` level): it compiles; removing one trait from `hull` refuses with E6 naming both ways out; a parameter named `encoder.trait_embeddings.<type>.trait_<name>` exists exactly for each published (type, trait); a copy whose traits are renamed `items` and `type` builds and trains one step; with trait vectors random, exchanging `fuel`'s and `hull`'s values moves the pooled output, and with them zero it does not. Affordance twins: the same, exchanging their positions on a spatial copy. `test/trait_roles_b` under `none` refuses naming `fuel` and `reserve_fuel` | trait vector not added; added to the wrong type's rows; a parameter for an unpublished trait; an affordance-scope variable row given its affordance's traits; the `trait_` prefix dropped |
| T14 | **Effect traits.** Two catalogued effects, one carrying a trait: with the vector random, exchanging their `context_index` (dynamic lanes differing, as T2) moves the output under `none` | effect traits gathered by slot |
| T15 | **Trait transfer.** `trait_roles_a` → `trait_roles_b`, partial policy: `burned_by_moving` and `lost_to_hazards` bitwise carried; `fuel`'s row carried; `reserve_fuel` and `armor` rows zero; the roster's six lists are exactly these. `strict_complete` refuses | trait fields missing from the roster; traits carried by index |

## 11. Predicted movers, per step

Written before each step runs; the integrator's capture comparison reads them.

| Step | Hashes | Traces and captures |
|---|---|---|
| 1 | none | EQUAL everywhere (reports only) |
| 2 | none | EQUAL everywhere. No shipped level changes outcome: the only linear + mean levels are the three transfer packs, whose `health: 0.9` keeps them out of a twin group, so they get R1 and no stamp (under ruling B they would be stamped until step 7). The compiled artifact gains a field |
| 3 | none. Checkpoint format gains a key; evaluation schema v6 → v7 | EQUAL. A TensorBoard text and a DB key appear on degraded runs |
| 4 | none on any shipped level | EQUAL on every shipped level [inferred, §2.2]. `test/effect_twins` is new |
| 5 | `variables_hash`, `effects_hash`, `affordances_hash` on **every** pack [inferred]. `observation_schema_hash`, `vfs_hash`, `layout_hash`, `token_type_schema_hash`, `brain_hash`: none | EQUAL everywhere: no parameter, no observation value, no draw |
| 6 | `observation_schema_hash` and `vfs_hash` only on levels with a published trait: the two new packs | EQUAL on every existing level. On a level with a published trait every weight's trajectory differs from the same level without it, from the first clipped update (`clip_grad_norm_`, §3.4) |
| 7 | `brain_hash` on the three transfer packs and the four templates; `variables_hash` on the three transfer packs | traces move on the three transfer packs and on any template run |
| 8 | none. `TransferIdentity` gains two fields | EQUAL for training. Transfer results change: slot tables that were dropped are now carried by key |
| 9 | none | none |

Not predicted to move anywhere, at any step: `token_type_schema_hash`
(`1bfd0b775e0034eb…` on all 69 compilable levels at the pin [measured, v1]), `layout_hash`,
observation rows, `total_dims`.

The many-to-one offset (§3.6) is part of the prediction for any transfer evaluation run on
`trait_roles_a → b`: untrained error on the target is expected to be **no better than the null**
until a constant is removed. A run that reads raw untrained error as "traits do not transfer" is
reading the offset.

## 12. Steps

One lane, one commit each, prediction first. Sizes are [judgement].

| # | Step | Size | Tests | Depends on |
|---|---|---|---|---|
| 1 | `presence_varies`; `check()` reports R1, R2, R3 | 1.5 d | T8 (without the trait rows) | |
| 2 | `binding_findings`: `[TOKEN-IDENTITY]` scoped on linear + mean (373 moved); the `learned` refusal moved from parse to compile; `binding_degradations` on the compiled level, recomputed on load, printed by `compile`/`inspect`/`check`; R6 and the recurrent row; packs `test/token_sums_only`, `test/token_none_distinct`, `test/item_profile_rows` | 2 d | T6, T1 (variable, affordance and item rows) | ruling A for the recurrent row; without it the row is "refuse" |
| 3 | The stamp in the DB, TensorBoard, checkpoint, evaluation report and script output | 1 d | T11 | 2; ruling B changes one predicate and one line |
| 4 | `identity_keys`; key-indexed tables; the effect table and its selector; `test/effect_twins` | 2 d | T2, T7, T9a, T1 (effect rows) | 2 |
| 5 | Trait declaration in three families: DTOs, E1–E5, `traits: []` in every root (configs, docs, tests), ratchet | 2 d | T12 | ruling D for the entity field's shape |
| 6 | Traits in the level and the encoder: `trait_membership`, `trait_embeddings`, twin groups compare traits (E6), the conditional schema entry, R5, R7, R8, R2/R3 trait clauses; `test/trait_roles_a/b`; the trait level of `test/token_sums_only` | 2 d | T13, T14, T9, T1 (trait rows), T8 (trait rows) | 4, 5 |
| 7 | Migration of the transfer packs and four templates; `separate_meter_twins` deleted. Before step 8 so that T3 has `learned` packs with tables to carry; today's loader still drops their slot tables, which the existing transfer tests accept [inferred] | 1 d | T10 | 2, 4 |
| 8 | Transfer by key and by trait name: `TransferIdentity`, the loader, the roster, strict, the raw path, R4 | 2 d | T3, T4, T5, T15 | 6, 7 |
| 9 | Docs: `brain.md` (§8), `variables.md`, `effects.md`, `affordances.md`, `BAC.md`, the benchmark README, the CLAUDE.md token-identity sentences | 1.5 d | the docs drift test | all |

Every pack a test names exists by the step that test lands in: T6 and T1's packs at step 2, T2's
at step 4, T13–T14's at step 6, T3's and T15's (migrated transfer packs, trait packs,
`item_profile_rows`) by step 7.

About 15 days. Step 5 is the widest diff and the only one that touches every pack; it changes
no behaviour, so its capture must be EQUAL.

What the steps meet in the tests [measured by grep and read at the pin]:

- The parse refusal step 2 deletes is asserted at `test_slot_identity.py:532` and
  `test_f12_s3_wp5_token_identity.py:470`; two parametrized tests in `test_slot_identity.py` use
  the same predicate.
- The transfer packs are used by 8 test files. `test_artifact_transfer.py` (16 tests) already
  expects `a` ↔ `c` to refuse under `strict_complete`, on the `structure` roster.
  `test_partial_transfer.py` (13 tests) passes `same_slot_bindings=False` at 5 sites; step 8
  changes that signature.
- 20 test files and 2 docs name a linear row encoder; any that compile linear + mean with twins
  change from "refuse" to "compile, stamped" at step 2.

## 13. Measurements

All CPU, real `TokenSetEncoder`, no tree edit; scripts and outputs in
`/home/john/hamlet-bac-salvage/scratch-identity/v2/`. The tree is clean at `edae10bd2d3`.

### 13.1 New for v3: can a recurrent brain find which twin is which?

`recurrent.py`, `recurrent_floor.py`, outputs `rec-*.txt`. Pack A: `energy` and `health` exact
twins, a third variable as noise. Sequences of 12 steps: random starts in [0.4, 1], `energy`
falls 0.05 a step and `health` 0.01, floored at 0. Brain: the real encoder, then an LSTM (32),
then a linear head; loss on every step after the first. Target: `energy − health` at each step.
Supervised, whole sequences, 5 seeds, 6,000 steps, batch 64. Criterion: error below 5% of the
null.

| Arm | Steps to criterion, median (per seed) | Final error ÷ null |
|---|---|---|
| Recurrent, interaction_mlp + mean, `learned` | 400 (300–600) | 0.0000–0.0018 |
| Recurrent, linear + attention, `learned` | 1,200 (400–1,700) | 0.0000–0.0018 |
| Recurrent, linear + attention, `none` | 1,500 (1,300–3,100) | 0.0000–0.0004 |
| Recurrent, interaction_mlp + mean, `none` | 4,200; 2 of 5 seeds not in 6,000 | 0.009, 0.018, 0.053, 0.126, 0.127 |
| Feedforward, interaction_mlp + mean, `none` (no history) | never | 0.279–0.289 |
| Recurrent, linear + mean, `none` | never | 0.800–0.810 |
| Floor: an MLP on (smaller value, larger value, step number), which has no binding | | 0.200–0.208 |

All [measured]. Reading:

- A recurrent binding brain under `none` **does** recover the binding: every seed ends below the
  binding-free floor (0.20), which already includes what elapsed time gives away. Against `learned`
  on the same shape it is 1.25× slower on linear + attention (1,500 against 1,200) and 10.5×
  slower on interaction_mlp + mean (4,200 against 400), where 2 of 5 seeds had not reached the
  criterion.
- A feedforward brain stays at the per-frame floor: blind.
- Linear + mean with an LSTM stays at 0.80, which is the trend alone (the start difference is
  0.06 of the 0.0753 null variance, 0.79, by arithmetic): history adds nothing to sums.
- Limits: one toy dynamic, supervised, full sequences. TD learning with sequential replay is
  [unmeasured]. Twins whose rules are equal can never be recovered, and the compiler cannot tell
  the two cases apart.

### 13.2 Carried from v1 and v2 (unchanged, cited)

| | Result | |
|---|---|---|
| Same-id transfer, 10 seeds | declaration key 0.020 untrained, 100 steps; today's loader 0.187, 275; by slot position 0.435, 475; scratch 225–250 | measured |
| Many-to-one | §3.6 | measured |
| Rename | declaration key cold: 0.125, 225 steps = scratch | measured |
| Effect twins | `none` blind (0.3385, null 0.340); catalog table by effect id 0.005 / 0.0004; by position 1.3 | measured |
| `learned` on linear + mean | value swap ≤ 7e-15; which twin is present 3.1–7.6 | measured |
| Near-twins | §6 R2 | measured |
| Survey | 69 compilable levels, 17 `token_set`, none aspatial, none with effects or exposed item-profile variables | measured |
| Root counts for `traits: []` | §9 | measured |
| Distinct identity keys = capacity on all 17 `token_set` levels (`keycheck.py`) | §2.2 | measured |
| `ParameterDict` refuses keys such as `items`, `type` | §3.4 | measured |
| Item payload, dynamic tables, DB layout, evaluation schema, selector validation | §2.4, §5.2, §2.2 | read |
| Captures EQUAL under key-indexed tables and under `traits: []` | | inferred |
| Family hashes move on every pack at step 5; ratchet 329 → 332 | | inferred |
| Greedy action under the many-to-one offset; RL transfer | | unmeasured |

## 14. Not this lane

- Item-type facts and item traits (P4). A profile with no exposed variable is invisible to every
  brain.
- The live half of N20: affordance-scope variable rows do not take their affordance's traits.
- Agent identity (§2.4).
- The L2 gate passed by a WAIT-only policy (699): recorded in entry 699, not this design's.
