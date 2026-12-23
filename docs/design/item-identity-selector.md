# Item type identity: selector design for #135

**This design is built.** Use the [implemented choices](#implemented-choices-19-december-2026)
and [schema 5 groups](../config-schemas/groups.md). Sections 0–12 preserve the
proposal accepted on 16–17 December and its measurements. The type-id spelling,
hash forecasts and ordinal-only flat input there are historical.
Basis: `release-0.2.1` at `4ce88bea` (declaration schema 4.0.0, compiled schema 1.94,
checkpoint format 36, encoding `token-2.1`). Paths are under `src/townlet/`.

Labels: **[read]** read in the source at the basis; **[measured]** run for this design on CPU;
**[inferred]** reasoned, not run; **[judgement]**. Nothing here was run on CUDA.

The [item identity review](https://github.com/tachyon-beep/hamlet/blob/8158d9ce3/docs/design/item-identity-review.md) of 16 December 2026 motivated this design. It is kept in the Git history.
Section 9 anticipates the group implementation that A44 adopted.

## 0. The original proposal of 17 December

1. **A declared choice per item type.** `identity: observed` or `identity: interchangeable`,
   required.
2. **A selector on the item token.** Where a level has an observed type, each `item` row carries
   a compact `context_index` lane that selects a catalog entry: one per observed type, and one
   shared entry for all interchangeable types.
3. **Learned identity keyed by the type.** Under `slot_identity: learned`, each entry has one
   learned row, carried between packs by key.
4. **Item traits.** `traits: {role: [type, ...]}` at the root of `items`, read as learned vectors
   and carried by name.
5. **The twin rule for item types**, per brain, with the existing refusal and stamps.
6. **A report for aliased item types**, which ships in 0.2.1 ahead of everything else because it
   changes no contract.

Out of scope: any selector for `agent` tokens, a group DTO, descriptor lanes in the item
payload, and the join coordinate, which section 8 treats as its own decision.

## 1. Declaration

```yaml
items:
  traits:
    edible: [apple, pear]
    tool: [axe]
  item_types:
    - id: apple
      identity: observed
      # ...every other field, as today...
    - id: pebble
      identity: interchangeable
```

- **`identity`** on `ItemTypeConfig` (`config/items_config.py:116-163`): a required literal,
  `observed` or `interchangeable`, with no default. It is mirrored on `CompiledItemType`
  (`effects/programs.py:18-38`).
- **`traits`** on `ItemsCatalogConfig` (`items_config.py:184-198`): required, `{}` when there are
  none, the same `TraitRoles` type the other three families use (`config/trait_roles.py:12`).
  The entities are type ids.
- **New refusal:** a trait that lists an interchangeable type (`TRAIT_DECLARATION`). The shared
  entry cannot carry a trait for one of the types behind it.
- **Migration:** every existing type gets `identity: interchangeable` and every `items` root gets
  `traits: {}`. With the conditional lane (section 3), behaviour, layout, parameters and traces
  are unchanged.

Spellings considered and rejected [judgement]:

| Spelling | Why not |
| --- | --- |
| `observable: true` | On an effect it means "no token is published" (`config/effects_config.py:290`). An interchangeable item still publishes its token, so one word would mean two things. |
| `exposed_to: [agent]` | That is value exposure, tied to `readable_by` and normalisation (`config/variables_config.py:69, 146`). A46 extends it per observer. |
| A bool of any name | `false` would be a state with no name. The literal names both, and pairs with the brain's `slot_identity`. |

`identity` is a heavily used word here (`slot_identity`, `IdentityKey`). Section 12 confirms it.

## 2. One catalog mechanism for effects and items

The effect token already selects a catalog entry by `context_index`. Part of that code is
generic and part is written for effects by name. The item selector must not add a second name
branch (v3's third ban), so the effect-specific parts are generalised first. [read]

| Site | Today | Becomes | Moves |
| --- | --- | --- | --- |
| `universe/dto/token_spec.py:524-646` | Field `effect_catalog_contexts`; `__post_init__` branches on `"effect"` | `catalog_contexts`; one rule: a non-empty catalog means no per-slot context, otherwise one context per slot | Python only |
| `token_spec.py:898-930` | `context_index` hard-wired for `effect` | A table: `effect` always, `item` when catalogued | Layout of observed packs only |
| `token_spec.py:1864-1924` | Item context is the rank context per slot | With an observed type: one entry per observed type in declaration order, then the shared entry if any type is interchangeable | `observation_schema_hash` of observed packs |
| `token_spec.py:1929, 1998-2002` | No item kind; `_catalog_identity_key` raises unless `effect` | Kind `item_type`; a table from token type to kind and reference prefix. References are `item_type:<id>` and `item_type:*` for the shared entry | Stored identity keys gain rows on observed packs |
| `token_spec.py:2030-2067` | Table builders already generic | No change | Nothing |
| `token_spec.py:651-822` | Traits cover three families | Add `items` | Trait names appear only when published |
| `token_spec.py:1292-1350` | No item identity for the twin rule | One identity per observed type, signature its traits, plus the shared entry | Nothing |
| `agent/token_input.py:37-40` | Branch on `"effect"` | Choose contexts by whether the type has a selector lane | Nothing persistent |
| `agent/networks.py:134-262` | Tables and trait gather already generic | No change | Parameters `slot_embeddings.item` and `trait_embeddings.item.*` exist only on observed packs |
| `environment/token_publishers.py:703-777` | No type index on the item batch | Add the index tensor and write it before the visibility mask (`:775`) | Runtime only |
| `environment/vectorized_env.py:1175-1249` | No type lookup | One catalog-order map built at init, shared with effects | Nothing |
| `universe/compilers/observation.py:207-220` | `_identity_key` falls through to `"effect"` for any unknown kind | Table lookup. The fall-through is a latent mis-key | Nothing |
| `universe/families.py:311-319, 386-387, 471` | "Item types carry no traits." | `items` joins the traited families; that refusal is deleted | `items_hash` |
| `universe/token_hashes.py:82, 108` | Two hashed keys carry the `effect_` prefix | See section 3 | See section 3 |
| `universe/compiled.py:1098-1304` | Artifact key `effect_catalog_contexts` | `catalog_contexts` | Compiled schema |
| `training/checkpoint_utils.py:935-1074`, `training/transfer.py` | Keyed carry is generic | Tests only | Nothing |

**The catalog entry carries no static descriptor.** Every item entry's fixed payload is the rank
context, the same for all entries (`token_spec.py:1898`). Nothing is added to the item payload
schema (`token_spec.py:360-364`), so `token_type_schema_hash` does not move. The consequence:
under `slot_identity: none`, every observed type is a payload twin of every other, and traits
are the only thing that separates them.

## 3. Hashes and versions

Two choices decide what moves. [read]

**The lane: conditional.** The token roster is exact, so a zero-capacity `item` type still lists
its lanes in the hashed layout (`token_hashes.py:76-85`, `compiled.py:1091-1093`). A lane on
every item row would refuse resume on every pack, including packs with no items. A lane that
exists only where a level has an observed type moves only those levels.

**The two hashed keys: kept until A44.** `effect_catalog_context_refs` and
`effect_catalog_contexts` appear on every type entry of every pack. Renaming them moves the
layout and observation hashes everywhere. A build on the type id keeps those two literals as
wire names while the Python field is renamed; A44 renames them in its batch. This is a second
spelling in the hash payload until then, accepted under question 4 of section 12.

| Pack | What moves, with the conditional lane |
| --- | --- |
| No item arena | Nothing |
| Arena, no item types | `items_hash` (the root gains `traits`) |
| All types interchangeable | `items_hash`; traces equal |
| An observed type | `items_hash`, `layout_hash`, `observation_schema_hash`, `vfs_hash`; new parameters |

- Never moves: `token_type_schema_hash`, `brain_hash`. Token transfer survives the selector.
- Declaration schema: bumps, for the two required fields.
- Compiled schema: 1.94 to 1.95. The loader refuses on a mismatch (`compiled.py:1038`).
- Checkpoint format: no bump; the hashes refuse resume where it matters. [inferred]
- Encoding and transport versions: no bump.

## 4. Runtime

- **Ground and held:** the same lane, holding the catalog index of the instance's type as an
  integer in float32. Interchangeable types map to the shared index.
- **Hidden:** the existing mask zeroes the lane (`token_publishers.py:775`), and the input
  assembler masks by presence (`agent/token_input.py:70-72, 110`).
- **Empty slot:** zero.
- **Exactness:** an integer with no division, so the CPU and CUDA reciprocal concern that
  `item_slot` has (`token_publishers.py:736-740`) does not arise. [inferred; CUDA untested]
- **Replay:** no random draw is involved.
- **Cost:** one index tensor per tick, one gather, and one float per item slot in the
  observation.
- **`flat_mlp`:** receives the raw ordinal, as it does for effects. It depends on declaration
  order, and resume already refuses a reorder.

## 5. The twin rule for item types

Identities are each observed type, whose signature is its traits, and the shared entry, which
has none. Presence always varies, because the type is dynamic.

| Brain | `none`, equal traits | `learned` |
| --- | --- | --- |
| `flat_mlp` | No check | not applicable |
| Feedforward set brain | Refuse (`TOKEN-IDENTITY`) | No check |
| Recurrent set brain | `history_only` stamp and R6 | No check |
| Linear row encoder with `mean` | Refuse | Compiles; `sums_only` where item capacity is 2 or more |

- An observed type with no trait under `none` cannot be told from the interchangeable ones. This
  design treats that as a twin pair with the shared entry and refuses it. Section 12 asks.
- The refusal text says that an item's token carries where it is, whether it is carried and its
  traits, not its type or what its commands do. It names three ways out: `learned`, a trait, or
  `identity: interchangeable`.

## 6. Transfer

Learned rows carry by key and traits by name, as for effects. [read: the carry is generic;
inferred for items]

| Change in the target pack | Result | `strict_complete` |
| --- | --- | --- |
| Item capacity | Table carried whole | accepts |
| Type declarations reordered | Carried by key | accepts |
| Type renamed | Old row dropped, new row cold; traits carry | refuses |
| A trait gains or loses its last carrier | Cold or dropped trait | refuses |
| Trait membership changes only | All vectors carry | accepts, silently |
| Observed to interchangeable | Row dropped | refuses |
| Interchangeable to observed | Row cold | refuses |
| Observed type added or removed | Cold or dropped | refuses |
| Interchangeable type added or removed | No key change, unless the shared entry appears or disappears | accepts |

`partial` carries the rest in every row. Two things are silent today, for effects too: a
trait-membership change, and the shared row carrying when the set of types behind it changed.

## 7. The 0.2.1 report (no contract change)

A `check` report, R9, listing pairs of item types that are both:

- **Behaviourally distinct:** the canonical identity of (`exclusive`, `duration`, `cooldown`,
  on-pickup, on-use and on-drop commands, and custom verbs with their commands) differs. `id`,
  `name`, `icon`, `description`, `item_profile` and appearance rules are excluded.
- **Aliased for this brain.** Under `none`: the two profiles publish equal multisets of
  variable signature and traits. Under `learned` and `flat_mlp`: the types share a profile, or
  neither profile exposes a variable.

The text carries two caveats. Custom-verb action names contain the type id, so the action mask
may separate what the observation does not. And "separated" means row presence only: the review
measured that set brains do not bind such a row to its item with today's coordinate.

## 8. The join coordinate

This is a separate decision from the selector, and heavier. The review measured that set brains
do not learn the item-to-state join with `s / capacity`. Re-encoding it changes what every
item-bearing pack observes and bumps the encoding version, which is inside the transfer hash
(`token_hashes.py:52`). Token transfer from older checkpoints then stops on every pack.

Section 11.2 and 11.3 measure candidate encodings and ordinary item state through the join.
Section 11.4 concludes that re-encoding is a partial fix and proposes joining inside the encoder
instead.

## 9. Mapping onto A44 groups

| | Built on the type id | Built with A44 |
| --- | --- | --- |
| Key | `(item_type, <type id>)` | `(group, <group name>)` |
| Where `identity` sits | The item type | The group declaration |
| Traits | The `items` root | The groups family |
| Selector rule | `effect` always, `item` when catalogued | One rule for every dynamic type: a lane where the catalog is non-empty |
| The two `effect_` hash keys | Kept | Renamed in the batch |
| Learned rows from the other build | | Go cold; no shim |

Not to be built before A44, so that it is not pre-empted: an `agent` entry in the selector
table; a `group` or `agent` identity kind; an `agent` owner kind; a key by profile; any table
sized by capacity (v3's first ban holds because the table has one row per entry); a group DTO.

## 10. Tests and build order

| # | Test | Mutant it must kill |
| --- | --- | --- |
| T1 | The rule table of section 5 against compile outcomes and swap probes | Shared entry left out of the twins; traits ignored |
| T2 | Two present observed items: exchanging their selectors moves the pooled output with a random table, and not with a zero table | Gather by slot; lane read from `item_slot` |
| T3 | Two interchangeable types give bit-identical observations, ground and held | An entry per interchangeable type |
| T4 | Hidden and empty rows are all zero; the observation equals the no-item world | Selector written after the mask |
| T5 | Migrated packs keep `layout_hash`, `observation_schema_hash` and every slot binding | Unconditional lane; a hashed key renamed |
| T6 | `token_type_schema_hash` equal with and without an observed type | A payload feature added |
| T7 | Same seed: every shared parameter and the RNG state are equal with and without the table | A table initialised with a draw |
| T8 | Carry by key across reorder, capacity 2 to 4, rename, and an observed/interchangeable flip | Carry by index; a slot in the key |
| T9 | Strict and raw transfer paths, as v3 T4 and T5, for `item` | Item table left out |
| T10 | Refusals: missing `identity`; missing `traits`; a trait on an interchangeable type | A default |
| T11 | No comparison with `"effect"` or `"item"` in the input assembler, `identity_keys` or `presence_varies`; an `agent` type with an empty catalog builds unchanged | A name branch |
| T12 | R9 fires for same-profile types with different on-use; not for a rename-only pair; not when rows separate them | Comparing ids; ignoring `exclusive` |
| T13 | Artifact round trip; a 1.94 artifact refuses | Loader trusting stored keys |
| T14 | Slot swap and appearance-rule reorder: the selector follows the instance | Selector derived from the slot |

Steps, each leaving the tree green:

1. R9 and the documentation notes. In 0.2.1, no contract change. T12.
2. Rename to `catalog_contexts` and remove the name branches, keeping the two wire keys. T11, T13.
3. The declaration fields and the migration. `items_hash` moves. T10.
4. The conditional lane, contexts, publisher and identity kind, with a new test pack. T2 to T7, T14.
5. Item traits and the twin rule. T1.
6. Transfer tests. T8, T9.
7. Documentation.

All the steps are built. The report is in `check`, the notes are in the items reference, and A44
built steps 2 to 7 with the [implemented choices](#implemented-choices-19-december-2026).

## 11. Measurements [measured]

Supervised, CPU, five seeds per row, the repository's real network classes. Error is held-out
MSE over the null model's. Scripts and recorded results are in
[`scripts/item_identity_135/`](../../scripts/item_identity_135/README.md). These are toy
targets, not RL, and nothing was run on CUDA.

### 11.1 The selector with four types

Four item types with weights +1, −1, +0.5 and −0.5; the target needs type bound to position.
A reader that knows the type counts but not which is where scores 0.308. 3,000 steps.

| What the item row carries | `interaction_mlp` + mean | linear + attention | Unseen slots |
| --- | ---: | ---: | --- |
| A learned row per type (the design) | 0.0004 | 0.0005 | 0.010 and 0.007 |
| One ordinal lane | 0.0039 | 0.0235 | 0.088 and 0.073 |
| Traits only, two types sharing one trait | 0.818 | 0.821 | not relevant |

- **Declaration reorder, table carried by key:** the outputs are bit-equal on 10 of 10 models.
  Without carrying the table the error is 2.15.
- **Traits behave as section 5 assumes.** With two types sharing a trait and no per-type row,
  swapping those two types moves the output by exactly 0; every other pair moves it. The error
  matches the reference for a reader that merges those two types (0.802).
- **`flat_mlp` on the ordinal lane is weak:** 0.254 after 3,000 steps, still improving, and 10.8
  on unseen slots. Section 4's "receives the raw ordinal" is true but not a good answer for
  that brain. Question 8 in section 12.

The learned row was simulated by a subclass of the real set encoder that looks up a row by type
index and adds it to the item row, as effect rows do. It is not the built mechanism. The inputs
are real observations with the four-type labelling assigned outside the tree; a check shows
real four-type packs publish bit-identical observations.

### 11.2 The join coordinate

The marker task of the review (two types, a marker variable per type). Both join lanes are
replaced by the candidate code. The Fourier and binary codes need more lanes than exist, so the
rows are widened outside the tree.

| Join code | `interaction_mlp` + mean | linear + attention |
| --- | ---: | ---: |
| Today, `s / capacity` | 0.350 | 0.343 |
| `s` (integer spacing) | 0.093 | 0.079 |
| Fourier, 4 frequencies | 0.0009 | 0.0009 |
| Fourier, 8 frequencies | 0.0017 | 0.0009 |
| Binary, 8 bits | 0.0016 | 0.0007 |

Those numbers have items in slots 0 to 3 only, which is what a real reset produces. Two harder
tests:

| | Today | Integer | Fourier 4 | Binary 8 |
| --- | ---: | ---: | ---: | ---: |
| Slots never occupied in training (`interaction_mlp`) | 0.67 | 2.96 | 0.62 | 0.62 |
| Trained and tested on all 13 slots (`interaction_mlp`) | 0.258 | 0.213 | 0.118 | 0.111 |

- More width and more training did not reliably fix today's coordinate. A 256-wide network scored
  0.348 on one seed. Three runs of 15,000 steps ended at 0.271, 0.284 and 0.335.
- A fixed-width code makes the join learnable where the slots were seen in training.
- **No code generalises to unseen slots.** The attention brain trained on four slots and tested
  across the arena is worse than the null with the Fourier code (1.59).
- With all 13 slots in use the codes reach 0.11 to 0.12, with training error near 0.035. That
  gap may be budget or data (5,000 worlds); it was not explored.

### 11.3 Ordinary item state through the join

Each item holds its own value, and the target is the sum of value times a function of position.
A reader with the values but no binding scores 0.1205.

| How the value reaches the brain | `interaction_mlp` + mean | Unseen slots |
| --- | ---: | ---: |
| Today's join | 0.130 | 1.96 |
| Integer join | 0.081 | 2.13 |
| Fourier 8 join | 0.0035 | 1.03 |
| Binary 8 join | 0.0082 | 1.07 |
| The value on the item's own row | 0.0004 | 0.05 |

- **Today's coordinate leaves ordinary item state unbound**, not only identity: 0.130 against
  the no-binding line of 0.1205. The attention brain is the same (0.1217).
- **Only the value on the item's own row generalises to unseen slots.**
- The values were written into real observations outside the tree, because a pack gives one
  initial value per profile. A check shows that write is bit-exact against real packs authored
  with other initial values. Two instances of one profile holding different values, and values
  that change during an episode, were not run in a real environment.

### 11.4 What the measurements mean for the design [judgement]

- The selector design holds: a learned row per type binds, survives slot changes and reorders
  exactly, and traits alias exactly the types that share them.
- Re-encoding the join coordinate (section 8) is a partial fix. It works on slots seen in
  training and nowhere else. It is not worth an encoding break on this evidence.
- The arm that works puts the state on the item's own row. The token contract forbids that in
  the payload, because the width would vary by pack. The same effect is available **inside the
  encoder**: the compiler already knows which item slot each item-state row belongs to, so the
  encoder can add each row's embedding into its item's embedding before pooling. That changes
  no payload, no layout and no encoding version; it changes the network, so it moves the brain's
  identity and needs its own check against v3's bans. It is unmeasured as such; the widened-row
  arm is its proxy. This design proposes it as the join answer to measure in A44.

## 12. Design questions and recommendations

The numbers are used by the decisions and the implementation table below.

1. **A conditional lane.** It spares packs without observed types, at the cost of two selector
   rules until A44. Recommended.
2. **An observed type with no trait under `none`** is a twin of the shared entry. It could be
   refused or only reported. Recommended: refused, as for variables.
3. **A learned row for the shared entry.** A row per entry is simpler and carries between
   packs as "an anonymous item". Recommended.
4. **The two `effect_`-prefixed hash keys** in a build before A44. Recommended: keep them and
   rename in A44's batch.
5. **Spelling:** `identity: observed | interchangeable`.
6. **The join (sections 8 and 11.4):** re-encode the coordinate, or join inside the encoder.
   Recommended: do not re-encode. Measure the encoder-side join in A44 and decide then. Until
   then, set brains should be assumed not to bind item state to its item.
7. **Trait-membership changes on transfer:** whether to report them, for effects too. Today
   they are silent.
8. **`flat_mlp` and the ordinal:** accept a weak signal for that brain, as for effects, or give
   it a one-hot of the catalog index. A one-hot varies the flat layout by pack, which is already
   true of `flat_mlp`. Recommended: accept the ordinal now and measure a one-hot in A44.

<a id="rulings-and-what-remains"></a>

### Decisions and what remains

Recorded 17 December 2026.

**Decided as design choices.**

- Question 5: the spelling is `identity: observed | interchangeable`.
- The recommendation stands as a whole: the key is the item type, and v3's P4 is revised.

**Settled by the standing requirements, and accepted on 17 December.** These
follow from a rule the release already works under.

- Question 2: refuse. A variable in the same position is refused today, and one rule covers
  both.
- Question 4: keep the two `effect_`-prefixed hash keys until A44. Renaming them moves hashes
  on every pack with no change in behaviour.
- Question 6: do not re-encode the join now. It bumps the encoding version, which breaks token
  transfer, on evidence from supervised toy tasks alone. Until A44 measures an encoder-side
  join, assume set brains do not bind item state to its item.
- Question 7: report trait-membership changes on transfer, for effects too. They are silent
  today.

The review settled two more points.

- Facts such as duration and cooldown stay out of the item payload. Adding them would stop token
  transfer on every pack and still could not separate two types with equal values.
- The aliased-types finding is a report, not a refusal, because a pack may be partially observed on
  purpose.

**Left to A44.**

- Question 1: a conditional lane is right only if the selector is built before A44. If A44
  moves the layout hash on every pack anyway, a conditional lane spares nothing and costs a
  second selector rule. Decide it inside A44.
- Question 8: needs the one-hot measurement.
- Question 3: the shared entry gets a learned row unless A44's measurements argue against it.
  This is a design choice and no rule decides it.

## Implemented choices, 19 December 2026

Schema 5.0.0, compiled schema 1.95 and checkpoint format 37 replace
the versions at the basis. The declared join enters `brain_hash`. Encoding
stays at `token-2.1` and transport at `compact-1`.

The [18 December decisions](a44-groups-and-capacity.md#rulings-18-december-2026)
and [M1 and P3 report](../experiments/a44-encoder-join.md) resolve the choices
above. The current key vocabulary and agent constraints are in
[token identity v3 §2.4](token-identity-v3.md#24-items-and-agents).

| Question | A44 implementation |
| --- | --- |
| 1 | A compact `context_index` lane exists only if at least one item group is observed. In a mixed catalog the observed groups come first, followed by a single shared `*` entry. |
| 2 | A traitless observed entry and `*` are twins under `none`. Apply §5's per-brain rule, including `history_only` on a recurrent binding encoder. A single entry alone has no twin. |
| 3 | Under `learned` each entry gets a row keyed by group, including `*` when present. |
| 4 | The artifact uses `catalog_contexts`. The hash payload keeps `effect_catalog_contexts` and `effect_catalog_context_refs`, as decided on 18 December. |
| 5 | Declare `identity: observed` or `identity: interchangeable` on the item group. Put item traits in `groups.traits`. Only observed groups can carry these traits. |
| 6 | A `token_set` declares `item_join: coordinates` or `item_join: members`. Both retain the slot lanes per A44 question 4(a). The latter adds value-weighted member projections to the owner encoding. |
| 7 | Transfer reports group changes and published trait membership changes, including effects. |
| 8 | A `flat_mlp` replaces the item selector ordinal with a presence-masked one-hot at network input. Replay keeps the compact lane. The effect selector is unchanged. |

The four-group flat confirmation passed the 0.01 relative MSE cutoff on all
five seeds. The member join passed all 40 production seen-slot tests. Several
unseen-slot errors remained large. These are supervised readout results.
The [original #135 scripts](../../scripts/item_identity_135/README.md) retain
the pre-A44 evidence separately. Sharing one profile across item types was
possible at the basis. Schema 5 gives each group its own roster, even when
two rosters contain identical declarations.
