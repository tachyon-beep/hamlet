# Item identity in observations: design review for #135

**This is a historical review, written on 16 December 2026.** The owner accepted
this recommendation on 16 December and confirmed it on 17 December, including the change to v3's
P4 and the choice of type as the key. Sections 2–4 describe `release-0.2.1`
at `4ce88bea`, before report R9 (declaration schema 4.0.0, compiled schema 1.94,
checkpoint format 36, encoding `token-2.1`).

**The design is built.** See the [implemented selector](item-identity-selector.md#implemented-choices-19-december-2026)
for the group declaration and the [M1 and P3 measurements](../experiments/a44-encoder-join.md)
for the production join. The experiments below are the earlier controls.

Labels, as in [token identity v3](token-identity-v3.md): **[measured]** run for this review on
CPU with real compiled packs or the real network classes; **[read]** read in the source at the
basis commit; **[inferred]** reasoned, not run; **[unmeasured]**; **[judgement]**.

The scripts and raw results are in
[`scripts/item_identity_135/`](../../scripts/item_identity_135/README.md). The join-scale runs in
section 2.4 first used a variant outside the tree; `results/join_repro.txt` reproduces them from
the tree. Later measurements, including ordinary item state through the join and the selector
with four types, are in the [selector design](item-identity-selector.md#11-measurements-measured).
An independent reviewer checked a draft of this document against the code and the raw results,
and its corrections are folded in.

## 1. The question

[Issue #135](https://github.com/tachyon-beep/hamlet/issues/135) asks for a declarable item
identity signal, and the owner asked for a review first: compare the exposed-state approach with
an explicit author-declared signal, decide what an observer may distinguish, and say whether the
meaning transfers between packs.

At the time of review the [v3 rule](../architecture/VFS.md#earlier-decisions)
made item instances interchangeable on the item token. A profile reached
the brain only through its exposed variable rows. v3 calls the matching scope decision P4 ("no
item-type facts and no item traits", v3 §0). This review proposes revising it, by the mechanism
v3 §2.4 names for the day P4 is taken up.

It also disagrees with two premises, and the owner should know that before reading on:

- The original v3 §2.4 said "the row-to-item join does not need the embedding". Section 2.4 measures that
  join failing with today's coordinate.
- The 16 December ruling says "A slot links an instance to its exposed state"
  ([OPEN_QUESTIONS](../architecture/OPEN_QUESTIONS.md#item-identity)). The link is there in the
  tensor. The set brains did not learn to use it.

## 2. What is true today

### 2.1 The contract [read]

- The `item` token carries position, egocentric offset, `carried`, `item_slot`, `owner_slot` and
  `owner_slot_applicable` (`universe/dto/token_spec.py:360-364`). It has no type or profile lane
  and no identity key: `identity_keys` returns `()` for it (`token_spec.py:1991-1993`).
- An item **type** and an item **profile** are different things. A type
  (`config/items_config.py:116-163`) owns behaviour: its pickup, use and drop commands, custom
  verbs, duration, cooldown and `exclusive`. A profile is a named set of variables. Every type
  names exactly one profile, and several types may share one.
- A profile variable publishes one `variable_element` row per item slot. A row is present only
  when the slot's occupant has that profile and is visible (`environment/token_publishers.py:1189-1190`).
  The key is `(variable, name, 0, item_profile, profile)`, with no slot in it.
- The only join between "what kind" (a variable row) and "where" (the item row) is a float match:
  the variable row's `owner_slot` lane equals the item row's `item_slot`, both `s / item_capacity`
  in float32. On the item row, the lane named `owner_slot` means the holder's inventory slot
  instead ([items reference](../config-schemas/items.md#actions)).
- A spawn takes the lowest free arena row (`items/manager.py:431`), and the level-start batch
  runs in appearance-rule order (`manager.py:770-799`). So at reset, slot number follows rule
  order, which follows type.
- Item types cannot carry traits. The compiler refuses with "Item types carry no traits."
  (`universe/families.py:387`).
- A type id appears nowhere in the token spec. The twin rule (`binding_findings`) covers
  variables, affordances and effects, and never item types.

### 2.2 What an observer can distinguish [measured]

Two types, `alpha` and `beta`, with different effects on use, on a 5×5 grid. Each cell compares
the full observation tensor with "the item is alpha" against "the item is beta", everything else
equal.

| Exposure | Ground | Held | What differs |
| --- | --- | --- | --- |
| Neither type exposes a variable | identical | identical | nothing |
| Both types share one profile, which exposes a variable | identical | identical | nothing |
| Separate profiles, variables with identical descriptors | differ | differ | only which row block is present |
| Separate profiles, different descriptors | differ | differ | row block and three value lanes |

- The `item` rows are bit-identical in every cell. After one `USE` the worlds diverge
  (energy 0.75 against 0.45). So in the first two rows the observation is the same while the
  consequence of the next action differs.
- In the third row the distinguishing signal is positional. The two rows are equal lane for
  lane; the block they sit in moves when the profile declarations are reordered.
- Reordering the type catalog changes no observation. Swapping appearance-rule order swaps the
  arena slots, which changes the `item_slot` lane.
- Hidden items contribute nothing: with partial vision, a far item leaves the item rows and all
  26 item-scope variable rows at zero, and the observation equals that of a world with no item.
- The compiler says nothing about item types. Across 56 packs (4 exposures, 2 vision modes,
  7 brains) no refusal, stamp or advisory names the first two rows. The linear, mean-pooled
  brain carries its usual `sums_only` stamp on `item`, which is about sums and not about types.
  The third row is refused under `slot_identity: none` for feedforward set brains, as a variable
  twin (`TOKEN-IDENTITY`), and stamped `history_only` for the recurrent one.
- `check` was run on 4 of those packs for 30 ticks and did not mention item types. Its sampled
  walk never held an item, so this is weak evidence. It has no report for observation aliasing
  between item types. [read]
- No observation or token hash sees the catalog. Reordering types or changing a type's behaviour
  moves only `items_hash` and the resume hash. Renaming a type also moves
  `items_appearance_hash`. `token_type_schema_hash` never moved.

### 2.3 Whether a brain can use what it is given [measured]

A supervised task that needs type bound to position: the target is the sum over present items of
±1 by type times a function of position. 6,000 real worlds, 2 to 4 items, five seeds, 3,000 Adam
steps with the learning rate decaying to zero, error as MSE over the null model's on 709 worlds
never seen in training. On those worlds, a reader that knows how many of each type exist, but
not which is where, scores 0.337.

| Arm | `flat_mlp` | set, `interaction_mlp` + mean | set, linear + attention |
| --- | ---: | ---: | ---: |
| No exposed variable, slots independent of type | 1.071 | 1.003 | not run |
| Marker variable per type, identical descriptors, `learned` | 0.001 | **0.341** | 0.343 |
| Marker variable per type, different descriptors, `none` | not run | 0.342 | 0.341 |
| Type lane on the item row (simulated selector) | 0.001 | **0.0001** | 0.0002 |

- **With today's join coordinate, the set brains do not bind a marker to its item.** Both stop
  at the counts-without-binding line. When the items' types are shuffled at test time they do
  not notice (0.334 against the new labels, 0.340 against the old), so they are not using the
  slot join. With a type lane on the item row the same networks solve the task.
- The plateau survives more budget, a constant learning rate and more width. At 12,000 steps
  with a constant rate, five seeds give 0.349 (0.345 to 0.360). A 256-wide network gave 0.348 on
  one seed. In the first long runs, one seed of three began to leave the plateau after about
  13,000 steps (0.271).
- `flat_mlp` learns from markers, by absolute row position. Moved to slots it never saw occupied,
  its error rises to 1.23 to 1.28. The set brains with a type lane stay low (arm means 0.004 and
  0.007; the worst seed 0.018).

Limits: one toy target, supervised, not RL, two types. The type lane is a ±1 lane added to the
item row outside the tree under `none`; it is a proxy for the selector, not the built mechanism.
More than two types, traits alone, declaration reorder and cross-pack transfer were not run for
it. One shipped pack has two or more item types (`configs/test/items_smoke`, on `flat_mlp`), so
no shipped experiment depends on this today.

### 2.4 The join coordinate is the obstacle [measured]

The reviewer multiplied the two join lanes (`item_slot` on the item row, `owner_slot` on the
variable row) by 13, the item capacity, so that neighbouring slots differ by 1 instead of 0.077.
Nothing else changed. Five seeds each:

| Marker variable, identical descriptors, `learned` | Error | Seeds |
| --- | ---: | --- |
| `interaction_mlp` + mean, today's coordinate, 12,000 steps | 0.349 | 0.345 to 0.360 |
| `interaction_mlp` + mean, lanes ×13, 3,000 steps | 0.274 | 0.207 to 0.345; two of five still on the plateau |
| `interaction_mlp` + mean, lanes ×13, 12,000 steps | 0.086 | 0.077 to 0.100 |
| linear + attention, lanes ×13, 3,000 steps | 0.085 | 0.077 to 0.099 |

- The join becomes learnable once the coordinate is spread out. So the failure in section 2.3
  belongs to the `s / capacity` encoding, not to exposed state as such.
- It is still about 800 times worse than the type lane, and it does not generalise to slots
  unseen in training (error 1.3 to 3.0).
- This reaches past item identity. Every exposed item variable reaches its item through this
  join. A later run with a per-item value confirmed it: with today's coordinate the set brains
  sit at the no-binding line (0.130 against 0.1205). [measured; selector design section 11.3]

### 2.5 The slot-order channel [measured]

With no exposed variable and the real reset order (alpha rule first), both brains reach about
0.84. The ideal for a reader that knows only slot order is 0.827 (computed on a 1,000-world
sample). Evaluated on the opposite rule order they are worse than the null (1.59 to 1.63). The
set brain has no row index, so it is presumably reading the `item_slot` lane. [inferred; no
ablation]

## 3. What the problem is

1. **The observation can be the same while the consequence differs, and the author cannot
   prevent it.** Type owns behaviour, and nothing exposes type. Types that share a profile cannot
   be told apart by any brain under any setting. That is a partially observed world the author
   did not choose. [measured]
2. **The supported workaround is weak for the brains it is meant for.** A marker variable per
   type needs one profile per type and costs one row per slot per profile. With today's join
   coordinate the set brains do not bind it to the item. With a rescaled coordinate they partly
   do. [measured]
3. **Type leaks anyway, through slot order.** The leak is undeclared, depends on appearance-rule
   order and breaks when the order changes. [measured]
4. **Nothing reports any of this.** [measured]
5. **The item-state join is weak for every exposed item variable**, not only for identity
   (section 2.4). [measured for markers; inferred for other variables]

Is "identity without a synthetic state variable" coherent with "a token's identity is its
descriptor, never its name"? Partly. That principle governs the payload under `none`. `learned`
already keys by declaration, and v3 accepts that "an id is a promise between packs". The coherent
reading is that an item type is a declaration and gets what an effect gets: a learned row and
traits. The reading "the payload carries the name" is not coherent and is not proposed. [judgement]

## 4. Options

| | What the author writes | Separates shared-profile types | Set brains bind it | Contract change |
| --- | --- | --- | --- | --- |
| A. Report only | nothing | no | no | none |
| B. Exposed state, documented | a marker variable per type, one profile per type | no | no, with today's coordinate [measured] | none |
| C. Type selector on the item token | whether each type's identity is observed | yes | yes [measured on a proxy, two types] | layout and observation hashes of packs with item types |
| D. Item traits | `traits: {role: [type, ...]}` in `items` | yes | needs C's lane | as C |
| E. Descriptor lanes (`exclusive`, `duration`, `cooldown`) in the payload | nothing | only where those differ | yes [inferred] | `token_type_schema_hash`, so all token transfer |
| F. Wait for step B groups | nothing now | then, yes | then, yes | at step B |
| G. Re-encode the join coordinate | nothing | no | partly [measured] | observation values of every pack with items |

**A** closes problem 4 only. **B** is today's answer; section 2.3 measures its failure with
today's coordinate, and it can never separate types that share a profile. **E** moves the
transfer hash for every pack and still cannot separate two types with equal facts.

**G** answers problem 5, not problem 1. Rescaling makes the join learnable but leaves it far
behind a type lane and poor on unseen slots. The right encoding is an open design question: an
integer-spaced coordinate changes meaning with capacity, and a one-hot would vary the payload
width by pack, which the token contract forbids. Putting exposed values on the item row has the
same width problem. G changes what every item-bearing pack's observations contain, so it needs
an encoding version move.

**C** is the effect mechanism applied to items, which v3 §2.4 names: a compact `context_index`
lane on the `item` token selects a catalog entry, and `slot_identity: learned` gives that entry
a learned row keyed by its declaration. Only part of the machinery is generic today
(`catalog_selected_types`, `token_spec.py:1970`). The rest is written for effects: the input
assembler branches on the name `effect` (`agent/token_input.py:37`), `_catalog_identity_key`
raises for any other type (`token_spec.py:1999`), the catalog field is named
`effect_catalog_contexts`, and the identity vocabulary has no item member. Those must be
generalised first, or the work breaks v3's third ban. [read]

**D** depends on C. A dynamic slot needs a per-row selector to gather trait membership, as effect
traits do. Multi-hot trait lanes in the payload would vary the width by pack. D is what carries
meaning across a rename, so C without D transfers only between packs that keep the type's id.

**F** is not a different design. In step B an item type becomes a group, and "which group is this
instance" is the same selector. Whether agent kinds get one too is step B's question; v3's first
ban reserves it, and this review does not answer it.

**Against v3's four bans** (C with D): no per-slot embedding (the table has one row per type);
no slot index in a key; no single-owner assumption. The third ban, no branching on the names
`item` or `effect`, holds only if the effect-specific code above is generalised first.

## 5. Recommendation [judgement]

**Decide now that item type identity is observable when the author says so, by C with D. Build
it in step B's first schema move (A44), keyed by the group declaration. In 0.2.1, ship only the
parts that change no contract.**

The design:

- **The author decides, per type, with a required field.** A sketch (the spelling is open):
  `identity: observed` or `identity: interchangeable`. This keeps "items are interchangeable" as
  a choice and makes the partially observed case deliberate. Effects already work this way
  (`observable`, required, `config/effects_config.py:290`).
- **The key is the type, not the profile.** v3 §2.4 said "keyed by the declared profile".
  Behaviour hangs on the type and types share profiles, so a profile key cannot fix problem 1.
  In step B the type is the group, which is why the build belongs there.
- **The selector is a compact lane, not a payload feature.** `token_type_schema_hash` hashes
  payload features only (`universe/token_hashes.py:52-60`), so it does not move and token
  transfer between packs survives. [read] The effect selector lane is unconditional
  (`token_spec.py:903-910`). An unconditional item lane would move the layout hash of **every**
  pack, including packs with no items: the token roster is exact, so a zero-capacity `item` type
  still lists its lanes in the hashed layout (`universe/token_hashes.py:76-85`,
  `universe/compiled.py:1091-1093`). A lane that appears only where a type is observed spares
  the others, at the cost of a second selector rule until A44. The detailed design recommends
  the conditional lane. [read]
- **Renaming the effect-specific catalog field is not free.** Two hashed payload keys carry the
  `effect_` prefix on every type entry of every pack (`token_hashes.py:82`, `:108`). Renaming
  them moves the layout and observation hashes everywhere, so a build before A44 keeps those
  two key names. [read]
- **An interchangeable type selects one shared entry.** In a pack that mixes observed and
  interchangeable types, every interchangeable instance selects the same catalog entry, so they
  stay indistinguishable from one another.
- **Under `none`, a type is known only by its traits.** Two observed types with equal traits
  follow the existing twin rule: refuse for feedforward set brains, stamp for recurrent ones.
- **`flat_mlp` receives the catalog ordinal** and stays positional, as it is for everything else.

Intended behaviour under the issue's cases, to be confirmed by test at build:

| Case | Behaviour |
| --- | --- |
| Slot swap | The selector travels with the instance. [measured in simulation] |
| Reorder type declarations | Catalog indices change; the learned table carries by key. Resume refuses (`items_hash`), as today. |
| Ground and held | The same lane in both. |
| Hidden item | Presence 0, payload zero, selector masked, as effects. |
| Capacity change | Table carries whole. Resume refuses (`layout_hash`), as today. |
| Rename a type | That row goes cold; its traits carry by name. |
| Type gains or loses a trait | `observation_schema_hash` moves on that pack. `partial` transfer carries the rest. |
| Invalidated checkpoints | With the conditional lane: resume for packs with an item catalog (the new required fields move `items_hash`), and layout for packs that declare an observed type. Token transfer survives the selector. |

In 0.2.1, with no contract change:

1. A compiler finding and `check` report. Two types are **behaviourally distinct** when their
   canonical interactions, duration, cooldown or `exclusive` differ. They are **aliased for this
   brain** when they share a profile, or when no published row separates their profiles for it
   under the existing twin rule. The finding lists pairs that are both.
2. A note in the items reference that a marker variable is positional for `flat_mlp`, that set
   brains did not bind item state to its item with today's coordinate, and that reset slot order
   follows appearance-rule order.
3. Documentation fixes found on the way (section 7).

*Landed since:* all three. The finding is `check` report R9, "Aliased item types"
(`aliased_item_types` in `universe/compilers/observation.py`; worded in
[v3 §6](token-identity-v3.md#6-check-reports)). It compares every catalogued type, since what a
level can spawn is not a compiled fact. It is a report only: the artifact of every shipped pack
is byte-for-byte what it was, apart from the source digest every source edit moves. The note is
[what the brain sees of an item type](../config-schemas/items.md#what-the-brain-sees-of-an-item-type).

### The strongest argument against deferring

The gap is real and measured, 0.2.1 was unreleased at the time of review, and the cost is narrower than "break
everything again": the transfer hash does not move and five shipped packs declare item types.
A44 covers item groups (["One group mechanism for agents, items and affordances"](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/planning/release-0.2.1/ACTIVITIES.md#L164)) but has no acceptance criterion for observations and no
date, so deferring could leave #135 open indefinitely.

Why the recommendation still defers: the key is the open question step B answers. Built now, the
selector is keyed by type id and rekeyed by group when A44 lands, which breaks the same packs
twice, against the owner's rule that schema breaks are batched. The join coordinate (G) should
move in the same break. That move is heavier than the selector: the encoding version is part of
the transfer hash (`token_hashes.py:52`), so re-encoding the join stops token transfer from
older checkpoints on every pack. No shipped pack needs either today.

The deferral is only sound if it is anchored. Add this to A44's done-check: "An instance token
carries a selector for its group where the author declares the group's identity observed; item
traits compile; the item-state join is re-measured on a set brain and its encoding decided
(#135)." If item groups are not in A44's first cut, build C now on the type id.

### What would change this

- A real RL run in which a set brain learns type-dependent behaviour from markers. That would
  weaken section 2.3 and make B a fair interim.
- A step B plan without item groups in its first schema move.
- A pack the owner wants in 0.2.1 that has two types under a set brain.

## 6. Decisions for the owner

1. **Revise the interchangeable-items ruling (v3's P4)?** May an observer distinguish item types
   by authored identity, declared per type? Recommended: yes.
2. **The key.** Type (the step B group), or profile as v3 §2.4 wrote? Recommended: type.
3. **Timing.** With A44, or now on the type id? Recommended: A44, with the done-check sentence
   in section 5 added to it.
4. **Under `none`.** Do observed types with equal traits refuse and stamp like variable twins?
   Recommended: yes.
5. **The slot-order channel.** Accept and document it, or remove it? Removing it means allocating
   slots independently of rule order, which changes replay. Recommended: document and report it
   now, and settle it in A44, where instance storage is redesigned.
6. **Descriptor lanes (E).** Should `exclusive`, `duration` and `cooldown` enter the payload?
   Recommended: no; it moves the transfer hash for a partial answer.
7. **The 0.2.1 finding.** A report, or a refusal? Recommended: a report. A refusal would stop
   packs that are deliberately partially observed, and there is no field yet to say so.
8. **The join coordinate.** Section 2.4 says the item-state join is weak for every exposed item
   variable. Re-encode it, and when? Recommended: decide the encoding in A44 with a measurement
   on real item state, and move it in the same break as the selector. This touches the q53a
   ruling.

**Ruled, 17 December 2026.** The owner confirmed that accepting the recommendation was meant
as a whole. Decisions 1 to 8 stand as recommended: P4 is revised, the key is the type, the
build goes with A44, observed types with equal traits are refused and stamped like variable
twins, the slot-order channel is documented and reported now and settled in A44, descriptor
lanes stay out of the payload, the 0.2.1 finding is a report, and the join encoding is decided
in A44 with a measurement.

## 7. Found on the way

- `docs/architecture/OPEN_QUESTIONS.md:199-202` says the item slot field is "Not built". It is
  built (`token-2.1`). *Fixed.*
- [VFS §5.1](../architecture/VFS.md#51-tokens) cites `IdentityKey` at `token_spec.py:1881` and
  `DegradationKind` at `:2016`. They are at `:1934` and `:2070`. *Fixed:* the two lines were
  right at main 00f971ec, the commit that note cites; VFS now gives the lines at 4ce88bea and
  names the commit.
- v3 §2.1 labels the item variable key `default_item.charge`. The code's label is
  `profile:name`. *Fixed.*
- `name` and `icon` on an item type enter `items_hash`; only `description` is excluded
  (`items_config.py:121-160`). A display relabel probably refuses resume. [inferred]

## 8. Not done in this review

- No RL training. The evidence in sections 2.3 to 2.5 is supervised, on one toy target.
- Values that change during an episode were not tested through the join. A per-item value was,
  in the selector design.
- The selector, traits and the twin rule for items are not built or tested in the tree.
- Transfer with the selector (capacity, rename, trait added or removed) is reasoned from the
  effect mechanism, not measured.
- Nothing was run on CUDA.
