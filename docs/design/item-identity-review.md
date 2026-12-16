# Item identity in observations: design review for #135

Status: **review, awaiting the owner's decision.** Nothing in this document is built, and no
contract has changed. Basis: `release-0.2.1` at `4ce88bea` (declaration schema 4.0.0, compiled
schema 1.94, checkpoint format 36, encoding `token-2.1`). Written 16 December 2026.

Labels, as in [token identity v3](token-identity-v3.md): **[measured]** run for this review on
CPU with real compiled packs or the real network classes; **[read]** read in the source at the
basis commit; **[inferred]** reasoned, not run; **[unmeasured]**; **[judgement]**.

The scripts and raw results are in
[`scripts/item_identity_135/`](../../scripts/item_identity_135/README.md).

## 1. The question

[Issue #135](https://github.com/tachyon-beep/hamlet/issues/135) asks for a declarable item
identity signal, and the owner asked for a review first: compare the exposed-state approach with
an explicit author-declared signal, decide what an observer may distinguish, and say whether the
meaning transfers between packs.

The standing ruling is v3's P4 ([VFS §9.2](../architecture/VFS.md#92-proposed-shape)): an item
token carries no profile, item instances are interchangeable to the brain, and a profile reaches
the brain only through its exposed variable rows. This review proposes revising P4. It does not
contradict the rest of v3; v3 §2.4 already names the mechanism for the day P4 is taken up.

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
  the variable row's `owner_slot` lane equals the item row's `item_slot`. The same lane name,
  `owner_slot`, means the holder's inventory slot on the item row. The docs do not say this.
- A spawn takes the lowest free arena row (`items/manager.py:431`), and the level-start batch
  runs in appearance-rule order (`manager.py:792-799`). So at reset, slot number follows rule
  order, which follows type.
- Item types cannot carry traits. The compiler refuses with "Item types carry no traits."
  (`universe/families.py:311-319`).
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
- The compiler is silent on the indistinguishable cases. Across 56 packs (4 exposures, 2 vision
  modes, 7 brains) there was no refusal, stamp or advisory for the first two rows. `check`
  printed "No indistinguishable actions". The third row is refused under `slot_identity: none`
  for feedforward set brains, as a variable twin (`TOKEN-IDENTITY`), and stamped `history_only`
  for the recurrent one.
- No observation or token hash sees the catalog. Renaming or reordering a type, or changing its
  behaviour, moves only `items_hash` and the resume hash. `token_type_schema_hash` never moved.

### 2.3 Whether a brain can use what it is given [measured]

A supervised task that needs type bound to position: the target is the sum over present items of
±1 by type times a function of position. 6,000 real worlds, 2 to 4 items, five seeds, 3,000 Adam
steps, error as held-out MSE over the null model's. A reader that knows how many of each type
exist, but not which is where, scores 0.313.

| Arm | `flat_mlp` | set, `interaction_mlp` + mean | set, linear + attention |
| --- | ---: | ---: | ---: |
| No exposed variable, slots independent of type | 1.071 | 1.003 | not run |
| Marker variable per type, identical descriptors, `learned` | 0.001 | **0.341** | 0.343 |
| Marker variable per type, different descriptors, `none` | not run | 0.342 | 0.341 |
| Type lane on the item row (simulated selector) | 0.001 | **0.0001** | 0.0002 |

- **The exposed-state route does not bind for set brains at this budget.** Both set brains stop at
  the counts-without-binding line. When the types of the items are shuffled at test time they do
  not notice (0.334 against the new labels, 0.340 against the old), so they are not using the
  slot join at all. With a type lane on the item row the same networks solve the task.
- This is an optimisation result, not a proof. At 15,000 steps the `interaction_mlp` + mean brain
  starts to leave the plateau after about step 13,000 (0.335 and 0.271 on two seeds). The
  attention brain was still flat at 8,000 steps on one seed.
- `flat_mlp` learns from markers, by absolute row position. Moved to slots it never saw occupied,
  its error rises to 1.17 to 1.28. The set brains with a type lane stay at 0.002 to 0.007.
- **There is an undeclared slot-order channel.** With no exposed variable and the real reset order
  (alpha rule first), both brains reach about 0.84, the ideal for a reader that knows only slot
  order (0.827). Evaluated on the opposite rule order they are worse than the null (1.59 to 1.63).
  The set brain has no row index, so it reads this from the `item_slot` lane.

Limits: one toy target, supervised, not RL. The selector arm widens the item row outside the
tree; it is not the built mechanism. Declaration reorder and cross-pack transfer were not run
for the selector arm. One shipped pack has two or more item types (`configs/test/items_smoke`,
on `flat_mlp`), so no shipped experiment depends on this today.

## 3. What the problem is

1. **The observation can be the same while the consequence differs, and the author cannot
   prevent it.** Type owns behaviour, and nothing exposes type. Types that share a profile cannot
   be told apart by any brain under any setting. That is a partially observed world the author
   did not choose. [measured]
2. **The supported workaround does not work for the brains it is meant for.** A marker variable
   per type needs one profile per type, costs one row per slot per profile, and the set brains do
   not bind it to the item within a practical budget. [measured]
3. **Type leaks anyway, through slot order.** The leak is undeclared, depends on appearance-rule
   order and breaks when the order changes. [measured]
4. **Nothing reports any of this.** [measured]

Is "identity without a synthetic state variable" coherent with "a token's identity is its
descriptor, never its name"? Partly. That principle governs the payload under `none`. `learned`
already keys by declaration, and v3 accepts that "an id is a promise between packs". The coherent
reading is that an item type is a declaration and gets what an effect gets: a learned row and
traits. The reading "the payload carries the name" is not coherent and is not proposed. [judgement]

## 4. Options

| | What the author writes | Separates shared-profile types | Set brains bind it | Contract change |
| --- | --- | --- | --- | --- |
| A. Report only | nothing | no | no | none |
| B. Exposed state, documented | a marker variable per type, one profile per type | no | not within budget [measured] | none |
| C. Type selector on the item token | whether each type's identity is observed | yes | yes [measured, simulated] | layout and observation hashes of packs that use it |
| D. Item traits | `traits: {role: [type, ...]}` in `items` | yes | needs C's lane | as C |
| E. Descriptor lanes (`exclusive`, `duration`, `cooldown`) in the payload | nothing | only where those differ | yes [inferred] | `token_type_schema_hash`, so all token transfer |
| F. Wait for step B groups | nothing now | then, yes | then, yes | at step B |

**A** closes problem 4 only. **B** is today's answer and section 2.3 measures its failure. **E** moves the
transfer hash for every pack and still cannot separate two types with equal facts.

**C** is the effect mechanism applied to items, which v3 §2.4 names: a compact `context_index`
lane on the `item` token selects a catalog entry, and `slot_identity: learned` gives that entry
a learned row keyed by its declaration. The generic machinery exists
(`catalog_selected_types`, `token_spec.py:1970`). [read]

**D** depends on C. A dynamic slot needs a per-row selector to gather trait membership, as effect
traits do. Multi-hot trait lanes in the payload would vary the width by pack. D is what carries
meaning across a rename, so C without D transfers only between packs that keep the type's id.

**F** is not a different design. In step B an item type becomes a group, and "which group is this
instance" is the same selector, needed for agent kinds as well.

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
- **The selector is a compact lane, not a payload feature.** `token_type_schema_hash` does not
  move, so token transfer between packs survives. The lane appears only on levels that declare
  an observed type, as the effect duration lane does (`token_spec.py:927`), so other packs keep
  their layout. [inferred]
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
| Invalidated checkpoints | Only packs that declare an observed type. All `flat_mlp` checkpoints of those packs. |

In 0.2.1, with no contract change:

1. A compiler finding and `check` report: item types whose behaviour differs and which this brain
   cannot tell apart.
2. A note in the items reference that a marker variable is positional for `flat_mlp` and did not
   bind for set brains, and that reset slot order follows appearance-rule order.
3. Documentation fixes found on the way (section 7).

### The strongest argument against deferring

The gap is real and measured, 0.2.1 is unreleased, and the cost is narrower than "break
everything again": the transfer hash does not move, the lane is conditional, and five shipped
packs declare item types. Step B's first cut might not include item groups, which would leave
#135 open with no date.

Why the recommendation still defers: the key is the open question step B answers. Built now, the
selector is keyed by type id and rekeyed by group within weeks, which breaks the same packs
twice, against the owner's rule that schema breaks are batched. No shipped pack needs it today.
The condition is that A44's acceptance includes this selector. If item groups are not in A44's
first cut, build C now on the type id.

### What would change this

- A real RL run in which a set brain learns type-dependent behaviour from markers. That would
  weaken section 2.3 and make B a fair interim.
- A step B plan without item groups in its first schema move.
- A pack the owner wants in 0.2.1 that has two types under a set brain.

## 6. Decisions for the owner

1. **Revise P4?** May an observer distinguish item types by authored identity, declared per type?
   Recommended: yes.
2. **The key.** Type (the step B group), or profile as v3 §2.4 wrote? Recommended: type.
3. **Timing.** With A44, or now on the type id? Recommended: A44, as an acceptance criterion.
4. **Under `none`.** Do observed types with equal traits refuse and stamp like variable twins?
   Recommended: yes.
5. **The slot-order channel.** Accept and document it, or remove it? Removing it means allocating
   slots independently of rule order, which changes replay. Recommended: document and report it
   now, and settle it in A44, where instance storage is redesigned.
6. **Descriptor lanes (E).** Should `exclusive`, `duration` and `cooldown` enter the payload?
   Recommended: no; it moves the transfer hash for a partial answer.
7. **The 0.2.1 finding.** A report, or a refusal? Recommended: a report. A refusal would stop
   packs that are deliberately partially observed, and there is no field yet to say so.

## 7. Found on the way

- `docs/architecture/OPEN_QUESTIONS.md:199-202` says the item slot field is "Not built". It is
  built (`token-2.1`).
- [VFS §5.1](../architecture/VFS.md#51-tokens) cites `IdentityKey` at `token_spec.py:1881` and
  `DegradationKind` at `:2016`. They are at `:1934` and `:2070`.
- v3 lists the item payload without `item_slot` and renders the item variable key with a
  per-slot element. The code uses element 0 and the `profile:name` label.
- The two meanings of the `owner_slot` lane are not documented.
- `name` and `icon` on an item type enter `items_hash`; only `description` is excluded
  (`items_config.py:121-160`). A display relabel probably refuses resume. [inferred]

## 8. Not done in this review

- No RL training. The evidence in section 2.3 is supervised.
- The selector, traits and the twin rule for items are not built or tested in the tree.
- Transfer with the selector (capacity, rename, trait added or removed) is reasoned from the
  effect mechanism, not measured.
- Nothing was run on CUDA.
