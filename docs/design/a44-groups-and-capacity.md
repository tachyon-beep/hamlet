# A44 groups and capacity: design and implementation plan

**Built, with one agent in each world.** The [authorship decision](../architecture/DECISIONS.md#authorship-and-collections)
supersedes the fixed `bag`, automatic inventory verbs and derived arena size in
the original proposal. The [current group contract](../architecture/VFS.md#91-capacity-and-storage)
and [editable pack examples](../../examples/collections/README.md) describe the implementation. Schema 5 declares the agent, items and affordances in one
[groups family](../config-schemas/groups.md). The agent's capacity remains 1.
[Section 7.2](#72-steps) records what was built. The [M1 and P3 report](../experiments/a44-encoder-join.md)
covers the supervised measurements for #135. Both `item_join` settings keep both
slot coordinates under [decision 4(a)](#rulings-18-december-2026).

This is also the design record for the first part of the work towards several agents in one
world. The independent review corrected the proposal on 17 December and the five recommendations
in §9.2 were accepted on 18 December. The basis, historical file and line references, comparisons of
alternatives and pre-implementation estimates below describe that proposal. Use
[VFS §9](../architecture/VFS.md#9-variable-groups-and-instancing) for the current
storage and observation contracts. The measurement results do not establish policy
learning or generalisation to untrained arena slots.

Basis: the release line at `f294a04a` (declaration schema 4.0.0, compiled schema 1.94,
checkpoint format 36, encoding `token-2.1`, transport `compact-1`). Paths are under
`src/townlet/` unless they start with `docs/`, `planning/`, `scripts/`, `configs/` or `tests/`.

Labels: **[read]** read in the source or a recorded decision at the basis, with file and line;
**[measured]** run for this plan on CPU, with how; **[judgement]** reasoning, not run and not
decided. Nothing here was run on CUDA, and nothing here says anything about CUDA.

In the original comparisons, **[compiled]** means a shipped pack compiled
by `scripts/a44_encoder_join/pack_census.py`. **[arithmetic]** marks estimates
computed from those counts. **[measured, toy]** marks supervised regression on
reset observations, with five seeds unless stated. The subsequent M1 and P3
measurements have their own protocol and source revisions.

Quotations of decisions use the wording recorded at the time. The
[decisions page](../architecture/DECISIONS.md) now states them in other words. Other quotations come from
the [activity list](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/planning/release-0.2.1/ACTIVITIES.md) and section 12 of
[the selector design](item-identity-selector.md). Where this plan recommends something that a
recorded decision words differently, it says which decision and what the change costs.

## Review and corrections (17 December 2026)

An independent review of this plan on 17 December checked its claims against the source, re-ran
part of the measurement and added probes of its own. This section records what it found, what
changed here, and what it checked and found correct. The probes this plan now relies on are in
`scripts/a44_encoder_join/`, re-run for this correction, with their output in
[`scripts/a44_encoder_join/results/`](https://github.com/tachyon-beep/hamlet/tree/23f0de1a4b6/scripts/a44_encoder_join/results). The `results/` text files cited on
this page, and those of [`scripts/item_identity_135/`](https://github.com/tachyon-beep/hamlet/tree/23f0de1a4b6/scripts/item_identity_135/results), are kept at that
revision.

**What the review found.**

- **The comparison of core designs was not like for like.** The plan recommended a block of rows
  per group in place of the selector lane decided on 17 December. Three inputs to that comparison
  were wrong.
  - It said the lane would be unconditional "because the batch moves the resume gate on every
    pack anyway". The decision's condition is that A44 "moves the layout hash on every pack anyway"
    [read: [selector design §12](item-identity-selector.md#rulings-and-what-remains)]. The plan's own table had the layout
    hash moving on at most six packs.
  - It gave `configs/test/items_smoke` 39 rows under blocks. Effect rows scale with item capacity,
    so the pack goes from 13 item, 13 member and 52 effect rows to 39, 39 and 156, and its
    `total_dims` from 487 to 1,423 [compiled, by a stand-in: section 2.7].
  - Its row formula left effect rows out, and it called the cost of per-group capacity a
    consequence of the first question when it is a separate choice.
- **"Packs and checkpoints break once" was false.** [q7](../architecture/DECISIONS.md#q7) and [q33](../architecture/DECISIONS.md#q33), both decided on
  12 December, add required per-group fields in A45 and A46. Every pack is rewritten again in each.
- **Two payload lanes were missing from the plan.** `item_slot` on the item row and `owner_slot`
  on its member rows hold the item's row number divided by the arena size. Under blocks they
  encode the block, so they encode the group, for every brain. The review also showed that the
  join's weakness on slots never seen in training comes from these two lanes alone (section 6.2).
- **The join's effect on `brain_hash` contradicted the selector design**, which says the join
  "moves the brain's identity" [read: [selector design §11.4](item-identity-selector.md#114-what-the-measurements-mean-for-the-design-judgement)].
- **Other faults:** variable traits had no home after agent variables move; two tests asked for a
  mid-episode checkpoint, which does not exist; the bag's isolation check does not apply to what
  the bag holds; `vfs_hash` moves on 34 packs, not "at most the 6"; random row allocation costs
  `flat_mlp` about ten times its error on the toy task; four consumers were missing from the
  state map; the staging had four faults; "the same mechanism for agents" was not examined beyond
  one agent group.

**What changed in the plan.**

- **The recommendation for the core design changed.** It was a block of rows per group, with no
  lane. It is now the decided design: one pooled item arena and a selector lane on the item row,
  present only where a level has an observed item group. Section 2.7 compares four designs like
  for like and says which facts decide it and what would reverse it.
- **Why it changed, in short.** On every shipped pack the two designs now give the same rows and
  the same hashes, so nothing shipped separates them. Blocks make `item_slot` carry the group,
  which needs a decided lane redefined before the twin rule is true. Blocks reserve rows per group,
  which multiplies rows for any world that mixes types up to a shared limit. The lane leaves the
  allocator and the rollback surface alone. What blocks still do better is in section 2.7.
- **The recommendation for the declaration stays** (a `groups` family now), on different grounds.
  The plan no longer claims one break. Section 2.8 gives the rewrite count for each option.
- **Section 9 is rewritten.** 9.1 lists only what a rule or decision settles. 9.2 has five questions
  in place of three, including `item_slot` and whether the join is declared.
- **Sections 2.3 to 2.6, 3, 4, 5, 6, 7 and 8 are rewritten** for the new recommendation and the
  missing subjects. Step B4 (random row choice) is dropped from the batch.

**Where this correction differs from the review.**

- The review counted the layout hash moving on three packs under blocks and none under the lane.
  The three come from the declaration, which re-spells a member row's reference from the profile
  to the group. A lane built under the same declaration moves the same three [read:
  `universe/dto/token_spec.py:1686-1687`].
- "None under the lane" also needs the two `effect_`-prefixed hash keys left as they are. The
  17 December decision keeps them "until A44" and its mapping table has them "Renamed in the batch"
  [read: [selector design §9 and §12](item-identity-selector.md#rulings-and-what-remains)]. With the rename, the layout hash
  moves on every pack and the decision's condition makes the lane unconditional. That is the choice
  in 9.2 question 2.
- The review proposed static blocks for agent groups. This plan leaves the `agent` token's
  mechanism to A45 and A46, because the review's own point about two agent groups (section 2.6)
  shows a static map there depends on a decision A46 has not made.

**What was checked and found correct.**

- The migration counts: 61 packs, 6 with item types, every pack with an agent-scope variable, 2
  with an affordance-scope variable, no profile shared by two types, 76 `S1` comments in 32 files.
- Bans 1 and 2 as written, apart from the two lanes above. The slot-to-key buffer is not
  persisted and the transfer hash holds no capacity.
- "The item token row is the arena slot."
- The checkpoint format bump.
- The join gathers by the compiled layout alone, and its second variant adds no parameters
  (34,049 with and without).
- The recorded measurement reproduces. One of its 20 jobs was re-run by the review and again for
  this correction after the script was changed: both give 0.00071 on trained slots and 0.164 on
  unseen slots [measured, toy: `results/encoder_join_slot_lanes.txt`].
- The review sampled 28 groups of citations. In 22 the lines and the use made of them were
  correct. One cited a removed stub (`tests/test_townlet/builders.py`). In five the lines were
  quoted correctly and the plan's use of them was wrong or overstated:
  the [13 December decision](../architecture/DECISIONS.md#13-dec-2026-rulings-after-the-reconcile-against-main-00f971ec) on schema moves, [selector design §12](item-identity-selector.md#rulings-and-what-remains),
  `items/manager.py:106-111`, `vfs/registry.py:706-740` and the capacity plumbing lines in
  `token_spec.py`. All six are corrected here.

## 0. The recommendation in short

1. A new pack family, `groups`, declares every instanced thing: the agent, each item type and
   each affordance. A group has a name, a kind, a capacity, an identity setting and a member
   roster of variables.
2. Item instances of every group live in one pooled item arena per world, as now. An item
   group's capacity is the most instances of it that may be alive in a world at once. The arena's
   size is derived, as now, from the ground cap and the bag.
3. Which group an item row belongs to is published in a selector lane on the row, the mechanism
   effect rows already use. The lane exists only on a level that has an observed item group. This
   is the design decided on 17 December.
4. In a mixed catalog, groups declared `identity: interchangeable` share one
   entry. If all item groups are interchangeable there is no catalog or selector
   lane. Renaming a member binding during migration can still affect hashes (§4.1).
5. The agent key is the group. Agent and affordance groups have capacity 1 in A44 and keep their
   static slots. Whether `agent` rows of other instances are told apart by a static map or by a
   lane is left to A45 and A46.
6. `bag` is a declared collection member of the agent group. It replaces
   `items.max_items_per_agent` and is today's inventory tensor with a declaration and an isolation
   check of its own.
7. A `token_set` brain declares `item_join: coordinates` or `item_join: members`.
   Migration chooses `coordinates`. The second setting adds a value-weighted
   contribution to each item's encoding. Both read `item_slot` and the member's
   `owner_slot` (§9.2).
8. A44 does not add the agent axis. An agent group with capacity above 1 is refused until A45.
9. A44's identity moves land in one batch. Packs are rewritten again in A45 and in A46, which
   add required per-group fields (section 2.8).
10. The alternative, a block of rows per group, was this plan's first recommendation. Section 2.7
    says where it is still the better design.

## 1. What A44 delivers and what it does not

### 1.1 The activity

> **A44. Groups and capacity.** One group mechanism for agents, items and affordances;
> compile-time capacity; `bag` as a group member; agent key within the four v3 bans. Fold in
> the collection variable type (updates #115) and held-item reads and item removal (updates
> #108). Done-check added 16 Dec (#135, review): an instance token carries a selector for its
> group where the author declares the group's identity observed; item traits compile; the
> item-state join is re-measured on a set brain and its encoding decided. [read:
> [`ACTIVITIES.md:164-165`](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/planning/release-0.2.1/ACTIVITIES.md#L164-L165)]

The decisions behind it:

- [q5](../architecture/DECISIONS.md#q5): "One group mechanism for all three."
- [q6](../architecture/DECISIONS.md#q6): instance capacity is "A maximum fixed at compile".
- [q11](../architecture/DECISIONS.md#q11): an object array is "A member of a group first; ownership as its own group is a later
  template".

### 1.2 Delivered

| # | Deliverable | Section |
| --- | --- | --- |
| 1 | The `groups` family: agent, item and affordance groups declared in one form | 2.1 |
| 2 | One compiled group table that storage, tokens, keys and reports read | 2.2 |
| 3 | Per-group capacity; nothing is created past it | 2.3 |
| 4 | `identity: observed` or `interchangeable` per group, with the selector lane, the twin rule and the transfer table of the selector design | 2.5 |
| 5 | Item traits, declared in `groups.traits` | 2.1 |
| 6 | Named collection members, object selection, membership reads and edits, placement and removal | 2.4 |
| 7 | The agent key, compiled and tested against the four bans at the type level | 2.6 |
| 8 | The item-state join, measured and decided | 6 |
| 9 | The slot-order channel, settled | 6.5 |
| 10 | A migration tool and the migrated packs | 5 |

### 1.3 Not delivered, and where it goes

| Left out | Goes to | Why |
| --- | --- | --- |
| More than one agent per world: the agent axis in storage, stepping, reward and the 76 `S1` sites | A45 | [A45](../roadmap.md) is the agent axis inside every world. A44 refuses an agent group with capacity above 1. |
| Presence and "leaves"; location keyed by instance; the `group` argument to `*_over` | A45 | q7, q31, q27 |
| What an agent observes of other agents; vision filtering; which agent holds an item; how an `agent` row is told apart by group | A46 | q8, q39 |
| Cell capacity, blocking, spawn rules on the group, tie-breaks, the typed self reference (#145) | A46 | q33, q38, q66 |
| An affordance authored as a template | A48 | q13 |
| An affordance group with capacity above 1 | no activity | [A48](../roadmap.md) covers an affordance as a template over a brainless group and gives no instance count. A44 refuses it as not built. |
| An object array as its own group with an owner reference | later template | q11 |
| One `instance` token type replacing `agent`, `item` and `affordance` | not planned | It would move the transfer hash on every pack for no behaviour (section 4.4). |
| `per_agent: separate` | the several-brains work | q54 |

[judgement] The boundary with A45 is the instance axis of agents. A44 makes the agent a declared
group with a capacity and a key; A45 makes that capacity take values above 1. The boundary with
A46 is other observers: A44 decides what a key is, A46 decides who may see what.

### 1.4 The three issues

| Issue | A44 | What remains open |
| --- | --- | --- |
| #135 item identity | Selector implemented and [P3 confirmation recorded](../experiments/a44-encoder-join.md#p3-confirmation-on-the-integrated-compiler-and-networks) | Unseen-slot error limits the binding result. |
| #115 collection type | **Updates.** Delivers a typed, bounded collection of instance references as a group member, with capacity, isolation and identity defined | A collection of arbitrary records, and a collection that is its own group (q11's later template) |
| #108 held state and removal | **Updates.** Delivers reads of what an agent holds, a remove command, and a working iteration over held items | The affordance-scoped effect that nothing can name. It needs an affordance instance as an effect target, which belongs with A48's affordance template. |

## 2. The group model

### 2.1 Declaration

The required `groups` family declares the following roster. This example
uses two observed item groups with distinct trait sets and one interchangeable
group. The level needs matching affordance behaviours for `Bed` and `Fridge`.

```yaml
groups:
  version: "1.0"
  traits:                       # {role: [item group names]}; {} when there are none
    edible: [apple, pear]
    perishable: [apple]
  member_traits:                # {role: [group:member]}; {} when there are none
    burned_by_moving: [villager:energy]
  groups:
    - name: villager
      kind: agent
      capacity: 1               # instances per world, fixed at compile
      identity: observed
      members:
        - id: energy
          type: scalar
          bounds: [0.0, 1.0]
          lifetime: episode
          expression: null
          initial_value: 1.0
          readable_by: [engine, agent]
          writable_by: [engine]
          exposed_to: [agent]
          semantic_type: custom
          normalization: {kind: minmax, min: 0.0, max: 1.0, clip: true}
        - id: bag
          type: collection
          holds: [apple, pear, pebble]
          capacity: 2
    - name: apple
      kind: item
      capacity: 4               # at most four apples alive in a world at once
      identity: observed
      members:
        - id: freshness
          type: scalar
          lifetime: episode
          expression: null
          initial_value: 1.0
          bounds: [0.0, 1.0]
          readable_by: [engine, agent]
          writable_by: [engine]
          exposed_to: []
    - name: pear
      kind: item
      capacity: 2
      identity: observed
      members: []
    - name: pebble
      kind: item
      capacity: 3
      identity: interchangeable
      members: []
    - {name: Bed, kind: affordance, capacity: 1, identity: observed, members: []}
    - {name: Fridge, kind: affordance, capacity: 1, identity: observed, members: []}
```

The `items` family binds behaviours by group name. This example leaves the
world variable roster empty.

```yaml
items:
  version: "1.0"
  max_items_in_world: 6         # unchanged: the cap on items lying on the ground
  item_types:
    - id: apple                 # must name a group of kind item
      name: Apple
      icon: A
      exclusive: true
      duration: null
      cooldown: null
      interactions: {on_pickup: [], on_use: [], on_drop: [], local_commands: [], inventory_commands: []}
    - id: pear
      name: Pear
      icon: P
      exclusive: true
      duration: null
      cooldown: null
      interactions: {on_pickup: [], on_use: [], on_drop: [], local_commands: [], inventory_commands: []}
    - id: pebble
      name: Pebble
      icon: O
      exclusive: true
      duration: null
      cooldown: null
      interactions: {on_pickup: [], on_use: [], on_drop: [], local_commands: [], inventory_commands: []}

variables:
  version: "1.0"
  traits: {}
  declarations: []
```

What the declaration removes, so that each concept keeps one spelling [judgement]:

| Removed | Replaced by |
| --- | --- |
| `scope:` on a variable (`config/variables_config.py:58-86`, `vfs/schema.py:87-98`) | Where the variable is declared: under a group's `members`, or in `variables.declarations` for the world |
| `variables.item_profiles` and `item_profile:` (`variables_config.py:323-362`, `config/items_config.py:116-163`) | The item group's own roster |
| The `environment` family, which holds only the affordance name list (`config/environment_config.py:14-33`) | Groups of kind `affordance` |
| `items.max_items_per_agent` (`items_config.py:196`) | The `bag` member's `capacity` |
| The unstated "one agent per world" (`universe/dto/token_spec.py:1442-1449` returns 1 when nothing is declared) | The agent group's `capacity` |

Rules [judgement, except where marked]:

- **`kind`** is `agent`, `item` or `affordance`. It says which engine drives the group: a brain,
  the item manager or the affordance engine. The compiler checks that each `items.item_types` id
  names an item group and the reverse, that each affordance parameter names an affordance group,
  and that exactly one group has kind `agent`.
- **`capacity`** is an integer of at least 1. For kind `item` it is a count limit inside the
  pooled arena (section 2.3), and a value above the arena size is refused because it can never be
  reached. A44 accepts exactly 1 for kinds `agent` and `affordance`, and refuses anything else
  with a diagnostic that says the agent axis is A45's and that several instances of one
  affordance are not built. [q54](../architecture/DECISIONS.md#q54) decides the same treatment for `per_agent: separate`.
- **`identity`** is `observed` or `interchangeable`, the spelling decided on 17 December
  [read: [selector design §12](item-identity-selector.md#rulings-and-what-remains)]. A44 accepts `interchangeable` for kind
  `item` only.
- **`members`** are variable declarations. An item member keeps today's limits: scalar, bool or
  reference, episode lifetime, no expression (`variables_config.py:129-139`).
- **`traits`** names item groups only. A trait that lists an interchangeable group is refused, as
  the selector design specifies. Affordance traits stay in the `affordances` family until A48,
  because that family is declared per level with a pack default (`universe/families.py:502-511`)
  and a pack-scope family cannot hold a per-level value.
- **`member_traits`** names members as `group:member`. It exists because a trait must name
  something its own family declares [read: `universe/families.py:340-394`], and an agent, item or
  affordance variable is now declared in `groups`. `variables.traits` keeps the world's own
  variables. Two shipped packs put traits on agent variables
  [measured: `configs/test/trait_roles_a` and `configs/test/trait_roles_b`, by
  `pack_census.py`]. A trait's name does not change, so the trait vectors a checkpoint carries by
  name are not affected. Today's spelling for an item-profile variable is `profile:id`
  (`families.py:303-309`); `group:member` extends it to every group.
- **Row order.** The loader binds the agent's variables first, then one column
  per shared affordance member, then the world's variables. Item members follow in
  item group order. Every affordance group repeats the same ordered member schema.
  A scalar initial value may differ by group. The level's affordance order determines
  its slots. The historical pack census found that every shipped pack already exposed
  its registry variables in the same order of scopes.
- **Qualified bindings.** In the token layout, `meal.servings[0]` becomes
  `lunchbox.servings[0]`. A trait refers to the member as `lunchbox:servings`.
  Neither spelling reads an instance in the expression language. The executable
  read remains `item.servings` in a context that binds an item. Agent variables
  still use bare ids. Section 5.2 distinguishes textual migration from a usable read.
- **No lifecycle field.** The pre-A44 proposal in `docs/architecture/VFS.md` sketched a group with
  `present_at_reset`, "explicit, no default" [read: `docs/architecture/VFS.md:993`]. A44's
  form has none: the one agent is present at reset, affordances are deployed by the level, and
  items appear by the appearance rules. A45's "leaves" (q7) is where a lifecycle field first has
  a consumer, and section 2.8 counts the rewrite it causes.

Affordance groups are verbose until A48 gives them a template. That is the cost of declaring them
now. Only two shipped packs declare an affordance-scope variable [measured: `pack_census.py`], so
the rosters that must be repeated per affordance are rare.

### 2.2 What a group is at compile time and at run time

**Compile time.** One frozen record per group in a compiled group table:

| Field | Meaning |
| --- | --- |
| `name`, `kind`, `capacity`, `identity` | As declared |
| `members` | The roster, in declaration order |
| `token_types` | `self` and `agent` for an agent group, `item` or `affordance` |
| `binding` | Static slot or shared arena row |
| `roster` | The item group's name for pooled storage, otherwise absent |
| `key` | Group name for observed groups, `*` for interchangeable ones |

The [compiled group table](../../src/townlet/universe/dto/group_table.py)
separates physical row counts from catalog entries. The identity builder
derives keys from the bindings and catalog referenced by the token spec.

**Run time.** In A44 the three kinds keep the tensors they have:

- The agent group is today's agent arena, one row per world (`vfs/registry.py:191, 391`).
- Item groups share today's item arena (`registry.py:1063-1113`,
  `[num_worlds × items_per_world, max_profile_vars]`). Each live row records which group holds
  it, as it records a profile today (`registry.py:198-199, 261`).
- Affordance groups are today's affordance rows.

[judgement] A44 does not introduce a new per-group tensor. The pre-A44 VFS draft sketched
`[num_worlds, capacity, *payload]` per group [read: `docs/architecture/VFS.md:1007-1008`]. The
pooled arena is a different shape from that sketch. The sketch is marked "not decided"
(`VFS.md:978`), and A45 rewrites the agent arena whatever A44 does.

### 2.3 Capacity

- **The arena.** The item token type's capacity is the arena size:
  `max_items_in_world + bag capacity × agent capacity`. That is today's formula
  (`token_spec.py:1458-1462`) with the bag member's `capacity` in place of
  `max_items_per_agent`. It is derived from declared numbers and shown by `inspect`. [q58](../architecture/DECISIONS.md#q58) decides
  that a value derived visibly from a declared one is not a hidden default.
- **Why the arena is the right size.** A live item is on the ground or in a bag, so the ground
  cap plus the bags is the most that can be alive [read: `items/manager.py:410-413`]. No row is
  reserved for a group that is not using it.
- **A group's capacity** is a count limit. A spawn into a world that already holds `capacity`
  live instances of the group is refused the way a full arena is today (`items/manager.py:427-428`),
  and `info["item_group_capacity_refusals"]` reports each step's refusals by world
  and group. The live count comes from the union of ground and held instances.
  The cumulative refusal counter participates in effect rollback (§8).
- A spawn takes the lowest free row of the arena, as now (`items/manager.py:429-432`).
- `max_items_in_world` keeps its present meaning, the cap on items on the ground. It is a rule
  about space, and A46 owns space.
- Agent and affordance groups have capacity 1 and one static slot each.
- Arena storage is sized at environment construction. Spawning reuses free rows.

For the example in 2.1, with one agent and a bag of 2, the arena has 6 + 2 = 8 rows:

| What | Value |
| --- | --- |
| Item rows | 8, refs `item:0` to `item:7`, as today |
| Catalog entries | `apple`, `pear`, then the shared entry (for `pebble`) |
| Selector lane | On every item row of this level, because it has an observed group |
| Live limits | 4 apples, 2 pears, 3 pebbles; 8 in all |

[judgement] No migrated pack has a per-type limit today. An appearance rule's `max_total` is a
cumulative count, not a concurrent one [read: `config/items_config.py:389-392`]. The migration
sets each group's capacity to the arena size, which never binds, so behaviour is unchanged.

### 2.4 Membership and `bag`

**Revised 20 December.** A group member of type `collection` holds a bounded
set of live item references in stable slots. Each instance of an agent, item
or affordance group can own several such members. `bag` is an ordinary id.
The [store](../../src/townlet/vfs/collections.py) checks instance identity
and world on every reference. Vacant slots use `-1`. A reused arena row
cannot redirect a reference.

An [action](../config-schemas/items.md#actions) chooses candidates on the
ground or in a named collection. It checks a predicate and names the program
to invoke. The author decides whether adding a reference also attaches an
object to the actor. Dropping can discard a reference and place the object
on the ground. Watching can retain the reference and leave the object where
it was. A successful `spawn_item` can run a command list on the new instance.
Each of these operations has a use outside inventory.

Three settings are independent. `items.arena_capacity` bounds live instances.
A collection's `capacity` bounds references. `items.projection` selects the
member that supplies the optional slot on an item's observation. Only spatial
placement determines visibility and position. The migrated packs preserve
the earlier arena sizes explicitly.

The proposal's fixed inventory, including implicit pickup, use, drop and
`inventory_items`, is superseded wherever it appears in estimates, examples
or test plans. The [migration guide](../../scripts/migration_0_2_1/README.md)
describes the conversion and the review needed for shared references.

### 2.5 Identity: observed and interchangeable

The 17 December decisions carry over [read: [selector design §12](item-identity-selector.md#rulings-and-what-remains)]:

- The key is the item type, which is now the group.
- Under `slot_identity: learned`, each observed group has one learned row, carried between packs
  by key.
- Under `slot_identity: none` on a feedforward set brain, an observed group that no trait
  separates from another is a twin and is refused.
- Trait-membership changes are reported on transfer, for effects too.

How a row finds its key is the selector design's mechanism, unchanged
[read: [selector design §0 and §2](item-identity-selector.md#2-one-catalog-mechanism-for-effects-and-items)]:

- Where a level has an observed item group, each `item` row carries a compact `context_index`
  lane. It selects a catalog entry: one per observed group in declaration order, then one shared
  entry if any group is interchangeable.
- The encoder already reads a row's identity through such a lane for effects: `table[selector]`
  for the learned row and `member[selector]` for traits (`agent/networks.py:253-262`). The
  catalog-selected types are found by the lane, not by name (`token_spec.py:1970-1973`).
- The lane is transport, not payload. No payload feature is added, so
  `token_type_schema_hash` does not move [read: [selector design §2](item-identity-selector.md#2-one-catalog-mechanism-for-effects-and-items),
  `universe/token_hashes.py:51-61`].
- The publisher must write the lane before the visibility mask, so that a hidden or empty row
  stays all zero (`token_publishers.py:775-776`).

The shared entry has one key of its own and, under `learned`, one row. The selector design left
this to A44 as question 3. [judgement] Give it a row: every entry then has a key, the table
builder has no special case, and the row carries between packs as "an item of no declared type".
No available measurement separates the two choices, because a zero-initialised row that is
never needed stays near zero.

A brain's view of `interchangeable`:

| Brain | Can it tell two interchangeable groups apart? |
| --- | --- |
| Set brain | The selector is shared or absent. Learned member keys may separate the groups. Under `none`, different exposed member signatures or traits can distinguish them. |
| `flat_mlp` | Not from the lane. It can from member rows, and from the order of rows when one group's rule always spawns first (section 6.5). The twin rule makes no check for `flat_mlp` [read: [selector design §5](item-identity-selector.md#5-the-twin-rule-for-item-types)]. |

### 2.6 The agent key and the four bans

The four bans [read: `docs/design/token-identity-v3.md:235-244`] and how the design meets each:

| Ban | How it is met |
| --- | --- |
| 1. No per-slot embedding for any dynamic type | One table row per catalog entry. A test builds a level with two observed groups and one interchangeable group in an arena of eight and asserts the table has three rows, and that permuting the item rows leaves the pooled output unchanged. |
| 2. No key that contains a slot index | Item catalog entries and affordances use group keys. A variable's owner name identifies its group where needed. |
| 3. No branch on the names `item` or `effect` in `presence_varies` or the table builder | A catalog policy selects the lane for effects and for item rows with a non-empty catalog. |
| 4. No assumption that an agent-scope variable has one owner | `owner_kind` is `none` for the observer's own variables or `group` for members bound to a group owner. |

**A slot coordinate is not a key, and it can still carry identity.** The item row publishes
`item_slot`, its arena row divided by the arena size
[read: `token_publishers.py:738-740, 768`]. Each of its member rows carries the same number as
`owner_slot` in its descriptor [read: `token_spec.py:1218-1223, 1718-1719`]. q53a decided this as
the join between an item and its state ([q53a](../architecture/DECISIONS.md#q53a), 13 December). In a
pooled arena the number says which row, and nothing about the group. Under a block per group it
would say which block, so it would say which group, to every brain and under
`slot_identity: none`. Section 2.7 counts that against blocks. Section 6.2 shows the lane is
also what makes the join fail on slots never seen in training, and 9.2 question 4 asks what to
do with it.

The agent key:

- **Another instance's token** reads (group, `<agent group name>`). Two villagers are
  exchangeable to an observer, as two apples are. What tells them apart is payload: position and
  exposed members.
- **Another instance's member rows** are keyed (variable, member, element, `group`,
  `<group name>`).
- **The observer's own rows** keep owner kind `none`, as today (`token_spec.py:2025-2027`). The
  observer is not "an instance of a group seen from outside", and a brain trained as `villager`
  keeps its own rows when its group is renamed.
- The `self` token keeps its key.

The only supported agent capacity in A44 is 1, so the `agent` type has zero
rows. Type-level tests exercise group keys for other instances. This does
not enable another agent in a running world. A45 handles the agent axis.

**Two agent groups.** [judgement] With one agent group, every `agent` row of another instance
has the same key, and neither a lane nor a map is needed to tell groups apart. With two groups,
say three villagers and two wolves, a villager sees two villagers and two wolves and a wolf sees
three villagers and one wolf. A static map from `agent` row to group then depends on the
observer's group. A lane does not. A static map works if each brain observes from one group
only, or if the rows cover every instance including the observer's own. Which of these holds is
A46's decision on exposure (q8, q39). A44 therefore builds the key and no `agent` catalog and no
static `agent` map. Both designs in 2.7 end with two mechanisms, static slots and a catalog, so
"one mechanism" is not a reason to choose either.

### 2.7 Four designs for the core mechanism

The question is how a token row of an instance tells the brain which group it belongs to, and
what a group's capacity is.

- **Design 1, as first written: a block per group.** Capacity is per group. Rows are partitioned
  at compile. Identity is a compiled slot-to-key map. Interchangeable groups share an anonymous
  block sized by the sum of their capacities.
- **Design 1a: blocks, amended.** As Design 1, with the anonymous block given the arena's
  derived size in place of the sum. Interchangeable groups then never multiply rows. An observed
  group still reserves `capacity` rows of its own.
- **Design 2: a pooled arena and a selector lane for items** (recommended; the design decided on
  17 December). Affordance groups keep their static slots. The `agent` token is left to A45 and
  A46.
- **Design 3: a lane on every dynamic type.** Design 2, plus a lane on `agent` rows when A45
  gives them rows. This is the selector design's own extension: "One rule for every dynamic
  type: a lane where the catalog is non-empty"
  [read: [selector design §9](item-identity-selector.md#9-mapping-onto-a44-groups)]. In A44 it builds exactly what Design 2
  builds, because the `agent` type has no rows at capacity 1. The two differ only in what A45
  and A46 do, so the choice between them is not A44's.

Converting affordances to a catalog is not offered as a design. An affordance token is a static
slot keyed by name (`token_spec.py:2009-2010`), and a type's filler kind is in the transfer hash
(`token_hashes.py:54-58`), so making it dynamic would move `token_type_schema_hash` on every
pack.

**Rows on the six item packs** [compiled: `results/pack_census.txt`, part 1 and part 2]. Each
cell is item rows / item-member rows / item-scope effect rows, then `total_dims`.

| Pack | Brain | Today, Design 1a, Design 2 and Design 3 | Design 1 as first written |
| --- | --- | --- | --- |
| `reference/lunchbox` | `flat_mlp` | 2 / 2 / 0, 41 | same |
| `reference/model_pack` | `flat_mlp` | 8 / 0 / 0, 107 | same |
| `test/item_profile_rows` | `token_set` | 2 / 2 / 0, 42 | same |
| `test/items_smoke` | `flat_mlp` | 13 / 13 / 52, 487 | 39 / 39 / 156, 1,423 |
| `test/token_transfer_b` | `token_set` | 2 / 0 / 0, 39 | same |
| `trial_k_cold` | `flat_mlp` | 3 / 0 / 0, 63 | same |

- The migration marks every group interchangeable, so Design 2 adds no lane and Design 1a adds
  no block. All three then compile to today's rows.
- The 1,423 is a stand-in, because no design here is built: a copy of `items_smoke` with its
  ground cap raised until the arena has 39 rows, which has the row counts of three
  interchangeable groups of capacity 13 in one 39-row block. Its effect rows are 4 × 39 because
  the pack declares `max_active_effects.item: 4` (`configs/test/items_smoke/effects.yaml:74-78`)
  and the denominator is the item capacity (`token_spec.py:1465-1514`).
- If the lane is unconditional (9.2 question 2), every item row gains one dimension: 43, 115,
  44, 500, 41 and 66 [arithmetic].
- Under Design 1 with the plan's lowest-free rule, 26 of the 39 rows could never be occupied,
  because the ground cap and the bag still bound the live items at 13.

**Row formulas, with effects.** Let `N` be the arena size, `k` a group's capacity, `m` its
exposed members and `e` the item-scope effect budget.

| Design | Rows |
| --- | --- |
| 1a | Σ over observed groups of `k × (1 + m + e)`, plus `N × (1 + Σ m + e)` over the interchangeable groups |
| 2 and 3 | `N × (1 + Σ m + e)` over all groups |

A member of one group has a row for every arena slot under Design 2, because the builder emits
one row per owner slot over the whole arena (`token_spec.py:1718-1719`). A row is present only
when its slot holds an instance of its group
(`environment/token_publishers.py:1026-1047`).

**Three constructed packs with several agents** [arithmetic: `results/pack_census.txt`, part 5; compact
widths 9 for an item row, 3 for a member row, 6 for an effect row, from part 1]. Each cell is
rows, then dimensions. No such pack exists, and A44 cannot compile one, because it refuses more
than one agent.

| Pack | Design 2, one lane | Design 2, one-hot for `flat_mlp` | Design 1a, each group at `N` | Design 1a, tight caps |
| --- | --- | --- | --- | --- |
| X: 4 agents, bag 3, ground 10 (`N` = 22); 6 observed groups, 1 exposed member each, `e` = 1 | 176, 748 | 176, 858 | 396, 2,376 | 108, 648 (6 of each) |
| Y: 2 agents, bag 4, ground 8 (`N` = 16); 12 observed groups, no members, `e` = 0 | 16, 160 | 16, 336 | 192, 1,728 | 36, 324 (3 of each) |
| Z: 2 agents, bag 2, ground 6 (`N` = 10); 3 observed groups, 2 exposed members each, `e` = 0 | 70, 280 | 70, 300 | 90, 450 | 36, 180 (4 of each) |

- X and Y are the review's. Z is added here as the case that favours blocks: few groups, each
  with state, and a natural limit per type.
- "Each group at `N`" is the same world as Design 2: any mix of types up to the arena. "Tight
  caps" is a different world, in which the author also limits each type. Under Design 2 that
  limit is the group's capacity and costs no rows.
- Blocks cost more whenever a world mixes types up to a shared limit. The pool costs more when
  several groups expose members and each type has a small limit of its own.

**What absent rows cost** [read]. Mean pooling multiplies an absent row by zero and divides by
the count of present rows, so absent rows change neither the output nor the gradient
(`agent/networks.py:297-301`); they cost compute, linear in capacity. Attention runs over every
row, absent ones included, so its cost is quadratic in capacity (`networks.py:277-296`). Replay
stores the flat vector. No learning measurement with many absent rows exists in the repository.

**Hashes moved by the core design alone**, on shipped packs, with every migrated group
interchangeable. Counts are of the 58 packs that compile; the 3 negative fixtures have no
hashes. [read: `universe/token_hashes.py:69-86, 100-118`]

| | Design 1 as written | Design 1a | Design 2, keys kept and lane conditional | Design 2, keys renamed and lane unconditional |
| --- | --- | --- | --- | --- |
| `layout_hash` | 1 (`items_smoke`) | 0 | 0 | 58 |
| `observation_schema_hash` | 1 | 0 | 0 | 58 |
| `vfs_hash`, through the observation term | 1 | 0 | 0 | 58 |
| `total_dims` | 1 | 0 | 0 | 6 (one per item row) |
| `token_type_schema_hash`, encoding, transport | 0 | 0 | 0 | 0 |

- The last column is the design exactly as decided. The two keys
  `effect_catalog_context_refs` and `effect_catalog_contexts` are on every type entry of every
  pack (`token_hashes.py:82, 108`), and the decision has A44 rename them
  [read: [selector design §3 and §9](item-identity-selector.md#3-hashes-and-versions)]. The rename moves the layout hash
  everywhere, and the decision then makes the lane unconditional
  [read: [selector design §12](item-identity-selector.md#rulings-and-what-remains)].
- The third column is the same design with the rename not done. Nothing in A44 otherwise moves
  the layout hash on every pack (section 4.1 has it on 3), so the decision's condition is not met
  and the lane stays conditional. Its costs are two hash-payload keys that say `effect_` while
  listing item entries, and two selector rules ("always" for `effect`, "when non-empty" for
  `item`).
- Under Design 1 or 1a the effect is the only catalog-selected type, the two names are accurate,
  and the question does not arise.
- The declaration moves more hashes than any of these. Those moves are the same under every core
  design and are in section 4.1.

**What each design needs and gives.**

| | Design 1a: blocks, amended | Design 2: pool and lane |
| --- | --- | --- |
| Where the group is read from | The row's position, a compiled map | A lane on the row, written at run time |
| Allocator | A free row of the instance's block; a block can be full while the arena has room | Unchanged: the lowest free row of the arena (`items/manager.py:429-432`). One new check: the group's live count against its capacity |
| Rollback surface | Unchanged if free rows stay one set per world and a spawn takes the lowest free row inside its block's range; changed if they become a set per block (`effects/admission.py:119-151`) | Unchanged |
| `item_slot` and `owner_slot` | Encode the block, so the group. Either the twin rule's premise is false under `none`, or the lane is redefined as the row within its block. Redefined, two items in different blocks share a value, and the coordinate join decided as q53a no longer names one item | Mean what they mean today |
| `flat_mlp` reads the group | From the row position: 0.0004 to 0.0005 | From an ordinal lane: 0.25 to 0.49. From a one-hot: 0.0034 to 0.0044 |
| Set brain, `learned` | One learned row per block, read through the static buffer (`agent/networks.py:143-144, 256`) | One learned row per entry, read through the selector (`networks.py:253-254`): 0.0004 and 0.0005 [read: [selector design §11.1](item-identity-selector.md#111-the-selector-with-four-types)] |
| Set brain, `none` | Can read the block from `item_slot` unless the lane is redefined. Not measured. The nearest recorded number is the ordinal lane, 0.0039 and 0.0235 [read: [selector design §11.1](item-identity-selector.md#111-the-selector-with-four-types)] | Traits only. The twin rule holds as decided |
| Changing one group's capacity | Moves every later block, and every `item_slot` value after it | Moves nothing |
| The two `effect_` hash keys | Accurate as they are | A choice: 9.2 question 2 |
| Done-check wording, "carries a selector" | Not met in words; reworded | Met |
| The selector design's tests T1 to T14 | T2, T4 and T14 re-targeted | Used as written |
| A random row choice (the first plan's step B4) | Conflicts with `flat_mlp` reading position | Not needed (section 6.5) |

The three `flat_mlp` numbers are [measured, toy: `scripts/a44_encoder_join/flat_types_train.py`,
`results/flat_types.txt`]: the four-type task of the selector design's section 11.1, 3,000
steps, ranges over five seeds. The reader with type counts and no binding scores 0.308 on that
task [read: [selector design §11.1](item-identity-selector.md#111-the-selector-with-four-types)]. In the blocks arm each block has 3 rows and items
take its lowest rows; a larger block with a random row was not run.

**Why Design 2.** [judgement, from the facts above]

1. **Nothing shipped separates the two.** With the anonymous block sized as the arena, Design 1a
   and Design 2 give every shipped pack the same rows and the same hashes. The hash advantage the
   first plan claimed for blocks came from mis-stating the decision's condition.
2. **Blocks put the group into a payload lane.** `item_slot` and `owner_slot` are decided and
   built. Under blocks they either leak the group to every brain, or they are redefined and the
   coordinate join becomes ambiguous. Design 2 leaves identity, capacity, the join and
   `item_slot` as four separate decisions. Design 1a ties them together.
3. **Reservation falls on mixed pools.** With several agents, each has a bag, and items move between
   ground and bags. A world that allows any mix of types is the plain case, and blocks multiply
   its rows by the number of observed groups (X: 396 against 176; Y: 192 against 16).
4. **The build is smaller and is already specified.** The network side needs no change
   [read: [selector design §2](item-identity-selector.md#2-one-catalog-mechanism-for-effects-and-items)]. The allocator and the rollback are not touched. The
   site table and the tests exist in the selector design.
5. **`flat_mlp` is served well enough.** A one-hot reaches 0.0034 to 0.0044, under the 0.01 the
   first plan set as its own pass mark for this brain.

**The strongest case for blocks.**

- Identity is a compiled fact. There is no run-time lane to write, mask or get wrong, and no
  selector rule.
- `flat_mlp`, the brain of four of the six item packs, reads a block about eight times more
  accurately than a one-hot on the toy (0.0004 to 0.0005 against 0.0034 to 0.0044), with no
  extra lanes and no width that varies by pack.
- Where groups expose members and have small limits of their own, blocks publish fewer rows
  (Z: 36 against 70; X with tight caps: 108 against 176).
- Per-group storage is the shape the VFS proposal sketches (`docs/architecture/VFS.md:985-1008`),
  and the encoder path already exists for static types.
- The two `effect_` hash keys stay accurate, so no hash moves and no name is wrong.

**What would reverse the recommendation.**

- A planned family of multi-agent packs like Z: a few observed item groups, each with exposed state
  and a small limit of its own. Blocks then cost about half the rows.
- A decision that `flat_mlp` is the brain for worlds with several observed item types and that a
  one-hot whose width varies by pack is not acceptable. The ordinal lane is too weak for it
  (0.25 to 0.49).
- A decision to remove `item_slot` and `owner_slot` from the payload (9.2 question 4, third
  option). Fact 2 above then no longer counts against blocks.
- A measurement that a set brain learns materially worse when one member has a row for every
  arena slot. None exists.

Blocks can be added later for one group without undoing the pool, as a declared reserved block
whose rows read a static key. The reverse is also true. Neither is cheap once packs declare
observed groups, because the layout of every such pack changes.

### 2.8 Three options for the declaration

- **Declaration A: a `groups` family now** (recommended, section 2.1).
- **Declaration B: keep today's families and lower them.** `scope: agent`, `item_profiles`,
  `environment.affordances` and `max_items_per_agent` stay. The compiler builds the group table
  from them. New required fields (`capacity` and `identity` on an item type, `traits` on `items`)
  are added where the selector design put them.
- **Declaration A+: a `groups` family now that already carries A45's and A46's fields.**

**What A45 and A46 add.** Two decisions of 12 December put required settings on the group:

- [q7](../architecture/DECISIONS.md#q7) (A45): what happens when an agent instance finishes early is "A required per-group setting
  with no default", with "leaves" built first.
- [q33](../architecture/DECISIONS.md#q33) (A46): "each group declares whether its instances block. Spawn separation goes with
  spawning, on the group." The same decision has the stratum declare what a cell may hold.

Under the rule against hidden defaults, each is a new required field. The stratum's field
reaches every pack whatever A44 does.

**How many times each option rewrites the packs.**

| | A: `groups` now | B: lower the old families | A+: `groups` now, with q7 and q33 fields |
| --- | --- | --- | --- |
| A44 | All 61, structurally | 6 item packs; one `traits: {}` line in the other `items` files | All 61, structurally |
| A45 | All 61: one q7 field on the agent group | All 61, structurally, plus q7 | Not for q7, if the spelling chosen now holds |
| A46 | All 61: q33 fields on every group, and the stratum | All 61: the same | All 61: the stratum; not for the group fields, if the spellings hold |
| Full-pack rewrites | 3 | 2, and 6 packs now | 2 at best |
| `variables_hash` in A44 | Moves on all 61 | Does not move | Moves on all 61 |
| `items_hash` in A44 | Moves on the 6 item packs | Moves on the 6 item packs | Moves on the 6 item packs |
| The resume gate in A44 | Moves on all 61 | Moves on the 6 item packs | Moves on all 61 |
| `vfs_hash` in A44 | Moves on 34 | Moves on none through this | Moves on 34 |
| Agent group in A44 | Declared, named, with a capacity | Implicit and unnamed | Declared |
| Spellings of "belongs to" after A44 | One | Three (`scope`, `item_profile`, registry list) | One |
| What A45 carries besides the agent axis | One field | The whole structural rewrite | Nothing in the declaration |

The first version of this plan said A rewrites every pack once and B twice. Both counts were
wrong. It cited the 13 December decision that asks for "one move, so packs and checkpoints break
once". That decision names four items of the 0.2.1 move (q57,
q30, the item slot field and the leftover hidden defaults). It is not a rule about later moves.

**What A+ would require deciding first.**

- The name and the values of q7's setting, before A45 designs presence. Only "leaves" would be
  accepted. With one agent per world it has no effect: the episode ends when the agent finishes.
- The name and the values of q33's blocking setting and the form of spawn separation, before A46
  designs space. Only "does not block" could be accepted, because cell capacity is not built.
- Whether a required field with one accepted value and no behaviour is acceptable. [q54](../architecture/DECISIONS.md#q54) is a
  precedent: `per_agent` is required and `separate` is refused as not built.
  Against it, A48 is to make the compiler refuse a
  required field with no behavioural consumer ([roadmap](../roadmap.md)).
- If A45 or A46 then chooses another spelling, the packs are rewritten anyway.

[judgement] **A is recommended.** The reasons are no longer "break once".

- A44 is the activity whose job is the group mechanism. The structural rewrite changes no
  behaviour, so it can be checked by comparing observations bit for bit before and after
  (section 5.2). Under B the same rewrite lands in A45 together with the agent axis, where
  behaviour changes at the same time and that check is not available.
- B leaves three spellings of one concept and an undeclared agent count.
- A+ saves at most A45's one-field rewrite. A46 rewrites every pack's stratum regardless. It
  asks for spellings from two activities that have not been designed.

**The strongest case for B.** A44's batch would touch 6 packs. It would move `vfs_hash` on none
through the declaration, the layout hash on none, and the resume gate on 6. The #135 done-check
could close with the smallest possible change. B1's blast radius under A is large: 61 packs, 59
test files with a literal `scope: agent`, 99 test files and 36 source files that mention
`item_profile` [measured: `grep -rl` over `tests` and `src`, `--include=*.py`]. If item
identity had to be delivered before any declaration work for several agents, B would be the way.

### 2.9 Counter-evidence

For each main choice, the fact that would weaken it, and what a search for it found.

| Choice | Looked for | Found |
| --- | --- | --- |
| A pooled arena | A decision that requires per-group storage | None. q6 says "a maximum fixed at compile". The VFS sketch has `capacity_per_world` per group and is marked "not decided" (`docs/architecture/VFS.md:978`). |
| A pooled arena | A shipped pack with a limit per type | None. `max_total` on an appearance rule is cumulative (`config/items_config.py:389-392`). |
| A lane | A shipped pack whose rows or hashes it changes | None with the lane conditional and the keys kept: every migrated group is interchangeable. [compiled: section 2.7] |
| A lane | `flat_mlp` cannot use it | True for the ordinal (0.25 to 0.49). A one-hot works on the toy (0.0034 to 0.0044). [measured, toy] |
| A lane | The member rows of several groups multiply under a pool | True: `N × Σ m` rows. Pack Z in 2.7 is the case. No shipped pack exposes members of more than one group. [measured: `pack_census.py`] |
| Group = item type, with its own roster | A shipped pack where two types share a profile | None of the six item packs does. [measured: `pack_census.py`] The experiment builder `scripts/item_identity_135/packlib.py` does, in its `shared` mode. |
| `kind` on the group | A decision that the kind must be inferred | VFS section 9.2 says an agent kind is "a group that AGENTS binds to a brain". That is a proposal marked "not decided". The engine has three drivers today, and `kind` names which. A48 may remove it. |
| Affordances declared as groups now | q13 puts the affordance template in A48 | True. A44 declares the group (name, capacity 1, members) and leaves every affordance parameter where it is. The alternative, leaving `scope: affordance` in place until A48, keeps a second spelling for two packs' sake. |
| The agent group named in A44 | Nothing reads its name at capacity 1 | True for observation: the name first reaches a key in A45. It is read by the kind checks, the group table and the member spelling now. |
| A `groups` family | `"group"` is a reserved token type name (`token_spec.py:134`) | A family name is not a token type name, so nothing collides. The source does not say what the reserved token type is for. |
| Bag as a member | The bag's capacity shapes the action vocabulary (`items_config.py:204-212`) | True. It stays a compile-time number, so the vocabulary stays fixed. |
| Encoder-side join | It might bind only because the toy has one member | The toy has two profiles with one member each. A roster of several members is not measured (section 6.2). |
| Encoder-side join | It might fail on slots it was not trained on | It does, with the slot lanes published. It does not with them zeroed (section 6.2). |

## 3. Current state map

This map compares the pre-A44 basis with the proposed changes. Paths and line
numbers in the first columns refer to that basis.

Sites that assume an item type, a fixed slot layout or one agent, and what each needs under the
recommendation. "Table" means "read the compiled group table".

### 3.1 Declaration and compile

| Site | Assumes | Needs |
| --- | --- | --- |
| `config/variables_config.py:58-86` | A variable has a `scope` and maybe an `item_profile` | Membership by position in `groups` |
| `config/variables_config.py:129-139` | Item-scope limits keyed on scope | The same limits keyed on the group's kind |
| `config/variables_config.py:323-362` | `item_profiles` list | Deleted |
| `vfs/schema.py:87-98` | `VariableScope` is global, agent, item, affordance | Stays as the internal kind tag in A44; lowered from the group |
| `config/items_config.py:116-163` | An item type names a profile | Names a group by its `id` |
| `config/items_config.py:196-246` | `max_items_per_agent`; arena validator; slot action names | The bag's capacity; the arena formula reads the table |
| `config/environment_config.py:14-33` | The affordance registry is a name list | Deleted; groups of kind `affordance` |
| `universe/families.py:313-319` | Items carry no traits | Item traits from `groups.traits` |
| `universe/families.py:340-394` | A trait names an entity its own family declares | `groups.traits` and `groups.member_traits`; `variables.traits` for world variables |
| `universe/families.py:433-578` | Families `environment`, `variables`, `items` as today | A `groups` family; `environment` removed; `items` header loses one field |
| `effects/programs.py:18-38` | `CompiledItemType` carries a profile | Carries its group, its capacity and its identity |
| `vfs/namespace.py:403-428, 551` | Qualified reads by profile | By group |
| `universe/compilers/vfs.py:114`, `vfs/schema_hashes.py:19-24` | Every declared item profile enters `variable_schema_hash`, used or not | Item group rosters enter it; an unused profile has no group and drops out (section 4.1) |

### 3.2 Token spec, keys and hashes

| Site | Assumes | Needs |
| --- | --- | --- |
| `token_spec.py:1442-1455` | One agent per world unless told | The agent group's capacity |
| `token_spec.py:1458-1462` | Arena is a formula of two caps | The same formula, from the table |
| `token_spec.py:1465-1514, 1736-1737` | Effect capacity denominators use the arena | Unchanged |
| `token_spec.py:524-592` | Field `effect_catalog_contexts`; `__post_init__` branches on `"effect"` (`:570`) | `catalog_contexts`; one rule from the selector table |
| `token_spec.py:898-911` | `context_index` is a lane of `effect` only | A lane of `item` too, where the level has an observed group |
| `token_spec.py:1557-1637` | Exposed item variables listed per profile | Per group |
| `token_spec.py:1654-1721` | One member row per owner slot over the whole arena (`:1718-1719`) | Unchanged; the ref is spelled by group |
| `token_spec.py:1766-1838` | Item refs `item:{index}`; callers pass `None` for the agent count; `"agent": ()` hard-coded (`:1830`) | Item refs unchanged; the declared count passed; the `agent` bindings left to A45 |
| `token_spec.py:1864-1924` | Item contexts are one rank context per slot | With an observed group: one entry per observed group, then the shared entry |
| `token_spec.py:1929-1930` | Identity kinds and owner kinds have no `group` | Kind `group`; owner kinds `none` and `group` |
| `token_spec.py:1976-2002` | A catalog key exists for `effect` only; `_catalog_identity_key` raises otherwise | A table from token type to kind and reference prefix |
| `token_spec.py:2005-2027` | Owner by `item_profile` or `affordance` | Owner by group |
| `token_spec.py:2127-2140` | The mean census advisory counts capacity, not rows that can be present | Unchanged in A44. Under a pool a member's rows are counted once per arena slot; the advisory's wording should say so |
| `agent/token_input.py:37-40` | Branch on `"effect"` to choose contexts | Choose by whether the type has a selector lane |
| `universe/compilers/observation.py:82-106` | Presence rule by type | Unchanged in effect; reads the table |
| `universe/compilers/observation.py:129-172` | The twin rule has no item-type case | Observed groups as in the selector design's section 5 |
| `universe/compilers/observation.py:209-222` | An unknown identity falls through to `effect` | An explicit group case; the fall-through becomes an error |
| `universe/compilers/observation.py:746-793`, `universe/behavior_check.py:279-293` | The aliased-item-types report has a `shared_profile` cause | That cause cannot occur once each type has its own roster; the report keeps `nothing_exposed` and `equal_rows` and gains "both interchangeable" |
| `universe/token_hashes.py:69-86` | Layout hash lists slot refs and lanes per type | Unchanged code |
| `universe/token_hashes.py:82, 108` | Two `effect_`-prefixed keys | Kept or renamed: 9.2 question 2 |
| `universe/compiled.py:1228-1334` | Artifact key `effect_catalog_contexts` | `catalog_contexts`, with the compiled schema bump in B1 |

### 3.3 Network

| Site | Assumes | Needs |
| --- | --- | --- |
| `agent/networks.py:126-144` | A slot-to-key buffer for static types | Unchanged |
| `agent/networks.py:153-169` | Trait membership per key for static and catalog types | Unchanged: item traits arrive as catalog entries |
| `agent/networks.py:233-268` | A row's identity is its own slot's or its selector's | Plus the encoder-side join for item member rows (section 6) |
| `agent/networks.py:390-401` | `flat_mlp` reads the raw compact observation | Reads a one-hot of the lane (section 6.3) |
| `config/brain_config.py:54-69` | `token_set` has no setting for how item state reaches its item | The declared join setting (9.2 question 5) |

### 3.4 Run time

| Site | Assumes | Needs |
| --- | --- | --- |
| `items/manager.py:179` | The inventory is built from `max_items_per_agent` | From the bag member |
| `items/manager.py:389-472` | A spawn checks the ground cap and the arena | Also the group's live count against its capacity |
| `items/manager.py:231-234` | The world of an agent is the agent's index | A45 |
| `items/inventory.py:40-46` | An undeclared tensor of instance ids | The bag's storage, unchanged in shape and contents; its own isolation check |
| `vfs/registry.py:191, 391` | `num_worlds = num_agents` | A45 |
| `vfs/registry.py:198-199, 261, 1063-1113` | One item arena with a profile index per row | A group index per row |
| `environment/token_publishers.py:655-700` | The agent publisher is built and has no rows | Unchanged until A45 |
| `environment/token_publishers.py:703-777` | No group index on the item batch | The index tensor, written to the lane before the visibility mask |
| `environment/token_publishers.py:1026-1204` | The item-state publisher parses the profile from the ref (`:1084`) and checks the occupying item's profile | Parses the group; checks the occupying item's group |
| `environment/vectorized_env.py:874` | Passes `None` for the agent count | The declared capacity |
| `environment/vectorized_env.py:1152-1225` | One world per agent (`:1180`); no group lookup | A45 for the world; one catalog-order map built at init for the lane |
| `effects/executor.py:542-548` | `for_each: inventory_items` needs an inventory context that issue #108 reports is never populated | Filled from the bag |
| `effects/admission.py:119-191` | The rollback covers spawns: active items, free rows, the position index, live items, the id counter, the item streams. It does not cover pickup or despawn (`:3-8`) | Unchanged for the count limit, which is derived. Extended for the remove command (section 8) |

The 76 `S1` comments in 32 files [measured: `grep -rn 'S1' src/townlet --include=*.py`;
the activity list says 77] mark the one-agent assumption. A44 touches none of them except the callers
that pass `None`.

## 4. Schema, hash, format and transfer impact

### 4.1 What moves under the recommendation

The following figures are the pre-migration forecasts for Declaration A, Design 2,
a conditional lane, the two `effect_` hash keys kept and a declared join.
The census counted 61 packs, of which 58 compiled. The table describes
expected changes at the basis. It does not certify hash or rollout parity.

| Identity | Moves? | For which packs | Cause |
| --- | --- | --- | --- |
| Declaration schema 4.0.0 | Yes, to 5.0.0 | All | A new required family, a deleted family, deleted fields |
| Compiled schema 1.94 | Yes, to 1.95 | All | The group table is stored; the artifact key is renamed |
| Checkpoint format 36 | Yes, to 37 | All | The stamped family set changes. The checkpoint key set is closed (`training/checkpoint_utils.py:104-137`) |
| `groups` family hash | New | All | Declaration |
| `variables_hash` | Yes | All 61: every pack declares an agent-scope variable [measured: `pack_census.py`] | Declaration |
| `environment` family hash | Removed | All | Declaration |
| `items_hash` | Yes | The 6 packs with an arena. A pack with no arena projects no identity (`universe/families.py:466-475`) | Declaration |
| `affordances_hash` | No | | |
| `resume_gate_hash` | Yes | All | Follows from the family hashes |
| `vfs_hash` | Yes | 34: the 6 item packs, whose profile names become group names, and 28 packs that declare an item profile no type uses [compiled: `results/pack_census.txt`, part 4, 34 of 34] | Declaration. Every declared profile enters `variable_schema_hash` (`universe/compilers/vfs.py:114`, `vfs/schema_hashes.py:19-24`), and an unused profile has no group |
| `layout_hash`, `observation_schema_hash` | Yes | 3: `lunchbox`, `item_profile_rows`, `items_smoke`, the packs that expose an item member [measured: `pack_census.py`] | Declaration. The member row's ref `meal.servings[0]` becomes `lunchbox.servings[0]` (`token_spec.py:1686-1687`) |
| `total_dims`, observation tensors | No | | Every migrated group is interchangeable, so no lane |
| `token_type_schema_hash` | No | | Token transfer survives |
| `ENCODING_VERSION` `token-2.1` | No | | The lane is transport and the join is in the encoder |
| Transport `compact-1` | No | | |
| `brain_hash` | Yes, if the join is declared | The 13 packs with a `token_set` brain, of which one exposes an item member [measured: `pack_census.py`] | A required field on the encoder declaration (9.2 question 5) |
| The two `effect_` hash keys | Not renamed | | 9.2 question 2 |
| Identity key vocabulary | Yes | Packs with affordances or item members under `learned` | One spelling: kind `group` replaces kind `affordance`; owner kind `group` replaces `item_profile` and `affordance`. Learned rows under the old keys do not carry |
| Traces | No | | No allocation change (section 6.5) |

The first version of this table had `vfs_hash` moving on "at most the 6 item packs" and
`brain_hash` on none. The 28 packs each declare an empty `default_item` profile that the
migration cannot keep, because a profile no type uses has no group.

### 4.2 The same table under the other choices

| Choice | What differs from 4.1 |
| --- | --- |
| The two keys renamed and the lane unconditional (the design as decided) | `layout_hash`, `observation_schema_hash` and `vfs_hash` move on all 58 compiling packs. `total_dims` grows by one per item row on the 6 item packs, and their observation tensors gain a column per item row. One selector rule in place of two. |
| Design 1a, blocks amended | Nothing differs on shipped packs. Packs written later with observed groups get a different layout from the one Design 2 gives them. |
| Design 1 as first written | `items_smoke` also moves by size: 487 to 1,423 dimensions. |
| Declaration B | `variables_hash` does not move. `items_hash` and the resume gate move on the 6 item packs only. `vfs_hash`, `layout_hash` and `observation_schema_hash` do not move through the declaration. No `groups` hash; `environment` stays. |
| The join not declared | `brain_hash` moves on no pack. One shipped pack (`item_profile_rows`) changes what its brain computes with no identity but the format number to show it. |

The roster is exact: a zero-capacity type still lists its lanes (`universe/token_hashes.py:76-85`),
which is why an unconditional lane moves the layout hash on a pack with no items.

### 4.3 Transfer and the brain's identity

- Token transfer between packs is gated by `token_type_schema_hash`, which holds the encoding
  version and the payload features and no capacity (`token_hashes.py:51-61`). It does not move.
- A checkpoint written before the batch cannot be resumed after it: the format number refuses it.
- **What moves `brain_hash`.** It is the family hash of the brain declaration
  [read: `universe/families.py:456-465`, `universe/compiled.py:473`]. It moves when a declared
  field changes and at no other time. A change to what `TokenSetEncoder` computes that no field
  shows moves nothing but the checkpoint format.
- **The join.** The selector design says the encoder-side join "changes the network, so it moves
  the brain's identity and needs its own check against v3's bans"
  [read: [selector design §11.4](item-identity-selector.md#114-what-the-measurements-mean-for-the-design-judgement)]. The first version of this plan had
  `brain_hash` not moving and did not say that this departs from that text. For the brain's
  identity to move, the join has to be a declared field of `TokenSetConfig`
  (`config/brain_config.py:54-69`). 9.2 question 5 covers this.
- **The join against the bans.** It adds no parameter in its second variant and no table. It
  gathers by the compiled binding of a member row to its owner slot, which is a slot index used
  as an address, not as a key or an embedding. Bans 1 and 2 are about embeddings and keys, so the
  join does not break them as written. [judgement] It is still the first place the encoder
  routes by slot, and step B3 states that in the code and tests permutation of item slots.
- The transfer report gains the rows the selector design lists (observed to interchangeable,
  group added or removed, trait membership changed).

### 4.4 Not moved on purpose

One `instance` token type for all groups would be the most uniform result. It would change the
type roster and the payload schema, so `token_type_schema_hash` and the encoding version would
move on every pack and all token transfer would stop, with no behaviour gained. A48 decides the
affordance token's future. A44 leaves the three token types alone and does not block the merge.
[judgement]

### 4.5 One batch in A44, and two more moves after it

The integration tree combines three changes in one compatibility break.

- the `groups` declaration, the deleted spellings, the migration tool and the migrated packs;
- `identity`, capacity, item traits, the lane, the key vocabulary and the twin rule;
- the encoder-side join.

The A44 versions are declaration 5.0.0, compiled 1.96 and checkpoint 37.
Relative to the intermediate 1.95 build, 1.96 adds named collections,
checked object actions, placement commands and creation bodies. The version
changes on all 58 valid packs. The six packs with changed `items_hash` also
move their resume gate. All 58 retain the same compact layout. The three
deliberately invalid packs still fail validation.

This is one break for A44, not one break for A44 to A46 together. A45 adds q7's field and A46 adds q33's
fields and the stratum's (section 2.8). Each is a declaration schema move and a resume-gate move
on every pack. The first version of this section said "Packs and checkpoints break once"; that
was true of A44's own batch and false of the sequence.

## 5. Migration

### 5.1 The packs

This schema 4 census describes the inputs to migration. Revision
`b22e40ffb1` preserves the original script. The current script checks the
schema 5 group roster against the compiler.

[measured: `scripts/a44_encoder_join/pack_census.py`, a scan of every YAML file under `configs/`
by top-level family key, recorded in `results/pack_census.txt`; and the compiler CLI census in
[`WORKPLAN.md:180`](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/planning/release-0.2.1/WORKPLAN.md#L180)]

- 61 packs. 58 are valid and cover 83 levels. 3 are negative fixtures that must keep failing.
- 6 packs declare item types:

| Pack | Types (profile) | Ground cap + bag | Brain |
| --- | --- | --- | --- |
| `configs/reference/lunchbox` | lunchbox (meal) | 1 + 1 | `flat_mlp` |
| `configs/reference/model_pack` | apple (default_item) | 6 + 2 | `flat_mlp` |
| `configs/test/item_profile_rows` | battery (cell) | 2 + 0 | `token_set` |
| `configs/test/items_smoke` | apple (food), medkit (medical), coin (currency) | 10 + 3 | `flat_mlp` |
| `configs/test/token_transfer_b` | pebble (default_item) | 1 + 1 | `token_set` |
| `configs/trial_k_cold` | coat (garment_stats) | 2 + 1 | `flat_mlp` |

- No shipped pack has two item types on one profile.
- 29 packs declare an item profile that no type uses: 28 without item types, and `trial_k_cold`.
- 2 packs put traits on agent variables: `test/trait_roles_a` and `test/trait_roles_b`.
- 48 packs have a `flat_mlp` brain and 13 a `token_set` brain.
- Reference packs keep several families in one file under other names (`meal.yaml`,
  `machinery.yaml`, `world.yaml`). The tool must find a family by its key, not by a file name.

### 5.2 What the tool does to each pack

It follows `scripts/migration_0_2_1`: it reads a pack or a directory of packs and writes a new
directory, and it edits YAML in place of re-dumping it so comments and layout survive
(`scripts/migration_0_2_1/yaml_edit.py`).

1. **Agent group.** Create a group named `agent`, kind `agent`, capacity 1, identity `observed`.
   Move every `scope: agent` declaration into its members, in order, without `scope`.
2. **Bag.** Where `max_items_per_agent` is above 0, add a `bag` member that holds every item
   group, with that capacity. Refuse if a variable named `bag` exists.
3. **Item groups.** One per item type, named by the type's `id`, kind `item`, identity
   `interchangeable`, capacity `max_items_in_world + max_items_per_agent`, which is the arena
   size and so never binds. Members are the variables of the type's profile. Refuse a profile
   used by two types and say that the author must give each type its own roster. Report and drop
   a profile that no type uses.
4. **Affordance groups.** One per name in `environment.affordances`, kind `affordance`, capacity
   1, identity `observed`. Members are the `scope: affordance` declarations.
5. **Variables.** Remove what moved. Remove `scope` from what is left. Remove `item_profiles`.
6. **Items.** Remove `item_profile` and `max_items_per_agent`.
7. **Qualified text.** The migration rewrites profile prefixes in expression
   text, including the synthetic migration fixtures. A rewrite from
   `meal.servings` to `lunchbox.servings` does **not** make either form a valid
   expression. Neither schema binds an instance by its profile or group name.
   Use `item.servings` with a bound item. That spelling remains unchanged.
8. **Environment.** Remove the family, and its file if nothing else is in it.
9. **Traits.** Add `traits: {}` to `groups`. Move each entry of `variables.traits` that names a
   moved variable to `groups.member_traits`, spelled `group:member`. Add `member_traits: {}`
   where there are none.
10. **Brain.** Add `item_join: coordinates` to each `token_set` encoder,
    including level replacements.

The [migration tool](../../scripts/migration_0_2_1/README.md) converts declarations.
It uses the old profile order for item groups to preserve member rows and
retains item type order for behaviour and `bag.holds`. It refuses an exposed
registry order that would move columns. It warns if dropping an unused
profile would remove exposed rows. A mixed trait retains its remaining
carriers. The caller validates the resulting packs separately.

The release check compares seeded observations with a pre-batch compile
and checks the three negative fixtures. The expected parity for shipped packs
depends on interchangeable item groups, unchanged arena sizes and the existing
lowest-free-row allocator. It does not extend to arbitrary custom packs that
lose exposed rows.

### 5.3 Where the tool cannot do the work

- **Item packs.** One interchangeable group per type, with the arena unchanged, gives the same
  rows, slots and layout on all six. Only the spelling of an exposed member's ref changes, on
  three. `items_smoke` keeps its 13 rows. The first version gave it 39.
- **Test fixtures.** 59 test files hold a literal `scope: agent`, 99 mention `item_profile` and
  30 mention `max_items_per_agent` [measured: `grep -rl` over `tests`, `--include=*.py`]. The
  pack builder for tests is `tests/test_townlet/utils/builders.py`;
  `tests/test_townlet/builders.py` is a stub that raises. These are updated by hand in B1, and
  they are most of B1's size.
- **Experiment scripts.** `scripts/item_identity_135/packlib.py` writes packs, and its `shared`
  mode puts two types on one profile. It becomes two groups with equal rosters. The recorded
  results under `scripts/item_identity_135/results/` and `scripts/a44_encoder_join/results/`
  stay as records of the pre-batch tree. The README of the first and the header of each new
  file of the second say what produced them.
- **Documents.** 17 files under `docs/` and the README mention `item_profile`, `scope: agent`
  or `max_items_per_agent` [measured: `grep -rlE` over `docs README.md`].

## 6. The #135 done-check inside A44

### 6.1 Where each part sits

| Done-check part | Where it is built | Where it is confirmed |
| --- | --- | --- |
| An instance token carries a selector for its group where identity is observed | S2 (the catalog made general, no shipped pack reaches it), B2 (declared and consumed) | P3 |
| Item traits compile | B2 | B2's tests |
| The join is re-measured on a set brain and its encoding decided | Pre-measured here (6.2); M1 on real rollouts; built in B3 | P3 |

### 6.2 Pre-measurement run for this plan

[measured, toy: `scripts/a44_encoder_join/encoder_join_train.py`; output in
`scripts/a44_encoder_join/results/encoder_join.txt` and `results/encoder_join_slot_lanes.txt`;
CPU, one thread per job]

**The task** is the item-identity review's item-state task, unchanged: real reset observations
of 6,000 compiled worlds, each item's exposed value drawn per instance, and a target equal to
the sum over items of value times a function of position. Training is supervised regression,
3,000 steps, seeds 0 to 4. The number is held-out error relative to predicting the mean.

**The reference line.** A reader with every value and position but no binding scores 0.1205. It
ignores slots, so it scores 0.1205 on slots never occupied in training too [measured:
`results/encoder_join_slot_lanes.txt`, `unseen_values_without_binding`]. An arm above that line
on some slots has learned less than nothing about binding there.

**The change** is inside the network, outside the tree. Each present item-member row adds a
projection of its payload, and its variable's learned row, to the row of the item in its owner
slot, at the point where the encoder injects a learned identity. The gather is static: the
compiled layout says which member rows belong to which item slot. Nothing is added to any
payload. The member rows stay in the pool.

**Trained slots.** Mean, then the range over seeds.

| Arm | `interaction_mlp` + mean | linear + attention |
| --- | --- | --- |
| Today's join (recorded) | 0.130, 0.128 to 0.132 | 0.1217, 0.1213 to 0.1220 |
| Encoder join, its own projection | 0.0015, 0.0010 to 0.0022 | 0.0012, 0.0004 to 0.0018 |
| Encoder join, the member encoder's first layer (no new parameters) | 0.0006, 0.0004 to 0.0008 | 0.0013, 0.0004 to 0.0017 |
| The value on the item's own row (control) | 0.0004, 0.0003 to 0.0005 | 0.0011, 0.0004 to 0.0013 |
| No binding (reference) | 0.1205 | 0.1205 |

**Slots never occupied in training.** Every item is moved five rows up, into rows 5 to 8.
These historical numbers include a change of order. INTER shuffled the occupied
slots, while SHIFT moved the original alpha-first ordering. The reset scripts
now shift the very same shuffled items. [M1](../experiments/a44-encoder-join.md)
checks the stronger condition by replaying the same physical worlds on disjoint
slot ranges. Only M1 decides which slot lanes B3 reads.

| Arm | `interaction_mlp` + mean | linear + attention |
| --- | --- | --- |
| Today's join (recorded) | 1.96, 1.34 to 3.26 | 0.570, 0.334 to 0.832 |
| Best re-encoded coordinate (recorded) | 1.03, 0.42 to 1.62 | 1.24, 0.64 to 2.06 |
| Encoder join, its own projection | 0.086, 0.031 to 0.129 | 0.179, 0.106 to 0.323 |
| Encoder join, no new parameters | 0.101, 0.026 to 0.173 | 0.195, 0.078 to 0.323 |
| The value on the item's own row (control) | 0.052, 0.005 to 0.146 | 0.070, 0.010 to 0.158 |
| No binding (reference) | 0.1205 | 0.1205 |

**The join with the two slot lanes zeroed.** The review added this arm; it is now an option of
the script (`--slot-lanes zeroed`) and was re-run here on five seeds per brain. The encoder is
the "no new parameters" join. Before encoding, `item_slot` on item rows and `owner_slot` on
member rows are set to zero. Range over seeds.

| | `interaction_mlp` + mean | linear + attention |
| --- | --- | --- |
| Trained slots | 0.0004 to 0.0008 | 0.0003 to 0.0022 |
| Slots never occupied in training | 0.0004 to 0.0008 | 0.0003 to 0.0022 |
| Parameters | 34,049 | 29,889 |

The recorded rows are from `scripts/item_identity_135/results/state.txt`. The
`interaction_mlp` control reproduced its recorded row to every digit shown when this plan was
first written, and the two reference lines match (0.1205, 0.4134). These are
consistency checks. The historical files have no tensor digest proving data
identity. The attention control was added in the correction.
`results/encoder_join.txt` was produced before the script had the `--slot-lanes` option.
It records the published-lane setting with the historical SHIFT ordering.

What it shows:

- **On trained slots the encoder-side join binds item state to its item on both set brains:**
  by the means, 80 to 200 times below the no-binding line, and 55 times below on the worst
  seed. Re-dealing the values among the items moves the output to the new target (0.0006 to
  0.0015) and away from the old one (0.25).
- **The variant with no new parameters is as good as the one with its own projection.**
- **On unseen slots, with the lanes published, the join is not reliably better than no
  binding.** On `interaction_mlp` the join arms straddle the line (0.026 to 0.173 and 0.031 to
  0.129 against 0.1205), and the control's range (0.005 to 0.146) overlaps them almost
  completely. The first version's "about two times worse than on the item's own row" compared
  two means that the data does not separate. On attention the join arms' means are above the
  line (0.179 and 0.195). The control is lower there: four of its five seeds are below every
  join seed, and one is above the line (0.158).
- The join is far less bad on unseen slots than today's coordinate or any re-encoded one, which
  are 3 to 27 times the line.
- With the lanes zeroed, the unseen-slot and trained-slot errors agree to the
  recorded precision. Pooling has no remaining item-slot coordinate input in this
  fixture. The `interaction_mlp` ranges overlap on trained slots (0.0004 to 0.0008).
  The historical setup cannot isolate slot movement from ordering or establish
  that the paired mean on trained slots is no worse. M1 tests both directly.

Conditions the measurement did not cover:

- **`slot_identity: none`.** Every job ran under `learned`.
- **A real rollout.** It is a supervised toy on reset observations. The per-instance values are
  written into the observation outside the tree, because a pack gives one initial value per
  profile [read: `scripts/item_identity_135/state_common.py:1-7`]. Values that change during an
  episode and two instances of one group with different values in a real environment are not
  covered.
- **Most of the arena.** Training has 2 to 4 items in rows 0 to 3 of 13. "Unseen" means rows 5
  to 8.
- **A roster of several members.** Each of the two profiles has one member.
- **An equal budget for the baseline.** The "today's join" row for `interaction_mlp` was
  recorded at 12,000 steps with a constant rate of 0.001. The new arms ran 3,000 steps at 0.002
  with a linear schedule. The attention row is at 3,000.
- **A linear row encoder under mean pooling.** The join is additive there and cannot bind; that
  brain is already stamped `sums_only`.
- **Item-scope effect rows.** They carry an `owner_slot` of their own
  (`universe/dto/token_spec.py:365`). The data has no item effect, and the zeroed arm does not
  touch that lane.
- Five seeds, one budget.

To reproduce the historical ordering, use revision `b22e40ffb1` and a fresh
directory `$E` outside the checkout. Current scripts use paired shifts and record
both the requested and effective split sizes.

```sh
for m in identical none; do for lo in $(seq 0 500 5500); do echo "$m $lo $((lo + 500))"; done; done \
  | xargs -P 4 -L 1 sh -c 'uv run python scripts/item_identity_135/binding_generate.py --out "$0" --mode "$1" --lo "$2" --hi "$3" --nverify 400' "$E"
for m in identical none; do uv run python scripts/a44_encoder_join/merge_shards.py --out "$E" --mode $m --shards 12; done
C="--steps 3000 --lr 2e-3 --schedule linear --n-train 5000"
for s in 0 1 2 3 4; do
  for b in imlp attn; do
    uv run python scripts/item_identity_135/state_train.py --out "$E" --runs control --arm on_row --brain $b --join identity --seed $s $C
    uv run python scripts/a44_encoder_join/encoder_join_train.py --out "$E" --runs join_zeroed --variant shared --slot-lanes zeroed --brain $b --seed $s $C
    for v in own shared; do
      uv run python scripts/a44_encoder_join/encoder_join_train.py --out "$E" --runs encoder_join --variant $v --slot-lanes published --brain $b --seed $s $C
    done
  done
  for a in ordinal onehot blocks; do
    uv run python scripts/a44_encoder_join/flat_types_train.py --out "$E" --runs flat_types --arm $a --seed $s $C
  done
  for p in lowest random; do
    uv run python scripts/a44_encoder_join/flat_spread_train.py --out "$E" --runs flat_spread --placement $p --seed $s $C
  done
done
for s in 0 1 2; do
  uv run python scripts/a44_encoder_join/flat_spread_train.py --out "$E" --runs flat_spread --placement random \
    --seed $s --steps 12000 --lr 2e-3 --schedule linear --n-train 5000
done
uv run python scripts/item_identity_135/ext_report.py --runs "$E/control" "$E/encoder_join" "$E/join_zeroed"
uv run python scripts/a44_encoder_join/seed_table.py --runs "$E/control" "$E/join_zeroed"
uv run python scripts/a44_encoder_join/flat_report.py --runs "$E/flat_types" "$E/flat_spread"
```

Each new results file starts with the jobs that produced it and their CPU time. The jobs
added for this correction took 36 CPU-minutes in their training loops and 11 minutes on four
cores. The 20 `--slot-lanes published` join jobs and the `interaction_mlp` control were run for
the first version (36 CPU-minutes) and were not repeated, except one.

### 6.3 The three questions left to A44

**Outcome, 19 December.** The [M1 and P3 report](../experiments/a44-encoder-join.md)
records the protocol, 120 initial fits, 80 redesign fits and 85 production
confirmations. The CPU experiments below informed the plan. The production
measurements in the report decide the implemented choices (§9.2).

The selector design left its questions 1, 8 and 3 to A44
[read: [selector design §12](item-identity-selector.md#rulings-and-what-remains)]. The numbers below are its numbers, not
those of section 9.2.

**Question 1, conditional or unconditional lane.** No measurement. The decision's condition is
whether A44 moves the layout hash on every pack. It does only if the two `effect_` keys are
renamed (section 2.7). 9.2 question 2 takes both together.

**Question 8, a one-hot for `flat_mlp`.** [measured, toy: `flat_types_train.py`,
`results/flat_types.txt`] On the four-type task, 3,000 steps, ranges over five seeds:

| What `flat_mlp` is given | Held-out error |
| --- | --- |
| One ordinal lane per item row | 0.25 to 0.49 |
| A one-hot of the type, four lanes per item row | 0.0034 to 0.0044 |
| The type as the row's block (no lane) | 0.0004 to 0.0005 |
| Type counts, no binding (reference) | 0.308 |

The reference is the selector design's, from its run of the same task on the full held-out set
[read: [selector design §11.1](item-identity-selector.md#111-the-selector-with-four-types)]; this probe drops the worlds in which one
type has more than three items, which a three-row block cannot hold. The ordinal fails: three
of five seeds are above that reference. The one-hot passes the 0.01 mark the first plan set.
[judgement] Build the one-hot for `flat_mlp` in B2. Its width is the number of catalog entries,
so the flat layout varies by pack, which is already true of `flat_mlp`. Confirmation in P3: the
same task on packs built from the tree after B2, with four observed groups, `flat_mlp`, seeds 0
to 4. *Decides:* error at or below 0.01 on every seed closes the question.

**Question 3, a learned row for the shared entry.** A design choice (2.5). No run separates the
options.

**The join.** The original M1 plan follows. M1 began with S1 and finished
before B3. The [measurement report](../experiments/a44-encoder-join.md)
records the protocol, redesign and production confirmation.

- *Question:* does the encoder-side join bind item state in real rollouts, where values change
  and instances of one group differ, under both `slot_identity` settings, with and without the
  slot lanes?
- *What to run:* supervised regression on observations collected from seeded random-policy
  rollouts of two packs built for the purpose: one group with one decaying member, and one group
  with three members. Items spawn and despawn during the rollout, so they reach most arena rows.
  The target is the review's (value times a function of position, summed over items), computed
  from the environment's state, not from the observation. Arms: today's join; the encoder join
  without new parameters, lanes published; the same with lanes zeroed. Brains: `interaction_mlp`
  + mean and linear + attention, each under `learned` and `none`. Seeds 0 to 4. The same budget
  for every arm. The encoder is the tree's, subclassed outside the tree as in 6.2.
- *Decides:* build the join in B3 if, on both brains, the join arm is at or below one tenth of
  the no-binding reference on every seed and the today's-join arm is not. Build it without the
  slot lanes if the zeroed arm is no worse than the published arm on rows seen in training and
  better on a held-out set of rows. If the three-member pack fails where the one-member pack
  passes, the join needs the member's key in the projection and B3 is redesigned before it is
  built. If both fail, B3 is dropped, the encoding question reopens, and the batch lands without
  a join change.
- *Cost:* about 120 jobs of one to three CPU-minutes, plus rollout collection. CPU is enough.

### 6.4 Does any of this need training?

No reinforcement-learning run is needed to decide anything in A44. Every question above is "can
the brain read this from the observation", and supervised regression on real observations answers
that.

One training comparison would be informative without deciding the encoding: whether the join
changes what an agent learns on a level whose reward depends on per-item state. If that evidence
is wanted, the run is declared in advance as: one such level; two cohorts (join on, join off) of three
seeds each; mean evaluation return at a fixed step budget; the join "matters" if the cohorts'
ranges do not overlap. It needs the join to be a declared setting. It can run beside the build,
and nothing waits for it.

### 6.5 The slot-order channel

Review decision 5 of the item-identity review leaves it to A44
([review §6](https://github.com/tachyon-beep/hamlet/blob/8158d9ce3/docs/design/item-identity-review.md#6-decisions)). A spawn takes the lowest free row
(`items/manager.py:431`), so row order records spawn order. The review measured that a brain can
read a type from that order when one type's rule always spawns first. No variable was exposed, and
errors are relative, over five seeds of supervised training [measured, toy].

| Brain | Rule order as trained | Rule order reversed |
| --- | ---: | ---: |
| `flat_mlp` | 0.844 | 1.63 |
| `interaction_mlp` + mean | 0.838 | 1.59 |
| Ideal reader of slot order | 0.827 | 1.52 |

An error of 1 is no better than predicting the mean. The set brain has no row index, so it presumably
reads `item_slot` [inferred, no ablation]. `flat_mlp` also learns a marker variable by row. Its error is
0.001 on slots seen in training and 1.23 on slots that were not. These runs predate A44.

The first version of this plan closed the channel by a seeded random row choice (its step B4) and
said it "costs one stream". It has a cost that was not stated.

[measured, toy: `scripts/a44_encoder_join/flat_spread_train.py`, `results/flat_spread.txt`]
`flat_mlp` on the item-state task of 6.2, trained and tested under the same placement. Ranges
over seeds.

| Placement of items in the 13-row arena | Steps | Held-out error | Training error |
| --- | --- | --- | --- |
| Lowest rows, as now | 3,000 | 0.0047 to 0.0055 | 0.002 |
| Uniformly random rows | 3,000 | 0.054 to 0.062 | 0.003 |
| Uniformly random rows (3 seeds) | 12,000 | 0.037 to 0.045 | below 0.0001 |

Random rows cost `flat_mlp` about ten times its error at the same budget. Four times the budget
does not recover it, and the gap is then between training and held-out error. Four of the six
item packs are `flat_mlp`.

**Implemented choice.** A44 keeps the lowest-free-row allocator. A `flat_mlp`
can use row position as a clue to spawn order. A `token_set` can use
`item_slot` and the matching `owner_slot` on present member rows. Both
production join settings retain these coordinates under decision 4(a).
Declaring groups interchangeable shares or omits their selector. It does
not hide correlations between slot order and item behaviour.

## 7. Staging

### 7.1 The gate for every step

The following checklist was written for separate step PRs. The implementation
combined the steps in an integration branch. This checklist records the plan,
including its historical counts. For the checks that apply today, see
[the local gate](../../CONTRIBUTING.md#the-local-gate).

- `uv run ruff check .`
- `uv run black --check src tests scripts`
- `uv run mypy src/townlet`
- the no-defaults lint at its ceiling (`scripts/no_defaults_lint.py`; 262 at the basis, 261
  after S1); the ceiling does not rise
- compiler CLI validation of all 61 packs: 58 valid covering 83 levels, 3 negative fixtures
  failing as expected (`scripts/validate_compiler_cli.py`)
- the full test suite on CPU
- the seven process-isolated parent-custody cases, each in a fresh process
  (`tests/test_townlet/regressions/bac/`)
- `git diff --check`

Each PR updates the documents it makes untrue, in the same PR.

### 7.2 Steps

The table describes the integration tree as of 20 December. S1–S3 name
implementation steps here. The independent single-agent world model also called
S1 remains in force. The measurements record their own source revisions.

| Step | Implementation or evidence | Status |
| --- | --- | --- |
| S1 | [Group table](../../src/townlet/universe/dto/group_table.py) and binding metadata used for capacity and row publication | Built |
| S2 | Catalog contexts and selector policies for effect and item rows. The two `effect_` hash keys retain their original spelling. | Built |
| S3 | Named collection members with instance, owner and world checks in `CollectionStore` | Built |
| M1 | [Member-sensitive redesign](../experiments/a44-encoder-join.md#member-sensitive-redesign) following the failed three-member sum | Measured on CPU |
| B1 | Schema 5 loader, group lowering, [migration](../../scripts/migration_0_2_1/README.md), fixture and pack changes, versioned artifact and checkpoint changes | Built |
| B2 | Live group limits, conditional selector, group keys and traits, twin checks, transfer reports and flat one-hot expansion | Built |
| B3 | Required `item_join` with `coordinates` and `members`. Both slot coordinates stay in use. | Built |
| P1 | Collection predicates and loops, explicit spatial placement and attachment, creation bodies, removal and effect rollback | Built |
| P2 | [Architecture](../architecture/VFS.md#9-variable-groups-and-instancing), [field reference](../config-schemas/groups.md) and current design notes | Updated for schema 5 |
| P3 | [Production confirmation](../experiments/a44-encoder-join.md#p3-confirmation-on-the-integrated-compiler-and-networks) on the integrated B2/B3 code | Measured on CPU |

Three things the first version's staging got wrong, and what replaces them:

- **Steps no pack could reach.** Its S2 and S3 built block allocation and block keys that no
  shipped pack exercises before B2. The new S2 has the same property for the item path: no pack
  has an item catalog until B2. Its tests therefore build a token spec directly, as the selector
  design's T11 does. This is stated so that nobody reads "all 61 packs unchanged" as coverage of
  the new path.
- **A derivation that was undefined.** S1's table was one group per item type with its own
  roster, which has no meaning while two types may share a profile. That is legal until B1 and
  `packlib` does it. S1's table keeps the profile as the roster.
- **B1's size.** B1 is the 61 packs plus the test fixtures and documents counted in 5.3. It is
  the largest PR of A44 and is mostly mechanical.

### 7.3 Tests, and the mutant each must kill

The selector design's tests T1 to T14 [read: [selector design §10](item-identity-selector.md#10-tests-and-build-order)]
are used as written, with "type" read as "group". They are not repeated here. The table lists
where each lands and the tests this plan adds.

| Step | Test | Mutant |
| --- | --- | --- |
| S1 | All 61 packs: every stamped hash equal before and after | Any consumer reading a different capacity or ref |
| S1 | Table from a two-type fixture on one shared profile: two groups, one roster | A group per profile |
| S1, S2 | `presence_varies`, the table builder, the input assembler and `identity_keys` contain no comparison with `"item"` or `"effect"` (source check; selector T11) | A name branch added back |
| S2 | A spec built at the type level with an item catalog: contexts, keys and table rows as the selector design's section 2; an `agent` type with an empty catalog builds unchanged (T11, T13) | A second code path for `item` |
| S2 | An identity of unknown type raises | The fall-through to `effect` at `observation.py:209-222` |
| S3 | Add, remove and full behaviour equal to today's inventory on recorded sequences | First-empty slot rule changed |
| S3 | Two worlds: an id of world 0's item written into world 1's bag is refused | The registry's row check reused on ids |
| B1 | Migration: observation tensors bit-equal for all 58 valid packs, over a seeded rollout | A member moved out of order; a capacity mis-derived; a row re-ordered |
| B1 | Each removed spelling is refused with a message that names its replacement | A silent accept of `scope:` |
| B1 | An agent group with capacity 2 is refused and the message names A45 | Capacity ignored |
| B1 | Each negative fixture fails with its original diagnostic code | A fixture that now fails for the migration's reason |
| B1 | A checkpoint of format 36 is refused | Format not bumped |
| B1 | `trait_roles_a` and `trait_roles_b`: the trait rows of the observation hash are equal before and after | A member trait dropped or renamed |
| B2 | Selector T1 to T10 and T14: the twin table, selector exchange, interchangeable groups bit-identical, hidden rows zero, migrated packs keep their layout, transfer by key, refusals | As listed there |
| B2 | A group at its capacity: a spawn is refused while the arena has free rows, and the refusal is counted | The limit read from the arena |
| B2 | A refused effect cascade that spawned an item of a group one below its capacity: after the rollback, the next spawn of that group is admitted and takes the same row and id as in a run without the cascade | A live count stored outside the rollback (`effects/admission.py:119-191`) |
| B2 | A new episode starts every group's count at zero | A count carried across `reset_state` (`items/manager.py:280-289`) |
| B2 | Agent group at capacity 3, type level: another instance's member row has owner kind `group`; the observer's own has `none` | One owner assumed (ban 4) |
| B2 | `flat_mlp` on a level with two observed groups: the one-hot lanes are present and exchange with the items' groups | An ordinal passed through |
| B3 | Re-dealing member values among present items changes the pooled output; with the join set off it changes only through the member rows | Join gathered by the wrong owner slot |
| B3 | An absent item, or an absent member row, contributes exactly zero | Bias leaking through a missing presence mask |
| B3 | A pack with no exposed item member has the same forward pass under both settings | Join applied unconditionally |
| B3 | With the join on and the lanes not read: permuting the item slots, with their member rows, leaves the pooled output equal | A slot input left in |
| P1 | `count(bag)` follows pick-up, drop and removal; a `when` on it masks the action | A stale count read before the tick's writes |
| P1 | Removal frees the row, the bag slot and the respawn timer | A leak of any of the three |
| P1 | A remove command inside a refused effect cascade: the item, its bag slot, its `held` entry and its respawn timer equal their values before the cascade | Despawn left outside the rollback |
| P1 | A pickup of an item whose group is not in the bag's `holds` is refused | `holds` ignored |

The first version listed two tests that cannot be written: "Checkpoint round trip mid-episode"
for the free rows, and "Resume mid-episode" for a new stream. A checkpoint is `INITIAL` or
`COMPLETED` and is taken only at a batch-episode boundary
[read: `environment/vectorized_env.py:2840-2855`, `docs/architecture/RUNTIME.md:381-386`], and
item state is rebuilt at reset (`items/manager.py:280-289`). The rollback tests above replace
them.

### 7.4 Order and parallel work

This is the original staging plan. The implementation record is in §7.2.

- S1 first. Everything reads the table.
- Then S2 and S3 in parallel. They touch the token spec and input assembler, and the inventory.
- M1 runs from the start, beside everything. It needs only the current tree.
- B1 after S1 to S3. Then B2. Then B3, which edits the same encoder code as B2's one-hot.
- The batch merges once, after B1 to B3 pass the gate together on the integration branch.
- P1 and P2 after the batch, in parallel. P3 last.

## 8. Risks and unknowns

This section records risks identified on 17 December. P1 subsequently
extended [admission rollback](../../src/townlet/effects/admission.py) to
cover removal, including the bag, timers and capacity refusals. The
[production confirmation](../experiments/a44-encoder-join.md#p3-confirmation-on-the-integrated-compiler-and-networks)
addresses the changing scalar values and multiple members on the tested CPU
tasks. The gate and device checks are separate.

**Determinism and replay.**

- The allocator does not change, so no item takes a different row than it does today, and no
  stream is added.
- **The mid-episode custody surface is the effect-admission rollback.** A cascade of effect
  commands that is refused part-way is undone from a snapshot. For items the snapshot holds each
  world's active items, free rows and position index, the live-item map, the id counter and the
  state of each world's item stream [read: `effects/admission.py:119-191`]. The comment at
  `items/manager.py:429-430` exists for this: a free row is chosen by `min`, because `set.pop()`
  keeps a cursor the snapshot cannot restore. The first version of this plan called the free
  rows "resumable state" and cited checkpoints; they are not in any checkpoint.
- **The count limit must not add state to that surface.** It is computed from the live items
  each time, so the snapshot already covers it. A cached count would be a field the snapshot
  misses. A test in 7.3 kills that.
- **The remove command is outside the snapshot today.** The module says it "is not a
  transaction for ... item pickup/despawn" [read: `effects/admission.py:3-8`]. A remove command
  that can run inside a cascade must either be refused there or be covered: the snapshot would
  also hold each world's `held` map, cooldowns and respawn timers, and the inventory's slots and
  metadata. P1 decides and tests it.
- The lane is written from the instance's group with no draw, so replay is unaffected.

**World isolation.** A bag entry must name an item of the bag owner's world. The registry's
check does not cover it (section 2.4); the bag's own check does. It cannot be fully exercised
until A45 puts two agents in one world, where an agent's index is no longer its world
(`items/manager.py:231-234`).

**Scale.** Under the pool, a member of one group has a row for every arena slot, and attention
is quadratic in rows (section 2.7). Whether many absent rows slow learning or only cost compute
is not measured.

**Scope.** B1 rewrites every pack and most test fixtures in one PR. It is mechanical, and the
migration check makes it verifiable, but it will conflict with any other open PR that touches a
pack.

**What the repository does not settle.**

- What the reserved token type name `group` (`token_spec.py:134`) is intended for.
- Whether any consumer outside the tree reads `environment.affordances`.
- How A45 will index agent instances inside a world, and whether one brain may observe from two
  agent groups. The key design does not depend on either; the `agent` token's mechanism does.
- What else in A45 rewrites every pack. If q7's field is the only thing, Declaration A+ saves
  one full rewrite; if not, it saves none.
- Whether the join holds for a roster of several members, under `slot_identity: none`, or for
  values that change in an episode. M1 answers this.
- Whether the item-scope effect row's `owner_slot` needs the same treatment as `item_slot`.
- How well a set brain reads a group from `item_slot` under blocks. It was not measured, and the
  recommendation does not rest on it.

**Not re-run for this correction.** The 20 recorded join jobs other than one, and the
`interaction_mlp` control, are as first recorded. The compiler CLI census (58 valid, 83 levels)
is quoted from the work plan; `pack_census.py` compiled the 34 packs that declare an item
profile, which include the six item packs, and not all 58.

**To verify on CUDA later.** None of this has been run there.

- Every test in 7.3 that compares tensors bit for bit.
- The item publisher normalises slots once "exactly as the compiler does", because a division on
  CUDA can round differently (`token_publishers.py:736-740`). The selector lane is an integer
  with no division, and the encoder-side join gathers by integer index; this should be confirmed
  on the device.
- The encoder join's indexed add, for determinism under the settings the suite uses.
- Throughput with a larger item token count.

## 9. Decisions

### 9.1 Settled by a standing rule or a recorded decision

Only what a rule or a decision settles without a choice. The first version listed two entries here
that were choices: "rename the two `effect_` hash keys" and "a conditional lane". Both are now
9.2 question 2.

| Question | Rule or decision | Outcome |
| --- | --- | --- |
| Keep `scope`, `item_profile` or `environment.affordances` as accepted old spellings? | One spelling per concept; no compatibility shims | No. Each is refused with a message naming its replacement. This applies under Declaration A only. |
| May the agent group's capacity be left out? | No hidden defaults | No. It is required, and it replaces the unstated 1. |
| An agent group with capacity above 1 in A44? | q54's precedent: refuse what is not built, by name | Refused, naming A45. |
| A traitless observed group and the shared entry under `slot_identity: none`? | The [selector twin rule](item-identity-selector.md#5-the-twin-rule-for-item-types) applies | Refused on a feedforward set brain. Binding recurrent set brains get `history_only`. Linear rows with mean pooling refuse these varying-presence twins. |
| The spelling of the identity setting? | Decided 17 December ([selector design §12](item-identity-selector.md#rulings-and-what-remains)) | `identity: observed` or `interchangeable`. |
| Report trait-membership changes on transfer? | Decided 17 December ([selector design §12](item-identity-selector.md#rulings-and-what-remains)) | Yes, for effects too. |
| Is the arena size, derived from the ground cap and the bag, a hidden default? | [q58](../architecture/DECISIONS.md#q58) | No. It is derived from declared values and shown by `inspect`. |

### 9.2 Design choices, alternatives and reasons

Only what blocks the first step or is expensive to reverse. Options (a) to (c) are the ones
compared; the [decisions of 18 December](#rulings-18-december-2026) follow.

**1. How an item row tells the brain its group, and what a group's capacity is.**

- *Options.* (a) One pooled item arena; a selector lane on the item row; a group's capacity is a
  limit on live instances. This is the design decided on 17 December. (b) A block of rows per
  observed group, sized by its capacity, with identity read from the row's position;
  interchangeable groups share a pool of the arena's size. (c) Blocks as this plan first had
  them, where interchangeable groups also add up.
- *Chosen:* (a). This reverses the first version of this plan, which recommended (c).
- *What decides it.* Nothing shipped separates (a) from (b). Under (b), `item_slot` carries the
  group and must be redefined before the twin rule is true; rows multiply for any world that
  mixes types up to a shared limit; the allocator changes. (b) is better for `flat_mlp` and for
  worlds with a few stateful types and a limit per type.
- *Cost to reverse.* Before a pack declares an observed group: S2 only. After: the layout of
  every such pack changes, and brains trained on them are discarded.
- *Evidence.* Section 2.7; `results/pack_census.txt`; `results/flat_types.txt`.

**2. Whether A44 renames the two `effect_`-prefixed hash keys, which would make the lane unconditional.**

- *Options.* (a) Keep the two keys and make the lane conditional. No shipped pack's layout hash
  moves for the mechanism. Two keys inside a hash payload say `effect_` while listing item
  entries, and there are two selector rules. (b) Rename them, as the 17 December decision has A44
  do. `layout_hash`, `observation_schema_hash` and `vfs_hash` then move on all 58 compiling
  packs; that decision's own condition then makes the lane unconditional; the six item packs gain
  one observation column per item row; there is one selector rule.
- *Chosen:* (a). It follows "preserve artifact identity where behaviour has not changed",
  and it lets the migration be checked by equal hashes and bit-equal observations on every pack.
  It sets aside "one spelling per concept" for two names that no author types.
- *Cost to reverse.* One move of three hashes on every pack, which can ride any later batch that
  moves the layout everywhere.
- *Evidence.* Sections 2.7 and 4.2; [selector design §3, §9 and §12](item-identity-selector.md#rulings-and-what-remains).

**3. Which declaration, given that A45 and A46 rewrite every pack again.**

- *Options.* (a) A `groups` family now: all 61 packs in A44, then a field each in A45 and A46.
  (b) Lower today's families: 6 packs in A44, then all 61 structurally in A45 and again in A46.
  (c) A `groups` family now that already carries q7's and q33's fields, each with one accepted
  value: all 61 in A44, and at best only the stratum in A46.
- *Chosen:* (a). The structural rewrite changes no behaviour in A44, so it can be checked
  bit for bit; in A45 it cannot. Not (c): it asks for spellings from two activities that are not
  designed, and for required fields with nothing to consume them.
- *Cost to reverse.* After B1, a second rewrite of every pack and fixture.
- *Evidence.* Section 2.8; [q7](../architecture/DECISIONS.md#q7) and [q33](../architecture/DECISIONS.md#q33).

**4. What happens to `item_slot`, and to `owner_slot` on member rows.**

- *Options.* (a) Keep them published and read, as now. Set brains keep a slot input; on slots
  not seen in training the join is no better than no binding; the slot-order channel stays for
  set brains. (b) Keep them published; a `token_set` encoder that joins item state does not read
  them. No payload, encoding or transfer hash moves. `flat_mlp` is unaffected. (c) Remove both
  from the payload. `token_type_schema_hash` and the encoding version move on every pack, all
  token transfer across the change stops, and q53a is reversed.
- *Chosen:* (b) on condition that M1 confirmed the join and the zeroed arm on rollouts, otherwise
  (a). The condition was not met, so [(a) applies](#question-4-resolved-on-19-december-2026).
- *Cost to reverse.* (b): one branch in the encoder, tied to the join setting; no hash beyond
  that setting's. (c): a second encoding break.
- *Evidence.* Section 6.2, the zeroed arm: 0.0004 to 0.0008 and 0.0003 to 0.0022 on trained and
  on unseen slots, against 0.026 to 0.323 on unseen slots with the lanes read.

**5. Whether the encoder-side join is a declared setting of the `token_set` encoder.**

- *Options.* (a) Declared: a required field with two values, today's coordinate join and the
  encoder-side join. `brain_hash` moves on the 13 packs with a `token_set` brain, 12 of which
  expose no item member and compute the same thing under either value. The migration writes
  today's value. (b) Not declared: the encoder's definition changes and only checkpoint format
  37 marks it. `brain_hash` moves on no pack. One shipped pack changes what its brain computes.
- *Chosen:* (a). The selector design, accepted as a whole on 17 December, says the join
  moves the brain's identity. A declared setting also makes the join something an experiment can
  vary, and would have given question 4 (b) a place to live.
- *Cost to reverse.* Removing the field later moves `brain_hash` on the same 13 packs again.
- *Evidence.* Section 4.3; [selector design §11.4](item-identity-selector.md#114-what-the-measurements-mean-for-the-design-judgement);
  `universe/families.py:456-465`.

<a id="rulings-18-december-2026"></a>

### Decisions (18 December 2026)

All five recommendations of 9.2 were accepted as written.

| Question | Decided |
| --- | --- |
| 1 | (a): one pooled item arena, a selector lane on the item row, capacity as a limit on live instances. |
| 2 | (a): the two `effect_`-prefixed hash keys keep their names; the lane is conditional. |
| 3 | (a): a `groups` family now, in all 61 packs; A45 and A46 each add a field. |
| 4 | (b), if M1 confirms the join and the zeroed arm on rollouts; otherwise (a). M1 decides which, and its result is recorded below. |
| 5 | (a): the join is a declared, required setting of the `token_set` encoder. |

#### Question 4 resolved on 19 December 2026

**(a) applies.** Option (b) was conditional on the rollout
measurement. Zeroing `item_slot` on item tokens and `owner_slot` on their
member tokens improved the mean on withheld slots in all eight comparisons.
It worsened the mean on seen slots in three. That fails the predeclared
requirement of no worse seen error in every cell. For example, three members
with the interaction MLP and `slot_identity: none` went from 0.002495 to
0.003052 mean relative MSE. Both production settings publish and read the two
coordinates. The holder's bag coordinate is a separate field throughout.

The [M1 results](../experiments/a44-encoder-join.md#primary-result) also
determine which encoder-side join to use. A sum of affine projections passed
the one-member test and failed all 40 three-member fits. It loses the
association between values and descriptors when sums stay constant. The
redesign multiplies each projection, including any identity and trait terms,
by the member's own normalised value before summing by owner. This adds no
parameters and preserves the original tokens. Identical descriptors with
identical traits and no learned keys still give no way to identify which
of two members supplied which value. The probe checked for independent
descriptors when testing `none`.

In the [P3 confirmation](../experiments/a44-encoder-join.md#p3-confirmation-on-the-integrated-compiler-and-networks),
all 40 `members` fits passed the seen-slot test and all 40 `coordinates`
controls missed it. All 20 three-member production fits with the join got
the direction of every equal-sum swap right. All five four-group flat
fits passed the 0.01 criterion. The result is specific to the tested
scalar readout, brains and training slots. Unseen-slot error remains high
in several cells. For two-lane cyclic values the implementation uses a
second coefficient (a channel rotation, or `tanh` at width one). This is
unit-tested separately. A single continuous scalar cannot encode every
phase uniquely.

### 9.3 Can wait

These were implementation choices or later design work in the 18 December
plan. Rows marked S3, B1–B3 and P1 describe the implemented choices.

| Question | Choice or recommendation | Step |
| --- | --- | --- |
| Where variable traits live after agent variables move | `groups.member_traits`, named `group:member`; `variables.traits` for world variables | B1 |
| The order of registry variables once they are declared in two families | Agent members, affordance members, then world variables | B1 |
| A learned row for the shared entry? | Yes | B2 |
| A one-hot of the selector for `flat_mlp`? | Yes | B2 |
| May a group's capacity exceed the arena? | No; refuse it as unreachable | B2 |
| The join variant: its own projection or none? | None; no new parameters | B3, after M1 |
| The name and values of the join setting | `item_join: coordinates` or `item_join: members` | B3 |
| Close the slot-order channel by a random row choice? | No. It costs `flat_mlp` about ten times its error on the toy. Document the channel for `flat_mlp` | Any time |
| What the bag holds: instance ids, or arena rows? | Instance ids, as now, with the bag's own isolation check | S3 |
| May a remove command run inside an effect cascade? | Yes, with the rollback extended to cover despawn | P1 |
| The spelling of the bag reads | `count(bag)`, `count(bag, <group>)` | P1 |
| How an `agent` row of another instance is told apart by group | Leave to A46's decision on exposure | A45, A46 |
| Where affordance traits live | Stay in `affordances` until A48 | A48 |
| Whether `kind` survives templates | Leave to A48 | A48 |
| Whether `max_items_in_world` becomes a rule about space | Leave to A46 | A46 |
| The optional training comparison of 6.4 | Not needed; run it only if the evidence is wanted | Any time |
