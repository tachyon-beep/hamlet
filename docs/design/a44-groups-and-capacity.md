# A44 groups and capacity: design and implementation plan

Status: **design and plan, not built.** This is the plan for activity A44, the first track of
step B (several agents per world). It does not implement anything.

Basis: the release line at `f294a04a` (declaration schema 4.0.0, compiled schema 1.94,
checkpoint format 36, encoding `token-2.1`, transport `compact-1`). Paths are under
`src/townlet/` unless they start with `docs/`, `planning/`, `scripts/`, `configs/` or `tests/`.

Labels: **[read]** read in the source or a recorded ruling at the basis, with file and line;
**[measured]** run for this plan on CPU, with how; **[judgement]** my reasoning, not run and not
ruled. Nothing here was run on CUDA, and nothing here says anything about CUDA.

Rulings are quoted from `docs/architecture/OPEN_QUESTIONS.md`, `docs/architecture/CHANGES.md`,
`planning/release-0.2.1/ACTIVITIES.md` and section 12 of
[the selector design](item-identity-selector.md). Where this plan recommends something that a
recorded ruling words differently, it says which ruling and what the change costs.

## 0. The recommendation in short

1. A new pack family, `groups`, declares every instanced thing: the agent, each item type and
   each affordance. A group has a name, a kind, a capacity, an identity setting and a member
   roster of variables.
2. A group's capacity is a per-world maximum fixed at compile. Each group owns a contiguous
   **block** of instance rows of that size, in storage and in the token layout.
3. Because the block is fixed at compile, which group a token row belongs to is a compiled fact.
   An observed group's rows read one learned row keyed by the group, through the mechanism that
   static rows already use. **No selector lane is added to any token.**
4. Groups declared `identity: interchangeable` share one anonymous block per token type. A pack
   whose item types are all interchangeable keeps today's item layout.
5. The agent key is the group. An instance token of an agent group reads the group's row; a
   member row of another instance is keyed by (group, member). Nothing is keyed by a slot.
6. `bag` is a declared collection member of the agent group. It replaces
   `items.max_items_per_agent` and is today's inventory tensor with a declaration.
7. The item-state join is made inside the encoder, by a static gather. A pre-measurement for
   this plan shows it binds on both set brains (section 6).
8. A44 does not add the agent axis. An agent group with capacity above 1 is refused until A45.
9. All identity moves land once, in one batch. The steps before it preserve every artifact
   identity.
10. The alternative, a selector lane over a pooled arena, is the design ruled on 17 December. It
    stays the better choice in one case, which section 2.7 names.

## 1. What A44 delivers and what it does not

### 1.1 The activity

> **A44. Groups and capacity.** One group mechanism for agents, items and affordances;
> compile-time capacity; `bag` as a group member; agent key within the four v3 bans. Fold in
> the collection variable type (updates #115) and held-item reads and item removal (updates
> #108). Done-check added 16 Dec (#135, review): an instance token carries a selector for its
> group where the author declares the group's identity observed; item traits compile; the
> item-state join is re-measured on a set brain and its encoding decided. [read:
> `planning/release-0.2.1/ACTIVITIES.md:164-165`]

The rulings behind it [read: `docs/architecture/OPEN_QUESTIONS.md:57-58, 104`]:

- q5: "One group mechanism for all three."
- q6: instance capacity is "A maximum fixed at compile".
- q11: an object array is "A member of a group first; ownership as its own group is a later
  template".

### 1.2 Delivered

| # | Deliverable | Section |
| --- | --- | --- |
| 1 | The `groups` family: agent, item and affordance groups declared in one form | 2.1 |
| 2 | One compiled group table that storage, tokens, keys and reports read | 2.2 |
| 3 | Per-group capacity; nothing is created past it | 2.3 |
| 4 | `identity: observed` or `interchangeable` per group, with the twin rule and the transfer table of the selector design | 2.5 |
| 5 | Item traits, declared in `groups.traits` | 2.1 |
| 6 | `bag`: a collection member; reads of what an agent holds; a command that removes an item | 2.4 |
| 7 | The agent key, compiled and tested against the four bans at the type level | 2.6 |
| 8 | The item-state join, measured and decided | 6 |
| 9 | The slot-order channel, settled | 6.5 |
| 10 | A migration tool and the migrated packs | 5 |

### 1.3 Not delivered, and where it goes

| Left out | Goes to | Why |
| --- | --- | --- |
| More than one agent per world: the agent axis in storage, stepping, reward and the 76 `S1` sites | A45 | ACTIVITIES gives A45 "Agent axis inside every world". A44 refuses an agent group with capacity above 1. |
| Presence and "leaves"; location keyed by instance; the `group` argument to `*_over` | A45 | q7, q31, q27 |
| What an agent observes of other agents; vision filtering; which agent holds an item | A46 | q8, q39 |
| Cell capacity, blocking, spawn rules on the group, tie-breaks, the typed self reference (#145) | A46 | q33, q38, q66 |
| An affordance authored as a template; an affordance group with capacity above 1 | A48 | q13 |
| An object array as its own group with an owner reference | later template | q11 |
| One `instance` token type replacing `agent`, `item` and `affordance` | not planned | It would move the transfer hash on every pack for no behaviour (section 4.4). |
| `per_agent: separate` | step A | q54 |

[judgement] The boundary with A45 is the instance axis of agents. A44 makes the agent a declared
group with a capacity and a key; A45 makes that capacity take values above 1. The boundary with
A46 is other observers: A44 decides what a key is, A46 decides who may see what.

### 1.4 The three issues

| Issue | A44 | What remains open |
| --- | --- | --- |
| #135 item identity | **Closes**, when step P3's confirmation is recorded | Nothing |
| #115 collection type | **Updates.** Delivers a typed, bounded collection of instance references as a group member, with capacity, isolation and identity defined | A collection of arbitrary records, and a collection that is its own group (q11's later template) |
| #108 held state and removal | **Updates.** Delivers reads of what an agent holds, a remove command, and a working iteration over held items | The affordance-scoped effect that nothing can name. It needs an affordance instance as an effect target, which belongs with A48's affordance template. |

## 2. The group model

### 2.1 Declaration

A pack gains one required family, `groups`. Every field shown is required; nothing has a default.

```yaml
groups:
  version: "1.0"
  traits:                       # {role: [item group names]}; {} when there are none
    edible: [apple, pear]
  groups:
    - name: villager
      kind: agent
      capacity: 1               # instances per world, fixed at compile
      identity: observed
      members:
        - id: energy
          type: scalar
          bounds: [0.0, 1.0]
          # ...every other variable field as today, without `scope`...
        - id: bag
          type: collection
          holds: [apple, pear, pebble]
          capacity: 2
    - name: apple
      kind: item
      capacity: 4
      identity: observed
      members:
        - id: freshness
          type: scalar
          # ...as today, without `scope` or `item_profile`...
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

The behaviour families keep their content and refer to groups by name:

```yaml
items:
  version: "1.0"
  max_items_in_world: 6         # unchanged: the cap on items lying on the ground
  item_types:
    - id: apple                 # must name a group of kind item
      name: Apple
      exclusive: true
      # ...interactions, duration, cooldown as today; `item_profile` is gone...

variables:
  version: "1.0"
  traits: {}
  declarations:                 # the world's own variables only; `scope` is gone
    - id: day_length
      # ...
```

What the declaration removes, so that each concept keeps one spelling [judgement]:

| Removed | Replaced by |
| --- | --- |
| `scope:` on a variable (`config/variables_config.py:58-86`, `vfs/schema.py:87-98`) | Where the variable is declared: under a group's `members`, or in `variables.declarations` for the world |
| `variables.item_profiles` and `item_profile:` (`variables_config.py:323-362`, `config/items_config.py:116-163`) | The item group's own roster |
| The `environment` family, which holds only the affordance name list (`config/environment_config.py:14-33`) | Groups of kind `affordance` |
| `items.max_items_per_agent` (`items_config.py:196`) | The `bag` member's `capacity` |
| The derived arena `max_items_in_world + max_items_per_agent × agents_per_world` (`universe/dto/token_spec.py:1458-1462`) | The sum of the item groups' capacities |
| The unstated "one agent per world" (`token_spec.py:1442-1449` returns 1 when nothing is declared) | The agent group's `capacity` |

Rules [judgement, except where marked]:

- **`kind`** is `agent`, `item` or `affordance`. It says which engine drives the group: a brain,
  the item manager or the affordance engine. The compiler checks that each `items.item_types` id
  names an item group and the reverse, that each affordance parameter names an affordance group,
  and that exactly one group has kind `agent`.
- **`capacity`** is an integer of at least 1. A44 accepts exactly 1 for kinds `agent` and
  `affordance`, and refuses anything else with a diagnostic that names A45 or A48. q54 rules the
  same treatment for `per_agent: separate` [read: `docs/architecture/CHANGES.md:77, 86`].
- **`identity`** is `observed` or `interchangeable`, the spelling ruled on 17 December
  [read: `docs/design/item-identity-selector.md:377`]. A44 accepts `interchangeable` for kind
  `item` only.
- **`members`** are variable declarations. An item member keeps today's limits: scalar, bool or
  reference, episode lifetime, no expression (`variables_config.py:129-139`).
- **`traits`** names item groups only. A trait that lists an interchangeable group is refused, as
  the selector design specifies. Affordance traits stay in the `affordances` family until A48,
  because that family is declared per level with a pack default (`universe/families.py:502-511`)
  and a pack-scope family cannot hold a per-level value.
- A profile-qualified read such as `meal.servings` becomes group-qualified:
  `lunchbox.servings`. The `item.` and bare agent spellings do not change in A44.

Affordance groups are verbose until A48 gives them a template. That is the cost of declaring them
now. Only two shipped packs declare an affordance-scope variable
[measured: `grep -rl 'scope: affordance' configs` returns 2 files], so the rosters that must be
repeated per affordance are rare.

### 2.2 What a group is at compile time and at run time

**Compile time.** One frozen record per group in a compiled group table:

| Field | Meaning |
| --- | --- |
| `name`, `kind`, `capacity`, `identity` | As declared |
| `members` | The roster, in declaration order |
| `token_type` | `self` and `agent` for an agent group, `item`, or `affordance` |
| `block` | The rows of that token type the group's instances occupy: a start and a length, or the anonymous block |
| `key` | The identity key its instance tokens read (section 2.6) |

Everything that today asks "is this an item?" or "how big is the arena?" reads this table
instead. That is how v3's third ban (no branch on the names `item` or `effect`) is kept while
item rows gain identity.

**Run time.** A group is `capacity` instance rows per world, a presence bit per row, and one value
per member per row. In A44 the three kinds keep the tensors they have:

- The agent group is today's agent arena, one row per world (`vfs/registry.py:191, 391`).
- Item groups are contiguous slices of today's item arena
  (`registry.py:1063-1113`, `[num_worlds × items_per_world, max_profile_vars]`).
- Affordance groups are today's affordance rows.

[judgement] A44 does not introduce a new per-group tensor. Partitioning the existing item arena
gives per-group capacity with the indexing that exists (`environment/vectorized_env.py:1192`),
and A45 rewrites the agent arena anyway. VFS section 9.2 sketches
`[num_worlds, capacity, *payload]` per group [read: `docs/architecture/VFS.md:1007-1008`]; a
slice of one arena is the same layout with shared padding.

### 2.3 Capacity

- The item token type's capacity is the sum of the item groups' capacities. Observed groups come
  first, in declaration order, each with its own block. All interchangeable groups share one
  anonymous block after them, sized by the sum of their capacities.
- A spawn takes a free row of the instance's block. Today it takes the lowest free row of the
  whole arena (`items/manager.py:431`). A spawn into a full group is refused the way a full arena
  is today (`manager.py:427-428`), and the refusal is counted in the run's report.
- In the anonymous block each group also has a count limit equal to its own capacity, so the
  block can never be exhausted by one group.
- `max_items_in_world` keeps its present meaning, the cap on items on the ground
  (`manager.py:410-413`). It is a rule about space, and A46 owns space.
- Nothing allocates at run time. Every tensor is sized from the table at environment
  construction, as now.

For the example in 2.1 the item token type has nine rows:

| Rows | Block | Slot refs | Key |
| --- | --- | --- | --- |
| 0 to 3 | `apple` | `item:apple:0` to `item:apple:3` | (group, `apple`) |
| 4 to 5 | `pear` | `item:pear:0`, `item:pear:1` | (group, `pear`) |
| 6 to 8 | anonymous | `item:0` to `item:2` | (group, anonymous) |

Effect slots are already blocked by scope with refs of this shape, `effect:{scope}:{i}`
(`token_spec.py:1724-1744`).

### 2.4 Membership and `bag`

A member belongs to one group. Its values live in that group's instance rows. Outside its group
it is spelled `group.member`.

`bag` is a member of type `collection`:

- **`holds`** lists the item groups whose instances it may hold. **`capacity`** is its fixed
  length.
- A44 accepts a collection only on the agent group. q11 rules that a collection as its own group
  comes later.
- **Storage** is one row of `capacity` instance references per agent instance, with an empty
  marker. That is today's `InventoryState.slots`, `[batch, max_items_per_agent]` of instance ids
  with -1 for empty (`items/inventory.py`, built at `manager.py:179`). A44 gives that tensor a
  declaration; it does not change it.
- **Isolation.** A reference in a bag must point at an instance of the same world. The registry
  already validates world-local references (`registry.py:706-740`), and the bag uses that check.
- **Identity.** A bag is not an identity and has no key. Its contents are instances of groups.
  No key and no hash payload contains a bag slot number.
- **Actions.** `USE_SLOT_n` and `DROP_SLOT_n` exist for each `n` below the bag's capacity, as
  they do for `max_items_per_agent` today (`items_config.py:204-212`). A pack migrated with the
  same number keeps its action vocabulary.
- **Observation.** The bag publishes no token of its own. A held item already publishes as an
  item token with its `carried` lane and its bag slot in `owner_slot`
  (`environment/token_publishers.py:767-775`, `vectorized_env.py:1185-1196`).

What A44 adds on top, for #115 and #108:

- **Reads**, in agent expressions and in an action's `when`: the number of held items, and the
  number held of one group. Proposed spelling: `count(bag)` and `count(bag, apple)`. The step
  that builds it settles the spelling against the expression function registry.
- **Removal:** one command that removes the item in context. It calls the existing despawn path,
  which frees the row, the bag slot and the respawn timer (`manager.py:522-580`).
- **Iteration:** `for_each: inventory_items` requires an inventory context
  (`effects/executor.py:542-548`), and issue #108 reports that no pipeline populates it. With the
  bag declared, the executor fills the context from it.

Reductions over a bag with `where:` and `empty:` use the `group` argument that A45 adds to
`*_over`. A44 does not pre-empt that.

### 2.5 Identity: observed and interchangeable

The 17 December rulings carry over unchanged in meaning
[read: `docs/design/item-identity-selector.md:372-400`]:

- The key is the item type, which is now the group.
- Under `slot_identity: learned`, each observed group has one learned row, carried between packs
  by key.
- Under `slot_identity: none` on a feedforward set brain, an observed group that no trait
  separates from another is a twin and is refused.
- Trait-membership changes are reported on transfer, for effects too.

What changes is how a row finds its key. The encoder already holds, for every statically bound
type, a buffer that maps each slot to a table row (`agent/networks.py:143-144, 256`). Rows of one
item-profile variable already share a key across owner slots (`networks.py:114-116`,
`token_spec.py:2018-2020`). An item row in an observed block uses the same buffer: every slot of
the block maps to the group's one row. The table has one row per group, whatever the capacity.

The anonymous block has one key of its own and, under `learned`, one row. The selector design
left this to A44 as question 3. [judgement] Give it a row: every block then has a key, the table
builder has no special case, and the row carries between packs as "an item of no declared type".
No measurement I can design separates the two choices, because a zero-initialised row that is
never needed stays near zero.

A brain's view of `interchangeable`:

| Brain | Can it tell two interchangeable groups apart? |
| --- | --- |
| Set brain, any `slot_identity` | Not from the item token. Their rows share a block and a key. It can from exposed member rows, which are keyed by group, as v3 already rules for profiles [read: `docs/architecture/VFS.md:1027-1031`]. |
| `flat_mlp` | Not from the block. It can from the order of rows inside the block unless allocation is randomised (section 6.5). |

### 2.6 The agent key and the four bans

The four bans [read: `docs/design/token-identity-v3.md:235-244`] and how the design meets each:

| Ban | How it is met |
| --- | --- |
| 1. No per-slot embedding for any dynamic type | One table row per group. Every slot of a block maps to it. A test builds a three-instance block and asserts the table has one row and that permuting the instances leaves the pooled output unchanged. |
| 2. No key that contains a slot index | The instance key is (kind `group`, name). A member row's key is (variable, member, element, owner kind `group`, owner name). The slot ref in the layout hash, `item:apple:2`, is a ref and not a key, as `effect:agent:2` is today. |
| 3. No branch on the names `item` or `effect` in `presence_varies` or the table builder | Both read the group table. `identity_keys` today returns nothing for every dynamic type that is not catalog-selected (`token_spec.py:1991-1993`); the new rule is "a slot bound to a group block reads the block's key", with no type name in it. |
| 4. No assumption that an agent-scope variable has one owner | Owner kind is a vocabulary. Today it is `none`, `item_profile`, `affordance` (`token_spec.py:1930`). It becomes `none` and `group`. |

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

A44 compiles this for capacity 1, where the `agent` token type has no rows
(`token_spec.py:1452-1455`). The key functions are tested on a spec built at the type level with
three instances. The plumbing for a declared count already exists and every caller passes `None`
(`token_spec.py:1793, 1808, 1814, 1896`, `vectorized_env.py:874`); A44 passes the agent group's
capacity.

### 2.7 Two designs for the core mechanism

The question is how a token row of an instance tells the brain which group it belongs to.

**Design 1: a block per group** (recommended, as above). Capacity is per group. Rows are
partitioned at compile. Identity is a compiled slot-to-key map.

**Design 2: a pooled arena with a selector lane.** This is the selector design as ruled, extended
to groups. Each token type keeps one pooled arena. Each instance row carries a `context_index`
lane that selects a catalog entry: one per observed group and one shared entry. A group's
capacity is a count limit enforced at spawn.

| | Design 1: blocks | Design 2: lane |
| --- | --- | --- |
| Item rows | Sum of group capacities | The pool size |
| Member rows | Sum of capacity × exposed members, per group | Pool size × exposed members of every group. Today's builder emits one row per owner slot over the whole arena (`token_spec.py:1718-1719`). |
| New lane | None | One on every item row, on every pack if unconditional |
| `layout_hash` on packs without items | Does not move | Moves, with an unconditional lane or the `effect_` key rename |
| `flat_mlp` | Reads the group from the row position | Reads an ordinal (measured weak, 0.254 [read: `docs/design/item-identity-selector.md:280`]) or needs a one-hot |
| Agents and affordances | The same mechanism: affordances are capacity-1 blocks today | A different mechanism. The selector design puts an `agent` selector out of scope (`item-identity-selector.md:31-32`). |
| Set-brain forward pass | `table[key_index[slot]]` | `table[selector]` |
| Build size on items | Larger: allocation, bindings, member rows | Smaller: the site table of the selector design |
| Semantics kept for shipped packs | A pack with several item types keeps "any mix up to N" only by giving each type the full limit, which multiplies its rows (5.3) | Kept |

For a set brain the two forward passes add the same row to the same token, so the recorded
measurements (a learned row per type reaches 0.0004 to 0.0005; traits alias exactly the types
that share them; `docs/design/item-identity-selector.md` section 11) apply to both. [judgement:
this is by construction, not a new run]

**Why Design 1.**

- q5 asks for one mechanism for agents, items and affordances. An affordance token is already a
  static slot with a key by name (`token_spec.py:2009-2010`). An agent instance of a fixed-size
  group is naturally a static slot. Design 2 makes items work like effects and unlike the other
  two. Effects are not groups.
- It removes two of the three questions left to A44. With no lane there is no conditional or
  unconditional lane (question 1) and no one-hot for `flat_mlp` (question 8).
- It moves fewer identities. Nothing forces the layout hash to move on a pack without item
  groups, which is 55 of the 61 (section 4).
- Member rows are fewer whenever groups expose members. With G groups of capacity k, m exposed
  members each and a pool of N: Design 1 publishes G·k·(1+m) rows and Design 2 publishes
  N·(1+G·m). [judgement: arithmetic on the two layouts]

**What Design 1 changes in the record.**

- The done-check says an instance token "carries a selector for its group". Under Design 1 the
  token carries no selector; its row position selects the key at compile. The purpose is met and
  the wording is not. Cost of the change: the selector design's section 2 (one catalog mechanism
  for effects and items) and its tests T2 and T4 are re-targeted, and the conditional-lane ruling
  becomes moot.
- The 17 December ruling keeps the two `effect_`-prefixed hash keys "until A44" and renames them
  in A44's batch. Under Design 1 the effect is the only catalog-selected type, so the names are
  accurate and the rename is dropped. That spares every pack a layout-hash move.

**What would change the recommendation.**

- A pack that needs many observed item groups with no exposed members and only a few instances
  alive at once. Design 2 then publishes far fewer rows (30 groups of 5 in a pool of 20: 20 rows
  against 150). No shipped pack is like this [measured: section 5.1, at most three item types].
  If one is planned, Design 2 is right for it.
- Evidence that a set brain learns or runs materially worse with many absent rows. Not measured;
  section 8 lists it.
- A wish to keep A44 small so the agent axis starts sooner. Design 2 on items is the smaller
  build and is already designed and tested on paper.

Design 2 can be added later for one pool without undoing Design 1, as a declared pooled block
with a lane that exists only where a pack declares one. [judgement]

### 2.8 Two designs for the declaration

**Declaration A: a `groups` family now** (recommended, section 2.1).

**Declaration B: keep today's families and lower them.** `scope: agent`, `item_profiles`,
`environment.affordances` and `max_items_per_agent` stay. The compiler builds the group table
from them. New required fields (`capacity` and `identity` on an item type, `traits` on `items`)
are added where the selector design put them.

| | A: `groups` family | B: lower the old families |
| --- | --- | --- |
| Packs rewritten | All 61 | The 6 with item types, plus one header field on the rest |
| `variables_hash`, resume gate | Move on every pack | Move on item packs only |
| Agent group | Declared, named, with a capacity | Implicit and unnamed, capacity 1 by omission |
| When the agent is declared | Now | In A45, which then rewrites all 61 packs again |
| Spellings of "belongs to" | One | Three (`scope`, `item_profile`, registry list) |

[judgement] A is recommended. The 13 December ruling asks for one schema move so packs and
checkpoints break once [read: `docs/architecture/OPEN_QUESTIONS.md:204-207`], and B guarantees a
second move in A45. B also leaves the one-agent-per-world default unstated, which the standing
rule against hidden defaults forbids once a declaration exists that could state it. B is the
right choice only if the owner wants A44's batch to touch as few packs as possible and accepts a
second batch.

### 2.9 Counter-evidence I looked for

For each main choice, the fact that would weaken it, and what I found.

| Choice | Looked for | Found |
| --- | --- | --- |
| Blocks instead of a lane | A shipped pack that needs a mix of types up to a shared limit | `configs/test/items_smoke` has three types in an arena of 13. It is a `flat_mlp` test pack. Section 5.3 handles it. No other pack has more than one type. [measured] |
| Blocks instead of a lane | A ruling that requires a pooled arena | None. q6 says "a maximum fixed at compile". The done-check says "selector"; see 2.7. |
| Blocks instead of a lane | The item token row is not the arena slot, which would break a static map | It is the arena slot: `rows[:, slots, :] = payload` with `slots` from `vfs_index - world × per_world` (`token_publishers.py:748, 777`, `vectorized_env.py:1192`). [read] |
| Group = item type, with its own roster | A shipped pack where two types share a profile | None of the six item packs does. [measured: section 5.1] The experiment builder `scripts/item_identity_135/packlib.py` does, in its `shared` mode. |
| `kind` on the group | A ruling that the kind must be inferred | VFS section 9.2 says an agent kind is "a group that AGENTS binds to a brain". That is a proposal marked "not decided" (`docs/architecture/VFS.md:978`). The engine has three drivers today, and `kind` names which. A48 may remove it. |
| Affordances declared as groups now | q13 puts the affordance template in A48 | True. A44 declares the group (name, capacity 1, members) and leaves every affordance parameter where it is. The alternative, leaving `scope: affordance` in place until A48, keeps a second spelling for two packs' sake. |
| The agent group named in A44 | Nothing reads its name at capacity 1 | True for observation: the name first reaches a key in A45. It is read by the kind checks, the group table and the member spelling now. |
| A `groups` family | `"group"` is a reserved token type name (`token_spec.py:134`) | A family name is not a token type name, so nothing collides. What the reserved token type is meant to be I could not determine from the source. |
| Bag as a member | The bag's capacity shapes the action vocabulary (`items_config.py:204-212`) | True. It stays a compile-time number, so the vocabulary stays fixed. |
| Encoder-side join | It might bind only because the toy has one member | The toy has two profiles with one member each. A roster of several members is not measured (section 6.3). |

## 3. Current state map

Sites that assume an item type, a fixed slot layout or one agent, and what each needs. "Table"
means "read the compiled group table".

### 3.1 Declaration and compile

| Site | Assumes | Needs |
| --- | --- | --- |
| `config/variables_config.py:58-86` | A variable has a `scope` and maybe an `item_profile` | Membership by position in `groups` |
| `config/variables_config.py:129-139` | Item-scope limits keyed on scope | The same limits keyed on the group's kind |
| `config/variables_config.py:323-362` | `item_profiles` list | Deleted |
| `vfs/schema.py:87-98` | `VariableScope` is global, agent, item, affordance | Stays as the internal kind tag in A44; lowered from the group |
| `config/items_config.py:116-163` | An item type names a profile | Names a group by its `id` |
| `config/items_config.py:196-246` | `max_items_per_agent`; arena validator; slot action names | The bag's capacity; arena from the table |
| `config/environment_config.py:14-33` | The affordance registry is a name list | Deleted; groups of kind `affordance` |
| `universe/families.py:313-319, 387` | Items carry no traits | Item traits from `groups.traits` |
| `universe/families.py:433-578` | Families `environment`, `variables`, `items` as today | A `groups` family; `environment` removed; `items` header loses one field |
| `effects/programs.py:18-38` | `CompiledItemType` carries a profile | Carries its group |
| `vfs/namespace.py:403-428, 551` | Qualified reads by profile | By group |

### 3.2 Token spec, keys and hashes

| Site | Assumes | Needs |
| --- | --- | --- |
| `token_spec.py:1442-1455` | One agent per world unless told | The agent group's capacity |
| `token_spec.py:1458-1462` | Arena is a formula of two caps | Sum of item group capacities, from the table |
| `token_spec.py:1465-1514, 1736-1737` | Effect capacity denominators use the same formula | The same table value |
| `token_spec.py:1557-1637` | Exposed item variables listed per profile | Per group |
| `token_spec.py:1654-1721` | One member row per owner slot over the whole arena (`:1718-1719`) | One per slot of the group's block; the whole anonymous block for an interchangeable group |
| `token_spec.py:1766-1838` | Item refs `item:{index}` (`:1795-1797`); callers pass `None` for the agent count | Block refs; the declared count |
| `token_spec.py:1864-1924` | Item contexts are one rank context per slot | Unchanged |
| `token_spec.py:1929-1930` | Identity kinds and owner kinds have no `group` | Kind `group`; owner kinds `none` and `group` |
| `token_spec.py:1976-1995` | A dynamic type that is not catalog-selected has no keys | A slot bound to a block reads the block's key |
| `token_spec.py:2005-2027` | Owner by `item_profile` or `affordance` | Owner by group |
| `token_spec.py:2030-2067` | Tables for static types and catalog types only | Also any type with a keyed block |
| `universe/compilers/observation.py:82-106` | Presence rule by type | Unchanged in effect; reads the table |
| `universe/compilers/observation.py:129-172` | The twin rule has no item-type case | Observed groups as in the selector design's section 5 |
| `universe/compilers/observation.py:209-222` | An unknown identity falls through to `effect` | An explicit group case; the fall-through becomes an error |
| `universe/token_hashes.py:69-86` | Layout hash lists slot refs per type | Unchanged code; the refs change for observed blocks |
| `universe/token_hashes.py:82, 108` | Two `effect_`-prefixed keys | Kept under Design 1 |

### 3.3 Network

| Site | Assumes | Needs |
| --- | --- | --- |
| `agent/networks.py:126-144` | A slot-to-key buffer for static types only | Also for a dynamic type with keyed blocks |
| `agent/networks.py:153-169` | Trait membership per key for static and catalog types | Also per block key, for item traits |
| `agent/networks.py:198-222, 233-268` | A row's identity is its own slot's | Plus the encoder-side join for item member rows (section 6) |
| `agent/networks.py:390-401` | `flat_mlp` reads the raw compact observation | Unchanged |

### 3.4 Run time

| Site | Assumes | Needs |
| --- | --- | --- |
| `items/manager.py:179` | The inventory is built from `max_items_per_agent` | From the bag member |
| `items/manager.py:221` | Free rows are one set per world | One set per block per world |
| `items/manager.py:389-472` | Lowest free row of the arena (`:431`); type stored on the instance | A free row of the group's block; per-group count limit |
| `items/manager.py:522-580` | Despawn returns the row to the world's set (`:555`) | To its block's set |
| `items/manager.py:231-234` | The world of an agent is the agent's index | A45 |
| `items/inventory.py` | An undeclared tensor | The bag's storage, unchanged in shape |
| `vfs/registry.py:191, 391` | `num_worlds = num_agents` | A45 |
| `vfs/registry.py:198-199, 261, 1063-1113` | One item arena with a profile index per row | A group index per row; blocks from the table |
| `environment/token_publishers.py:655-700` | The agent publisher is built and has no rows | Unchanged until A45 |
| `environment/token_publishers.py:703-777` | Slot keys over the arena | Unchanged: the row is still the arena slot |
| `environment/vectorized_env.py:874` | Passes `None` for the agent count | The declared capacity |
| `environment/vectorized_env.py:1152-1225` | One world per agent (`:1180`) | A45; A44 changes nothing here |
| `effects/executor.py:542-548` | `for_each: inventory_items` needs an inventory context that issue #108 reports is never populated | Filled from the bag |

The 76 `S1` comments in 32 files [measured: `grep -r 'S1' src/townlet`; ACTIVITIES says 77] mark
the one-agent assumption. A44 touches none of them except the three callers that pass `None`.

## 4. Schema, hash, format and transfer impact

### 4.1 What moves under the recommendation

| Identity | Moves? | For which packs | Needed or avoidable |
| --- | --- | --- | --- |
| Declaration schema 4.0.0 | Yes, to 5.0.0 | All | Needed: a new required family, a deleted family, deleted fields |
| Compiled schema 1.94 | Yes, to 1.95 | All | Needed: the group table is stored |
| Checkpoint format 36 | Yes, to 37 | All | Needed [judgement]: the stamped family set changes, and the join changes a set brain's forward pass without changing its parameters (4.3) |
| `groups` family hash | New | All | Needed |
| `variables_hash` | Yes | Every pack that declares an agent, item or affordance variable [measured: 67 files declare `scope: agent`] | Needed with declaration A; avoidable only with declaration B |
| `environment` family hash | Removed | All | Needed with declaration A |
| `items_hash` | Yes | The 6 packs with an arena. A pack with no arena projects no identity (`families.py:466-475`). | Needed |
| `affordances_hash` | No | | |
| `resume_gate_hash` | Yes | All | Follows from the family hashes |
| `layout_hash`, `observation_schema_hash`, `vfs_hash` | Only where rows or refs change | A pack with an observed item group; a pack that exposes an item member (the ref `meal.servings[0]` becomes `lunchbox.servings[0]`); `items_smoke` (5.3). At most the 6 item packs. | The ref re-spelling is needed because the group is the item type |
| `token_type_schema_hash` | No | | Token transfer survives |
| `ENCODING_VERSION` `token-2.1` | No | | The join is in the encoder, not the payload |
| Transport `compact-1` | No | | |
| `brain_hash` | No | | The brain declaration does not change |
| The two `effect_` hash keys | Not renamed | | Avoided (2.7) |
| Identity key vocabulary | Yes | Packs with affordances or item members under `learned` | Needed for one spelling: kind `group` replaces kind `affordance`; owner kind `group` replaces `item_profile` and `affordance`. Learned rows under the old keys do not carry. |
| Traces | Only item packs, from step B4 | The 6 item packs | Needed if the slot-order channel is closed by randomised allocation (6.5) |

### 4.2 The same table under Design 2

The lane would be unconditional, because the batch moves the resume gate on every pack anyway and
the ruling says a conditional lane "spares nothing and costs a second selector rule" in that case
[read: `docs/design/item-identity-selector.md:395-397`]. The two `effect_` keys would be renamed. So
`layout_hash`, `observation_schema_hash` and `vfs_hash` would move on all 61 packs. The roster is
exact: a zero-capacity type still lists its lanes (`token_hashes.py:76-85`). Everything else in
4.1 is the same.

### 4.3 Transfer

- Token transfer between packs is gated by `token_type_schema_hash`, which holds the encoding
  version and the payload features and no capacity (`token_hashes.py:51-61`). It does not move.
- A checkpoint written before the batch cannot be resumed after it: the format number refuses it.
- [judgement] The join changes what a set brain computes from the same parameters when a pack
  exposes item members. In the variant that adds no parameters, an old state dict would load and
  behave differently. The format bump is what stops that. What stamps a change in a network's
  forward pass that the brain declaration does not show, other than the checkpoint format, I
  could not determine from what I read.
- The transfer report gains the rows the selector design lists (observed to interchangeable,
  group added or removed, trait membership changed).

### 4.4 Not moved on purpose

One `instance` token type for all groups would be the most uniform result. It would change the
type roster and the payload schema, so `token_type_schema_hash` and the encoding version would
move on every pack and all token transfer would stop, with no behaviour gained. A48 decides the
affordance token's future. A44 leaves the three token types alone and does not block the merge.
[judgement]

### 4.5 One batch

Everything in 4.1 lands together, once. The batch is built as four PRs against one integration
branch and merged to the release line as a unit (section 7):

- the `groups` declaration, the deleted spellings, the migration tool and the migrated packs;
- `identity`, item traits, the key vocabulary and the twin rule;
- the encoder-side join;
- the allocation rule that closes the slot-order channel.

The versions bump once, in the first PR of the batch: declaration 5.0.0, compiled 1.95,
checkpoint 37. Packs and checkpoints break once. The steps before the batch and after it move no
identity.

## 5. Migration

### 5.1 The packs

[measured: a scan of every YAML file under `configs/` by top-level family key, and the compiler
CLI census in `planning/release-0.2.1/WORKPLAN.md:180`]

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
   `interchangeable`, capacity `max_items_in_world + max_items_per_agent`. Members are the
   variables of the type's profile. Refuse a profile used by two types and say that the author
   must give each type its own roster. Report and drop a profile that no type uses.
4. **Affordance groups.** One per name in `environment.affordances`, kind `affordance`, capacity
   1, identity `observed`. Members are the `scope: affordance` declarations.
5. **Variables.** Remove what moved. Remove `scope` from what is left. Remove `item_profiles`.
6. **Items.** Remove `item_profile` and `max_items_per_agent`.
7. **Expressions.** Rewrite each profile-qualified read to the group. The 0.2.1 tool already
   rewrites expressions (`scripts/migration_0_2_1/expressions.py`).
8. **Environment.** Remove the family, and its file if nothing else is in it.
9. **Traits.** Add `traits: {}` to `groups`.

It then checks its own work. For every valid pack it compiles the source at the pre-batch commit
and the result at the batch, and compares the observation tensors of a seeded rollout. For every
pack outside the list in 5.3 they must be bit-equal. For each negative fixture it checks that the
compile still fails with the same diagnostic code.

### 5.3 Where behaviour cannot be kept exactly

- **Single-type item packs** (five of six). One interchangeable group whose capacity is the old
  arena size gives the same rows, the same slots and the same layout. Only the spelling of an
  exposed member's ref changes.
- **`items_smoke`.** Three types share an arena of 13 in any mix. The tool gives each group
  capacity 13, which keeps "any mix" and makes the anonymous block 39 rows. Its layout hash
  moves. The pack's owner can then lower the capacities. The tool reports this instead of
  guessing a split.
- **Test builders and experiment scripts** that write packs: `tests/test_townlet/builders.py` and
  `scripts/item_identity_135/packlib.py`. They are updated by hand in the batch. `packlib`'s
  `shared` mode becomes two groups with equal rosters. The recorded results under
  `scripts/item_identity_135/results/` stay as records of the pre-batch tree, and the README
  there says which commit reproduces them.

## 6. The #135 done-check inside A44

### 6.1 Where each part sits

| Done-check part | Where it is built | Where it is confirmed |
| --- | --- | --- |
| An instance token is told apart by group where identity is observed | S3 (keys and encoder, no shipped pack reaches it), B2 (declared and consumed) | P3 |
| Item traits compile | B2 | B2's tests |
| The join is re-measured on a set brain and its encoding decided | Pre-measured here (6.2); M1 on real rollouts; built in B3 | P3 |

### 6.2 Pre-measurement run for this plan

[measured: `scripts/a44_encoder_join/encoder_join_train.py`, output in
`scripts/a44_encoder_join/results/encoder_join.txt`; CPU, one thread per job]

The task is the review's item-state task, unchanged: real reset observations of 6,000 compiled
worlds, each item's exposed value drawn per instance, and a target equal to the sum over items of
value times a function of position. Training is supervised regression, 3,000 steps, seeds 0 to 4.
The number is held-out error relative to predicting the mean; a reader with every value and
position but no binding scores 0.1205.

The one change is inside the network, outside the tree. Each present item-member row adds a
projection of its payload, and its variable's learned row, to the row of the item in its owner
slot, at the point where the encoder injects a learned identity. The gather is static: the
compiled layout says which member rows belong to which item slot. Nothing is added to any
payload. The member rows stay in the pool.

| Arm | `interaction_mlp` + mean | linear + attention |
| --- | ---: | ---: |
| Today's join (recorded) | 0.130 | 0.1217 |
| Encoder join, its own projection | 0.0015 | 0.0012 |
| Encoder join, the member encoder's first layer (no new parameters) | 0.0006 | 0.0013 |
| The value on the item's own row (control, re-run here) | 0.0004 | not run |

Slots never occupied in training:

| Arm | `interaction_mlp` + mean | linear + attention |
| --- | ---: | ---: |
| Today's join (recorded) | 1.96 | 0.570 |
| Best re-encoded coordinate (recorded) | 1.03 | 1.24 |
| Encoder join, its own projection | 0.086 | 0.179 |
| Encoder join, no new parameters | 0.101 | 0.195 |
| The value on the item's own row | 0.052 | not run |

The recorded rows are from `scripts/item_identity_135/results/state.txt`. The control reproduces
its recorded row to every digit shown (0.0004 ± 0.0001, unseen slots 0.052 ± 0.058), and the two
reference lines match (0.1205, 0.4134), so the regenerated data is the recorded data.

To reproduce, generate and merge the data as the "Reproduce" block of
`scripts/item_identity_135/README.md` describes, into a directory `$E` outside the checkout. Only
`$E/data_identical.pt` is read. Then:

```sh
for s in 0 1 2 3 4; do
  uv run python scripts/item_identity_135/state_train.py --out "$E" --runs control --arm on_row \
    --brain imlp --join identity --seed $s --steps 3000 --lr 2e-3 --schedule linear --n-train 5000
  for v in own shared; do for b in imlp attn; do
    uv run python scripts/a44_encoder_join/encoder_join_train.py --out "$E" --runs encoder_join \
      --variant $v --brain $b --seed $s --steps 3000 --lr 2e-3 --schedule linear --n-train 5000
  done; done
done
uv run python scripts/item_identity_135/ext_report.py --runs "$E/control" "$E/encoder_join"
```

For this run only the `identical` shards were generated (12 shards of 500 worlds, `--nverify
400`), and they were merged by the concatenation `binding_verify.py` uses, in file-name order.
The 25 jobs took about 36 CPU-minutes in their training loops.

What it shows:

- The encoder-side join binds item state to its item on both set brains: 80 to 200 times below
  the no-binding line. Re-dealing the values among the items moves the output to the new target
  (0.0006 to 0.0015) and away from the old one (0.25).
- It is the best recorded join on unseen slots. It is about two times worse there than the
  value on the item's own row. It is three times better than today's coordinate on the attention
  brain, and 6 to 20 times better than every other recorded arm.
- The variant with no new parameters is as good as the one with its own projection.

What it does not show:

- It is a supervised toy on reset observations. Values that change during an episode, two
  instances of one group with different values in a real environment, and a roster of several
  members are not covered.
- A linear row encoder under mean pooling was not run. The join is additive there and cannot
  bind; that brain is already stamped `sums_only`.
- Five seeds, one budget. The unseen-slot numbers have wide spread (for example 0.031 to 0.129).

### 6.3 The three questions left to A44

**Question 1, conditional or unconditional lane.** No measurement. Under Design 1 there is no
lane. Under Design 2 the hash table in 4.2 decides it: unconditional.

**Question 8, a one-hot for `flat_mlp`.** Under Design 1 the brain reads the group from the row's
position, and the review measured that `flat_mlp` learns a marker by absolute row position
(0.001; `docs/design/item-identity-review.md:115, 127`). Confirmation in P3: the four-type task
of `types_train.py` on packs built from the tree after B2, with four observed groups, `flat_mlp`,
seeds 0 to 4, 3,000 steps. *Decides:* error at or below 0.01 on every seed means no one-hot and
the question is closed. Above that, the one-hot is measured as the selector design proposed.

**Question 3, a learned row for the shared entry.** A design choice (2.5). No run separates the
options.

**The join.** M1, started with S1 and finished before B3:

- *Question:* does the encoder-side join bind item state in real rollouts, where values change
  and instances of one group differ?
- *What to run:* supervised regression on observations collected from seeded random-policy
  rollouts of two packs built for the purpose: one group with one decaying member, and one group
  with three members. The target is the review's (value times a function of position, summed
  over items), computed from the environment's state, not from the observation. Arms: today's
  join; the encoder join without new parameters. Brains: `interaction_mlp` + mean and linear +
  attention. Seeds 0 to 4. The encoder is the tree's, subclassed outside the tree as in 6.2.
- *Decides:* build the join in B3 if, on both brains, the join arm is at or below one tenth of
  the no-binding reference and the today's-join arm is not. If the three-member pack fails where
  the one-member pack passes, the join needs the member's key in the projection and B3 is
  redesigned before it is built. If both fail, B3 is dropped, the encoding question reopens, and
  the batch lands without a join change.
- *Cost:* about 40 jobs of one to three CPU-minutes, plus rollout collection. CPU is enough.

### 6.4 Does any of this need training?

No reinforcement-learning run is needed to decide anything in A44. Every question above is "can
the brain read this from the observation", and supervised regression on real observations answers
that.

One training comparison would be informative without deciding the encoding: whether the join
changes what an agent learns on a level whose reward depends on per-item state. If the owner
wants it, it is declared in advance as: one such level; two cohorts (join on, join off) of three
seeds each; mean evaluation return at a fixed step budget; the join "matters" if the cohorts'
ranges do not overlap. It can run beside the build on whatever hardware is free, and nothing
waits for it.

### 6.5 The slot-order channel

Review decision 5 leaves it to A44 (`docs/design/item-identity-review.md:334, 349`). Inside a
block, a spawn takes the lowest free row (`manager.py:431`), so row order records spawn order.
The review measured that a brain can read a type from that order when one type's rule always
spawns first.

[judgement] Close it: a spawn takes a free row of its block chosen from a seeded stream per
world, keyed as the item streams are (`manager.py:213`) with its own label. This makes
`interchangeable` true for `flat_mlp` in distribution, and costs one stream. It changes the
observations of every item pack and no world dynamics. The alternative is to document the
channel and report it. This is step B4, the last PR of the batch, so it can be dropped without
touching the rest.

## 7. Staging

### 7.1 The gate for every step

Each step is one PR and passes all of:

- `uv run ruff check .`
- `uv run black --check src tests scripts`
- `uv run mypy src/townlet`
- the no-defaults lint at its ceiling of 262 (`scripts/no_defaults_lint.py`); the ceiling does
  not rise
- compiler CLI validation of all 61 packs: 58 valid covering 83 levels, 3 negative fixtures
  failing as expected (`scripts/validate_compiler_cli.py`)
- the full test suite on CPU
- the seven process-isolated parent-custody cases, each in a fresh process
  (`tests/test_townlet/regressions/bac/`)
- `git diff --check`

Each PR updates the documents it makes untrue, in the same PR.

### 7.2 Steps

"Preserves" means every stamped hash, version and golden trace of every shipped pack is
unchanged, and a test asserts it by compiling all 61 packs before and after.

| Step | What | Identity |
| --- | --- | --- |
| S1 | The group table, derived in memory from today's declarations and not yet stored in the compiled artifact. The capacity, binding, member-row and presence functions read it. | Preserves |
| S2 | Block-aware allocation and free-row sets in the item manager and registry. One block per pack today, so nothing changes. | Preserves |
| S3 | Group keys in the key functions and the encoder: kind `group`, the block-to-key buffer, the twin rule's group case, the trait buffer per block. Additive. | Preserves |
| S4 | The collection storage type under `InventoryState`, built from `max_items_per_agent`. | Preserves |
| M1 | The join measurement of 6.3, in `scripts/`. | Preserves |
| B1 | The `groups` family, its loader and lowering; deleted spellings; migration tool; migrated packs; version bumps. | **Moves** (batch) |
| B2 | `identity` and `groups.traits` consumed; observed blocks; key vocabulary switched to `group`; transfer report rows. | **Moves** (batch) |
| B3 | The encoder-side join for `token_set` brains, if M1 says so. | **Moves** (batch) |
| B4 | Seeded free-row choice within a block. | **Moves** (batch) |
| P1 | Bag reads, the remove command, `for_each` over the bag. | Preserves |
| P2 | Architecture documents: VFS section 9, AGENTS, token identity v3 section 2.4, the selector design's status, the field reference, the changelog. | Preserves |
| P3 | Confirmation runs of 6.3 on the built tree; results recorded; #135 closed. | Preserves |

### 7.3 Tests, and the mutant each must kill

| Step | Test | Mutant |
| --- | --- | --- |
| S1 | All 61 packs: every stamped hash equal before and after | Any consumer reading a different capacity or ref |
| S1 | Table from a two-group fixture: blocks are contiguous, ordered, and sum to the type's capacity | Offset off by one; blocks overlapping |
| S1 | `presence_varies` and the table builder contain no comparison with `"item"` or `"effect"` (source check, as v3's third ban) | A name branch added back |
| S2 | Two blocks: a spawn into a full block is refused while the other has free rows | Allocation from the world's lowest free row |
| S2 | Despawn then spawn of another group does not reuse the freed row | Row returned to the wrong block |
| S2 | Checkpoint round trip mid-episode, then identical continuation | Free-row sets not restored per block |
| S2 | Two worlds, different spawn histories: no row index of one appears in the other | A block offset computed without the world base |
| S3 | Three-instance block: the table has one row | A table sized by capacity (ban 1) |
| S3 | No key's fields contain a slot index, over every shipped pack and the fixtures | A key built from the slot ref (ban 2) |
| S3 | Two observed blocks, random table: exchanging two present instances across blocks moves the pooled output; with a zero table it does not | Gather by a wrong buffer; identity read from `item_slot` |
| S3 | Permuting instances inside one block leaves the pooled output equal | A per-slot row |
| S3 | Agent group at capacity 3, type level: another instance's member row has owner kind `group`; the observer's own has `none` | One owner assumed (ban 4) |
| S3 | An identity of unknown type raises | The fall-through to `effect` at `observation.py:209-222` |
| S4 | Add, remove and full behaviour equal to today's inventory on recorded sequences | First-empty slot rule changed |
| B1 | Migration: observation tensors bit-equal for every pack outside 5.3, over a seeded rollout | A member moved out of order; a capacity mis-derived |
| B1 | Each removed spelling is refused with a message that names its replacement | A silent accept of `scope:` |
| B1 | An agent group with capacity 2 is refused and the message names A45 | Capacity ignored |
| B1 | Each negative fixture fails with its original diagnostic code | A fixture that now fails for the migration's reason |
| B1 | A checkpoint of format 36 is refused | Format not bumped |
| B2 | The twin table of the selector design's section 5, against compile outcomes | The anonymous block left out of the twins; traits ignored |
| B2 | Two interchangeable groups give bit-identical item rows, on the ground and held | A block per interchangeable group |
| B2 | A trait that lists an interchangeable group is refused | Membership taken from the declaration, not the published key |
| B2 | Transfer table: each row of the selector design's section 6, including a trait-membership change being reported | A silent carry |
| B2 | Hidden and absent rows are all zero and equal the world without that item | Identity added after the visibility mask |
| B3 | Re-dealing member values among present items changes the pooled output; with the join removed it changes only through the member rows | Join gathered by the wrong owner slot |
| B3 | An absent item, or an absent member row, contributes exactly zero | Bias leaking through a missing presence mask |
| B3 | A pack with no exposed item member has the same forward pass as before B3 | Join applied unconditionally |
| B4 | Same seed gives the same slots; the stream's draws do not shift any other stream (compare every other draw with and without item spawns) | The choice drawn from a shared generator |
| B4 | Resume mid-episode reproduces the continuation | Stream position not restored |
| P1 | `count(bag)` follows pick-up, drop and removal; a `when` on it masks the action | A stale count read before the tick's writes |
| P1 | Removal frees the row, the bag slot and the respawn timer | A leak of any of the three |

### 7.4 Order and parallel work

- S1 first. Everything reads the table.
- Then S2, S3 and S4 in parallel. They touch the item manager and registry, the token spec and
  network, and the inventory.
- M1 runs from the start, beside everything. It needs only the current tree.
- B1 after S1 to S4. Then B2. Then B3, which edits the same encoder code as B2. B4 is
  independent of B2 and B3 and can be built beside them.
- The batch merges once, after B1 to B4 pass the gate together on the integration branch.
- P1 and P2 after the batch, in parallel. P3 last.

## 8. Risks and unknowns

**Determinism and replay.**

- Allocation changes which row an item takes. Rows feed the `item_slot` lane and the member rows,
  so a wrong block base shows up as an observation difference and not as a crash. S2's
  bit-equality test on all packs is the guard.
- B4 adds a stream. If it shared a generator with placement or schedule draws, every item pack's
  dynamics would shift. The test in 7.3 compares every other draw.
- Free-row sets are part of resumable state (`manager.py:106-111`). Per-block sets must round
  trip. Whether a refused effect cascade restores them correctly today depends on the comment at
  `manager.py:429-430`; the new sets must keep that property.
- The initial batch spawns in appearance-rule order. Under blocks, rule order no longer decides
  which rows a group takes, only the order inside its block.

**World isolation.** Block offsets are per world. A bag reference must stay world-local. Both are
tested in S2 and S4, and neither can be fully exercised until A45 puts two agents in one world.

**Scale.** Design 1's row count grows with the sum of capacities. A set brain encodes absent rows
and masks them. Whether many absent rows slow learning or only cost compute is not measured.

**Scope.** B1 rewrites every pack and every test builder in one PR. It is mechanical, and the
migration check makes it verifiable, but it will conflict with any other open PR that touches a
pack.

**What I could not determine from the repository.**

- What the reserved token type name `group` (`token_spec.py:134`) is intended for.
- Whether anything other than the checkpoint format stamps a change in a network's forward pass.
- Whether any consumer outside the tree reads `environment.affordances`.
- How A45 will index agent instances inside a world. The key design does not depend on it; the
  storage choice in 2.2 might.
- Whether the join holds for a roster of several members or for values that change in an
  episode. M1 answers this.

**To verify on CUDA later.** None of this has been run there.

- Every test in 7.3 that compares tensors bit for bit.
- The item publisher normalises slots once "exactly as the compiler does", because a division on
  CUDA can round differently (`token_publishers.py:736-740`). The encoder-side join gathers by
  integer index and does not depend on that equality; this should be confirmed on the device.
- The encoder join's indexed add, for determinism under the settings the suite uses.
- The B4 stream on a CUDA generator, if the item streams are device generators.
- Throughput with a larger item token count.

## 9. Questions for the owner

### 9.1 Decided by a standing rule

| Question | Rule | Outcome |
| --- | --- | --- |
| Rename the two `effect_` hash keys? | Preserve artifact identity where behaviour has not changed | No, under Design 1. Yes, under Design 2 (as ruled 17 December). |
| A conditional lane? | The 17 December ruling's own condition | Moot under Design 1. Unconditional under Design 2. |
| Keep `scope`, `item_profile` or `environment.affordances` as accepted old spellings? | One spelling per concept; no compatibility shims | No. Each is refused with a message naming its replacement. |
| May the agent group's capacity be left out? | No hidden defaults | No. It is required, and it replaces the unstated 1. |
| An agent group with capacity above 1 in A44? | q54's precedent: refuse what is not built, by name | Refused, naming A45. |
| An observed group with no trait under `slot_identity: none`? | Ruled 17 December | Refused. |

### 9.2 The owner's call

Only what blocks step B1 or is expensive to reverse.

1. **Blocks or a selector lane (2.7).** Blocks change the done-check's wording and set aside the
   lane ruled on 17 December. Recommended: blocks. This decides S2, S3 and what B2 builds, and it
   is the costliest thing here to reverse after packs are migrated.
2. **Declare all three kinds as groups now, in one batch that rewrites every pack (2.8)?** The
   alternative touches six packs now and all 61 again in A45. Recommended: now.
3. **Per-group capacity replaces the shared item arena.** A pack that wants any mix of types up
   to a shared limit gives each type the full limit. Its behaviour is kept, because the ground
   cap and the bag still bound the total, and its item rows multiply by the number of types.
   Recommended: accept. It follows from question 1.

### 9.3 Can wait

| Question | Recommendation | Needed by |
| --- | --- | --- |
| Close the slot-order channel by seeded allocation, or document it? | Close it | B4 |
| A learned row for the anonymous block? | Yes | B2 |
| The join variant: its own projection or none? | None; no new parameters | B3, after M1 |
| The spelling of the bag reads | `count(bag)`, `count(bag, <group>)` | P1 |
| Where affordance traits live | Stay in `affordances` until A48 | A48 |
| Whether `kind` survives templates | Leave to A48 | A48 |
| Whether `max_items_in_world` becomes a rule about space | Leave to A46 | A46 |
| The optional training comparison of 6.4 | Not needed; run it only if the owner wants the evidence | Any time |
