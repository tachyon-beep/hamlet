# Items Configuration

Use an item when a world can create or remove individual objects. Give
each type a [group](groups.md) for its state and capacity. Give it programs
in `items`, then choose which actions can run those programs. A level can
add [appearance rules](#items-appearance-schema) for initial placement and
respawning. You can make an inventory, a watchlist or a queue entirely in
YAML.

## File Structure

### 1. Items Catalog (Experiment-Level)

Start with the runnable [items_smoke](../../configs/test/items_smoke/)
pack. These excerpts from [groups.yaml](../../configs/test/items_smoke/groups.yaml)
and [items.yaml](../../configs/test/items_smoke/items.yaml) show how its
agent collects an apple. The agent's `members` list contains this entry.

```yaml
- {id: bag, type: collection, holds: [apple, medkit, coin], capacity: 3}
```

The shared catalog below shows just the apple and the first three actions.
The complete file also has programs for medkits and coins and actions for
slots 1 and 2. Keep one behaviour per item group, even for groups with
`members: []`.

```yaml
items:
  version: "1.0"
  arena_capacity: 13
  max_items_in_world: 10
  projection: bag
  actions:
    - name: GET
      description: null
      source: {type: ground, at: here}
      where: "count(bag) < capacity(bag) and not contains(bag, item)"
      run: take
    - name: USE_SLOT_0
      description: null
      source: {type: collection, path: bag, slot: 0}
      where: "true"
      run: use
    - name: DROP_SLOT_0
      description: null
      source: {type: collection, path: bag, slot: 0}
      where: "true"
      run: release
  item_types:
    - id: apple
      name: Apple
      icon: "🍎"
      description: Restores energy when used
      duration: null
      cooldown: null
      programs:
        take:
          - {insert: item, into: bag, slot: null}
          - {attach: item, to: target}
        use:
          - {modify: energy, value: "energy + 0.3"}
        release:
          - {discard: item, from: bag}
          - {place: item, position: target}
```

With an empty bag and one apple at the agent's position, `GET` selects
that apple. Its `take` program fills slot 0 and makes the apple follow the
agent. `USE_SLOT_0` restores energy. The apple remains in the bag, so the
agent can use it again. `DROP_SLOT_0` clears the reference and puts that
same apple on the ground at the agent's current position.

All three names and their effects come from the pack. Rename `GET` to
`GATHER` in the action list and any level filters that mention it. The
apple's `take` program needs no change.

#### Three capacity checks

| Setting | Range | What it limits in each world |
| --- | --- | --- |
| `items.max_items_in_world` | 0 or more, at most `arena_capacity` | A spawn needs a free ground place. |
| `items.arena_capacity` | 0 or more | Live instances across all item groups. Each gets one arena row and one [compiled slot](declarations.md#resource-estimates). |
| `capacity` on an item group | 1 through the arena size | Live instances in that group, including attached and unplaced ones. |

The group limits may sum to more than the arena size. Each group draws
from the same pool. A [collection's capacity](groups.md#declare-a-collection)
counts references. An apple consumes one arena row whether it appears in
no collections or several.

For example, taking an apple in `items_smoke` frees a ground place when
`attach` runs. With an apple group limit of two, two live apples still
block the next apple spawn. A ground limit of zero prevents spawning.
`place` moves an existing instance and can put it back on the ground even
when new spawns would be blocked.

A spawn checks the group limit, ground space, cooldown and free rows.
A refusal creates nothing. The step's `info["item_group_capacity_refusals"]`
reports group-limit refusals as `world`, `group` and `count` records.
Episode logs include refusals at level start. A full collection alone
does not affect the counter.

Each world has its own instances, placement, references, cooldowns,
timers and spawn counts. Item randomness depends on the training seed,
stable world id and episode sequence. Reordering the batch preserves a
world's draws. A finished world's items and timers stop advancing.

### 2. Items Appearance (Level-Specific)

A level can supply one optional `items_appearance` declaration, conventionally
in `levels/<level_name>/items.yaml`. Declare `version` and `items`. Write
`items: []` for an empty list. Each item type can have one rule in the
level. See the [smoke level](../../configs/test/items_smoke/levels/L0_smoke/items.yaml).

## Catalog Configuration

Use declaration `version: "1.0"`. Declare both
[capacity settings](#three-capacity-checks), `projection`, `actions` and
`item_types`. Above 200 item types the compiler and trainer
[warn about cost](declarations.md#resource-estimates). A catalog with
201 types can still share a pool of 50 live rows per world.
`projection` takes the name of one agent collection or
`null`. It controls [slot metadata](#item-observations). `actions` is an
ordered list of [item actions](#actions). Use `actions: []` for a pack
that only manipulates objects through other command lists.

For a pack without items, omit the catalog and item groups. An explicit
empty catalog needs `item_types: []`, `actions: []`, `projection: null` and
both capacities set to zero. A positive arena with an empty catalog
fails with `ITEM_ARENA_CATALOG_EMPTY`.

| Field of each `item_types` entry | Value |
| --- | --- |
| `id` | Unique lowercase identifier matching an item group's name. Use letters, digits and underscores. |
| `name` | Nonempty display name. |
| `icon` | Nonempty display icon of up to 16 characters. |
| `duration` | Lifetime in ticks, at least 1, or `null` for no expiry. |
| `cooldown` | Minimum wait in ticks after despawn before the type can spawn again, at least 0, or `null`. |
| `programs` | A mapping from program identifiers to [command lists](effects.md#command-pipeline-language). Use `{}` for none. |
| `description` | Optional human-readable metadata. |

Changing `name` or `icon` changes `items_hash`, so a saved run made before the change cannot resume.
Changing `description` does not. The compiled pack is a
[contract for its run](../architecture/DECISIONS.md#the-compiled-config-governs-its-run), even where a field looks cosmetic.

## Actions

An item action runs one program on **one matching instance**. List it
under `items.actions`. Each entry requires a unique `name`, a
`description` string or `null`, a `source`, a boolean expression string
`where` and a program identifier `run`.

| Source | Candidate order |
| --- | --- |
| `{type: ground, at: here}` | Placed items within reach, in ground insertion order. |
| `{type: ground, at: anywhere}` | All placed items in this world, in ground insertion order. |
| `{type: collection, path: bag, slot: 0}` | Just the occupant of slot 0. Slots start at zero. |
| `{type: collection, path: Workshop.inbox, slot: null}` | All occupied slots of that collection, lowest slot first. |

A collection source requires a declared agent or affordance path and an
explicit `slot`. To reach an item-owned list, first bind its owner, then
use [`for_each`](effects.md#for_each-command) in the program.

The selector skips types without a program named by `run`. It checks
`where` on each remaining candidate and chooses the first match. The
action mask uses the same selection rule. No match masks the action.
An empty program such as `use: []` on the smoke pack's coin still
matches and executes zero commands.

Use `where: "true"` for no further filter. A predicate can read
`item.<member>`, the world's agent and global state, positions and
[collection expressions](expressions.md#named-collections). Random
draws are forbidden in `where`. Ensure every possible candidate group
supplies the members the predicate reads. A collection source restricts
candidates to groups in its `holds` list.

The compiler accepts up to 300 custom and item actions combined. See
[enabled actions](enabled_actions.md) for level filtering. Declaring a
collection, adding a program or increasing capacity creates no action.

### Context Mapping

During a program `item` and `self` identify the selected instance.
`target` is the acting agent. Write an item member as `item.durability`
and a world or agent variable by bare id, such as `health`. Commands
run in order. The smoke medkit's `use` program heals the agent and
reduces durability. To consume the medkit on its last use, extend that
program under `programs`.

```yaml
use:
  - {modify: health, value: "health + 0.5"}
  - {modify: item.durability, value: "item.durability - 10"}
  - if: "item.durability <= 0"
    then:
      - remove_item: item
    else: []
```

A collection loop or a `spawn_item` body binds `item` and `target` to
each element or new instance. `self` remains the original item. See
[command bindings](effects.md#spawn_effect-command) and
[removal and rollback](effects.md#remove_item-command).

## Inventory Management

The [editable pack examples](../../examples/collections/README.md) start
with an object on the ground. Try the satchel, replace it with a remote
watchlist or remove both. The [ageing example](../../examples/collections/README.md#age-only-the-contents-of-a-collection)
applies one per-tick update to all current members.

To build an inventory, combine three independent choices.

| Choice | In `items_smoke` | What you can change |
| --- | --- | --- |
| Membership | `insert` and `discard` edit `bag`. | Store the same item in several lists. Each list has its own slots. |
| Location | `attach` makes it follow the acting agent. `place` returns it to the ground. | Keep it on the ground or use `unplace` to leave it without a position. |
| Observation | `projection: bag` shows the bag slot on visible items. | Project another agent collection or choose `null`. |

An item can belong to a collection without having a position. It can
also follow the agent without belonging to any collection. The
[placement commands](effects.md#collection-and-placement-commands)
describe how to attach an item to another item.

### Tracking objects without moving them

Add `{id: watchlist, type: collection, holds: [apple], capacity: 2}` to
the smoke agent's `members`. Append these entries to `items.actions`.

```yaml
- name: MARK
  description: "Remember one nearby apple"
  source: {type: ground, at: here}
  where: "count(watchlist) < capacity(watchlist) and not contains(watchlist, item)"
  run: remember
- name: FORGET
  description: "Forget the first listed apple"
  source: {type: collection, path: watchlist, slot: null}
  where: "true"
  run: forget
```

Add these keys to the apple's `programs` only.

```yaml
remember:
  - {insert: item, into: watchlist, slot: null}
forget:
  - {discard: item, from: watchlist}
```

`MARK` leaves the apple in place. The agent can later use `GET` to take
the same apple. `FORGET` clears only its watchlist slot, wherever the
apple is now. The bag, placement and item state stay unchanged. If you
only need to inspect the list, use `count(watchlist)` and
`occupied(watchlist, 0)` without adding a new action.

## Appearance Configuration

### Items Appearance Schema

```yaml
items_appearance:
  version: "1.0"

  items:
    - item_type: "apple"
      max_total: null
      when: null
      spawn_count: 3          # Spawn 3 apples at level start
      placement: {mode: random}
      schedule: {type: periodic, period: 100}   # Respawn 100 ticks after an apple despawns

    - item_type: "medkit"
      max_total: null
      when: null
      spawn_count: 1
      placement: {mode: random}
      schedule: {type: periodic, period: 200}

    - item_type: "coin"
      max_total: null
      when: null
      spawn_count: 0
      placement: {mode: random}
      schedule: {type: periodic, period: 150}
```

### Field Reference: Appearance Rule

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `item_type` | string | yes | Item type ID from catalog. One rule per item type |
| `spawn_count` | int | yes | Size of the level-start batch only (0 = no batch). A later replacement is always for one item. A `scripted` rule must declare `0`: its script places its items |
| `placement` | object | yes | Where items go; one of the placement modes below |
| `schedule` | object \| null | yes | When items respawn; one of the schedule modes below, or `null` for the level-start batch only. A `scripted` rule must declare `null`: its script is its timing |
| `when` | string \| null | yes | Boolean expression gating spawn (e.g., `energy > 0.5`) or `null` for no condition |
| `max_total` | int \| null | yes | Maximum items this rule may place in one world and episode, counting its batch, script and replacements, at least 1, or `null` for no cumulative limit |

Each placement `mode` and schedule `type` carries **exactly** its own fields, all required.
A missing field, another mode's field, or an unknown mode is refused at parse.

| Placement `mode` | Fields | Meaning |
|------------------|--------|---------|
| `random` | (none) | The substrate draws each position independently. Multiple items can share a cell |
| `fixed` | `fixed_positions`: non-empty list of cells | The listed cells, in order, skipping occupied ones |
| `grid` | `grid_spacing`: int >= 1 | Unoccupied free cells whose coordinates are all multiples of `grid_spacing` (1 = every cell) |
| `scripted` | `script`: non-empty list of `{tick: int >= 0, position: cell}` | One item at each event's cell on its tick. The rule declares `spawn_count: 0` and `schedule: null` |

| Schedule `type` | Fields | Meaning |
|-----------------|--------|---------|
| `periodic` | `period`: int >= 1 | Try a replacement `period` ticks after a despawn, and every `period` ticks after a refusal |
| `time_window` | `start_tick`: int >= 0; `end_tick`: int >= 0 or `null`, `start_tick <= end_tick` | Spawn only inside the inclusive window; `end_tick: null` never closes it (the key is still required) |
| `poisson` | `rate`: float > 0 | After a despawn, try a replacement each tick with probability `1 - exp(-rate)` |
| `normal` | `mean`, `std_dev`: float > 0 | Respawn a normally drawn delay (rounded, at least 1 tick) after a despawn |

**One rule per item type.** Respawn timers are keyed by item type, so a second rule for the same
`item_type` could never govern respawn. It is refused at parse with `[DECLARATION_COLLISION]`
at the second rule's `file:line`, naming the first rule's `file:line`.

### Placement and substrates

Each world places its own items.

- `random` asks the substrate's own position initialization (`initialize_positions`), so it works
  on every substrate: 2-D/3-D grids, N-D grids, continuous spaces of any rank, and aspatial
  (position `()`). On a grid it samples unblocked cells **with replacement**. Two items in
  the same batch can land together, and a draw can land on an item already there. For
  example, a batch of two apples can share the only free cell with an existing coin if
  the world has capacity for all three items. The same overlap rule applies on respawn.
- `fixed`, `grid` and `scripted` name grid **cells**, so they need a discrete grid substrate
  (`grid`, square or cubic, or `gridnd`). A cell has the grid's rank (`[x, y]` on a square grid,
  `[x, y, z]` on a cubic one, one coordinate per axis on `gridnd`) and must lie inside it. `grid`
  mode visits cells whose coordinates are all multiples of `grid_spacing`, in the
  substrate's own cell order. Both `fixed` and `grid` skip cells already occupied by items
  and can place fewer than `spawn_count` items. Any other combination is refused at compile with
  `ITEM-PLACEMENT-SUBSTRATE` and the appearance declaration's `file:line`: a `fixed`/`grid`/
  `scripted` placement on a continuous or aspatial substrate, or a cell of the wrong rank or out
  of bounds.

A ground source with `at: here` uses the substrate's co-location rule.
On a grid the cells must match. On a continuous substrate the item must
be within `interaction_radius`, using the shortest displacement across
a wrapping seam. On an aspatial substrate every placed item is in reach.

Placement and timing share one random sequence within a world. These draw from it: a rule with
`random` placement, a `normal` or `poisson` schedule, and an item program or effect that runs `spawn_item`
or `place` with `position: random`. One more draw changes the later ones, so moving a rule from `grid` to `random`
placement can also change when another item returns. To see what draws from it, use
`uv run python -m townlet.universe inspect PACK --level LEVEL`. The JSON field is `item_sequence`.

### Validation Rules

1. **Item Type Exists**: `item_type` must reference existing catalog item
2. **One Rule Per Item Type**: a second rule for an `item_type` is refused, naming both locations
3. **Spawn Count Non-Negative**: `spawn_count` must be >= 0
4. **Mode Fields Exact**: each placement `mode` and schedule `type` has exactly its own required fields
5. **Condition is Boolean and served**: `when` must read only the names listed below and type-check to bool; anything else is refused at compile time with `[ITEM-SPAWN-CONDITION]` and the rule's `file:line`

### Spawn Condition Examples

```yaml
items_appearance:
  version: "1.0"
  items:
  # Weather-dependent spawn
  - item_type: "rain_boots"
    max_total: null
    spawn_count: 2
    placement: {mode: random}
    schedule: {type: periodic, period: 50}
    when: "is_raining"

  # Time-gated spawn: the engine clock is `tick`
  - item_type: "night_flower"
    max_total: null
    spawn_count: 1
    placement: {mode: random}
    schedule: null
    when: "tick % 1000 > 500"  # Only after halfway through the day

  # State-based gate with boolean logic
  - item_type: "health_potion"
    max_total: null
    spawn_count: 3
    placement: {mode: random}
    schedule: {type: periodic, period: 25}
    when: "(energy < 0.4) and danger_level >= 3"
```

A spawn predicate reads bare global and agent variables, including meters,
and the engine clock `tick`. The agent is the one in the spawning world.
Draws, history operators and direct collection reads are unavailable here.
For example, store `count(bag)` in an agent expression variable with
`lifetime: episode` and read that variable in `when`. Predicates run after
the instant's expressions at reset and respawn. See
[expression timing](variables.md#transition-phases-and-evaluation-order).

A world consults `when` only on a tick when it is about to place something for that rule. That is
its level-start batch, an open deferred batch, a due script event or a due replacement that has
passed its schedule. Every rule and world reads the same committed values on that tick, since
placing an item changes no variable. A calculation outside its domain, such as `1.0 / hunger`
at zero, fails the run only when the world holding that value consults the rule. The error names
the item type, the tick and the world:

```text
Expression at spawn predicate for coin at tick 6 is outside its domain in worlds (1,)
```

### Advanced Spawn Rules Examples

Each example is one rule (one item type) of an `items_appearance.items` list.

```yaml
# Fixed placement with max_total
- item_type: "apple"
  when: null
  spawn_count: 2
  placement:
    mode: fixed
    fixed_positions: [[0, 0], [1, 1]]
  schedule: null
  max_total: 2

# Grid placement every 3 cells
- item_type: "coin"
  max_total: null
  when: null
  spawn_count: 4
  placement:
    mode: grid
    grid_spacing: 3
  schedule: null

# Scripted spawns at specific ticks: one medkit per event
- item_type: "medkit"
  max_total: null
  when: null
  spawn_count: 0          # required: the script places the items
  placement:
    mode: scripted
    script:
      - {tick: 5, position: [0, 0]}
      - {tick: 10, position: [2, 2]}
  schedule: null

# Spawns only between ticks 100 and 300
- item_type: "enemy"
  max_total: null
  when: null
  spawn_count: 1
  placement: {mode: random}
  schedule:
    type: time_window
    start_tick: 100
    end_tick: 300

# Spawns from tick 50 on: an open-ended window
- item_type: "lantern"
  max_total: null
  when: null
  spawn_count: 1
  placement: {mode: random}
  schedule: {type: time_window, start_tick: 50, end_tick: null}

# Poisson respawn
- item_type: "berry"
  max_total: null
  when: null
  spawn_count: 2
  placement: {mode: random}
  schedule: {type: poisson, rate: 0.05}

# Normal-distributed respawn timing
- item_type: "rare_drop"
  max_total: null
  when: null
  spawn_count: 1
  placement: {mode: random}
  schedule:
    type: normal
    mean: 200
    std_dev: 10
```

Notes:
- `max_total` counts the items the rule placed itself. A refused attempt and an item made by a
  `spawn_item` command count for nothing. Once the limit is reached the rule stops: it checks no
  predicate, makes no draw and drops its remaining script events.
- A batch larger than the limit draws random positions only for the successes left. If one of
  those candidates is refused, the batch goes on with the rest of its `spawn_count`.

---

## Example curriculum

Use one catalog and change only the appearance rule between levels. Here
the first level starts with one apple and the second with ten, with periodic
respawn enabled only in the second level.

Use the [smoke catalog](../../configs/test/items_smoke/items.yaml) and
its matching groups. To make apples consumable, add `- remove_item: item`
after the energy write in `apple`'s `use` program. The periodic schedule
then starts its timer when an apple disappears.

**L0 Appearance** (`configs/my_experiment/levels/L0_minimal/items.yaml`)
```yaml
items_appearance:
  version: "1.0"
  items:
    - item_type: "apple"
      max_total: null
      when: null
      spawn_count: 1          # Sparse resources (hard)
      placement: {mode: random}
      schedule: null          # No respawn
```

**L1 Appearance** (`configs/my_experiment/levels/L1_abundant/items.yaml`)
```yaml
items_appearance:
  version: "1.0"
  items:
    - item_type: "apple"
      max_total: null
      when: null
      spawn_count: 10         # Abundant resources (easy)
      placement: {mode: random}
      schedule: {type: periodic, period: 50}   # Frequent respawns
```

---

## VFS State

Each live item has its own row in the world's item arena. Moving it or
editing a reference preserves the instance and its stored values. A
respawn gets a new instance id and fresh values, even when it takes the
same row. An `item_ref` can address a row of its own world or be null
(`-1`). A collection tracks a live instance and clears its reference
when that instance leaves. Item-owned lists reserve space for eligible
owners. A new owner in a recycled arena row starts with empty lists. See
[collection storage](groups.md#declare-a-collection) for a worked example.

### Declaring item members

Add an entry like this to `groups.groups`. The matching `items.item_types`
entry has `id: medkit`. This group can have at most two live instances.

```yaml
- name: medkit
  kind: item
  capacity: 2
  identity: observed
  members:
    - id: durability
      expression: null
      type: scalar
      lifetime: episode
      readable_by: [engine, agent]
      writable_by: [engine]
      initial_value: 100.0
      bounds: [0.0, 100.0]
      exposed_to: [agent]
      semantic_type: custom
      normalization: {kind: minmax, min: 0.0, max: 100.0, clip: true}
```

To keep durability out of observations, set `exposed_to: []` and omit
`semantic_type` and `normalization`. The [variables guide](variables.md)
covers the remaining access and storage fields. A variable's location
determines its scope.

| Where `item.durability` appears | Which groups must declare a compatible member |
| --- | --- |
| A medkit program | `medkit` |
| An action's `where` | Every possible source group that provides the named program |
| A collection loop | Every group in that collection's `holds` |
| The `do` body of `spawn_item: medkit` | `medkit` |
| An item-scoped effect outside a loop | Every group the effect could target |

A write also needs `writable_by: [engine]` in each group it can reach. See
[protected item members](effects.md#modify-command).

### Item observations

An item needs a spatial origin to publish its token and exposed member
rows. A placed item uses its ground position. An attached item follows
the chain of parents to a placed item or the agent. With no origin, the
item and its members stay hidden even if the item belongs to the
projected collection. Ordinary visibility still applies at a ground
position.

On a visible item token, distinguish three pieces of information.

| Field | Meaning |
| --- | --- |
| `item_slot` | Arena row within the world divided by `arena_capacity`. Match this to `owner_slot` on the item's `variable_element` rows and on authorised item effects. |
| `carried` | 1 when the item follows the agent directly or through another item. The relative displacement is zero. |
| `owner_slot` and `owner_slot_applicable` | When the item is in the projected collection, the slot divided by collection capacity and an applicability flag of 1. Otherwise both are zero. |

For example, a placed apple listed in projected slot zero has
`owner_slot = 0`, `owner_slot_applicable = 1` and `carried = 0`. An
apple attached to the agent outside the projection has `carried = 1`
and `owner_slot_applicable = 0`.

An [effect association](effects.md#subject_disclosure-required) follows that
item between collections. With `subject_disclosure: visible` the effect
loses its join while its subject is out of sight. Only match rows in the
same world and frame. After removal a new item can occupy the same row.
The operator's `item_instance` distinguishes those two lifetimes.

### What the brain sees of an item type

For `identity: observed`, the visible item token selects the group's catalog
entry with `context_index`. In a mixed catalog all `interchangeable` groups
share one additional entry. A catalog of entirely interchangeable items
omits this selector. Exposed members can still distinguish items. Collections
publish no token or identity key of their own.

- A `flat_mlp` reads a one-hot encoding of the selector. **Row position can
  also reveal type.** The allocator takes the lowest free arena slot, and
  initial spawns follow appearance-rule order. A flat model may learn that
  order even for interchangeable groups. Reordering the rules or reusing
  rows can break the correlation.
- A `token_set` encoder with `slot_identity: learned` learns an embedding for
  each catalog entry. With `slot_identity: none`, give observed groups
  distinguishing traits where required by the [group rules](groups.md).
  Set `item_join: coordinates` to keep the slot coordinates alone, or
  `item_join: members` to also combine exposed member values with their
  item's representation before pooling. Both settings retain the coordinates.
  A set brain can therefore learn spawn order too, even for interchangeable groups.

The [encoder study](../experiments/a44-encoder-join.md) measured a supervised
readout. The join improved binding on slots seen during training. Errors
remained substantial on slots withheld from training. The study did not
test policy learning.

`uv run python -m townlet.universe validate <pack>` reports
[aliased item types](declarations.md#checking-pack-behavior) whose behaviour
differs while their published identities and member rows look alike to the
encoder. Type-specific actions may still distinguish them in the action mask.

## Lifecycle

### Spawning

**Initial Spawn** (level start, tick 0, in every world):
- ItemManager.spawn_initial_items() reads the level's appearance rules
- Each rule spawns its `spawn_count` items from its `placement`, in every world whose `when:`
  holds. Every schedule spawns this batch at once (a `poisson` or `normal` schedule times
  respawns, never the level-start batch), except `time_window`, which holds the batch until
  `start_tick` and drops it if the window has closed
- A world whose `when:` refuses the batch gives it up and arms the rule's respawn timer for **one**
  item instead. A batch held back by a `time_window` stays whole: it waits inside the window for
  `when:` to hold, then tries all `spawn_count` items once. A window already open at level start
  (`start_tick: 0`) holds nothing back, so a refusal there leaves one item too
- `spawn_count: 0` makes no batch. Nothing is checked, drawn or armed at level start
- Allocates an arena row and initializes it from the group's declared member values

**Respawn** (during episode):
- When an item despawns, its rule's `schedule` arms a respawn timer **relative to the despawn
  tick**: `periodic` at `+ period`; `normal` at `+ max(1, round(N(mean, std_dev)))`; `poisson`
  at `+ 1`; `time_window` at the next tick inside the window. `schedule: null` arms nothing.
  It does not matter what created the item, so a rule with `spawn_count: 0` replaces an item
  that a command made
- Timers are per world and per item type (hence one rule per item type). A newer departure
  replaces the pending deadline: with period 5, departures at ticks 1 and 3 give one attempt at 8.
  Departures that keep coming faster than the schedule keep putting the attempt off
- ItemManager.process_respawns() checks timers each tick. A due timer asks for one item, whatever
  the `spawn_count`. `random` tries one position. `fixed` and `grid` search their cells in order
  for a free one
- An attempt refused by `when:`, a full group or world, a cooldown or the lack of a free cell sets
  the next deadline from the tick of the refusal:

| Schedule | Next attempt after a refusal at tick `t` |
| --- | --- |
| `periodic` | `t + period`. With period 5, a departure at 0 and a cooldown until 7, the attempts are at 5 and 10 |
| `normal` | `t` plus a newly drawn delay |
| `poisson` | `t + 1`, with a new admission draw |
| `time_window` | `t + 1`, until the window closes and the request ends |

**Poisson admission.** Each due tick spends one draw `u` from the world's own item stream and
admits the attempt when `u < 1 - exp(-rate)`, before `when:` is checked. The level-start batch
spends none. The draw and the probability are double precision. On the CPU a draw is a multiple
of 2⁻⁵³ (about 1.1e-16), so that is the smallest probability it can tell apart, and a rate of
1e-8 is admitted about once in 1e8 ticks. On CUDA (measured with PyTorch 2.15) a draw below one
half is an odd multiple of 2⁻⁵⁴, and from one half up it is a multiple of 2⁻⁵². Rate 10 still
refuses about 1 tick in 22,000. Above a rate of about 37 the probability rounds to 1 and every draw is
admitted, but the draw is still spent.

**Walled grids.** `random` and `grid` rules are refused at compile and on load with
`ARENA_INVALID` if they could put an item in a pocket the agent's spawn cannot reach. A rule with
`spawn_count: 0` is held to this once a command in the level can create its item, the item can
depart and the rule has a schedule. The error names the cell, the placement and that command.
Conditions are not evaluated, so a creation behind `if: "false"` still counts. A list counts as
holding every type its `holds` admits, and an effect target written as an expression as any item.

**Scripted placement** (`mode: scripted`):
- The script is the rule's only spawn list and only timing, so a scripted rule declares
  `spawn_count: 0` and `schedule: null`; any other value is refused at parse, naming the fix
- On each event's tick, **every** due event places one item at its cell (two events on one tick
  place two items), in every world whose `when:` holds. Events fire in tick order whatever
  their authored order
- An event refused by `when:`, an occupied cell, capacity, cooldown or `max_total` is **dropped,
  not retried**: its tick is when it happens, not a lower bound
- A scripted item that despawns is not respawned: no respawn timer is armed for it

### Duration

A `null` duration lasts until an explicit removal or reset. At each item
update the engine removes instances whose remaining duration is already
zero, then decrements the survivors. Placed, attached and unplaced items
all age. For an item present at reset with `duration: 1`, the first step takes
the timer to zero. The second step removes it. The agent's expression
variables and next action mask both see the emptied slot on that step.

### Cooldown

Despawn starts the type's cooldown for that world. The most recent despawn
sets the deadline. Moving an item or editing its memberships leaves the
cooldown unchanged. The respawn timer and cooldown are separate.
A scheduled spawn still needs to pass its cooldown and capacity checks.

### Despawning

Expiry and `remove_item: item` release the arena row, clear references
to the departing instance and discard any lists it owned. Other items
survive. Directly attached children lose their parent and become
unplaced. Effects on the departing instance go away without expiry
hooks. Pending work that names it as owner or target is cancelled. A
schedule can then arm a respawn timer. See
[removal and rollback](effects.md#remove_item-command).

## Validation

Run `uv run python -m townlet.universe validate <pack>` to check the declarations.
For runtime checks, watch the successor action mask and the step's
`item_group_capacity_refusals` records.

| Symptom | Check |
| --- | --- |
| A group and behaviour fail to bind | Match the item group's `name` and the behaviour's `id` exactly. |
| A spawn produces fewer items than requested | Check group capacity, free arena rows, ground space, placement, cooldown and the rule's `max_total`. |
| An action is absent | Check the action's name in `items.actions`. |
| An action has no provider | Check `run` against the program keys of groups its source can select. |
| An action is present but masked | Check the level's enabled set, source reach, slot occupancy and `where` on candidates that supply the program. |
| A collection write fails | Check allowed groups, free slots and membership before writing. |
| A member read fails to compile | Check that every possible group at that point declares a compatible member. |

## Migration from Legacy

For a 0.2.0 or 0.2.1 pack, the migration tool writes a new directory
outside the source. Replace the two example paths before running the command.

```bash
uv run python -m scripts.migration_0_2_1 packs/old packs/new
```

The tool ends by listing the fields that the [current declarations](declarations.md)
require and the pack lacks, by file, line and field. Settle them. Then run `uv run python -m townlet.universe validate packs/new`.

A 0.2.1 pack already declares its items as this page describes, so the rest of this
section is for 0.2.0 packs. The [migration guide](../../scripts/migration_0_2_1/README.md#item-actions-and-collections)
describes how the tool converts the former hooks into programs and writes
the previous action order into `items.actions`. Review the resulting
predicates, group identities and level filters. Types that shared a
profile need separate rosters before automatic migration.

For a manual conversion, give each type a matching group and copy its
state variables into `members`. Leave `max_items_in_world` on `items`.
To preserve the former pooled size, set `arena_capacity` to the ground
limit plus `max_items_per_agent` and give each item group that capacity.
Replace a positive slot count with an agent collection and project it.
For no slots, use `projection: null`.

Replace `interactions` with `programs`. For an old `exclusive: true`
item, insert and attach before the former pickup commands, then discard
and place before the former drop commands. For an item that stayed on the
ground, use only the reference operations. Remove `exclusive`. Give each
action a source and predicate. Replace the former `inventory_items` loop
source with the chosen member name and add `do: []` to a `spawn_item`
command with no follow-up work.

## See Also

- [Groups and capacities](groups.md)
- [Effects and commands](effects.md)
- [Enabled actions](enabled_actions.md)
- [Named collections](expressions.md#named-collections)
