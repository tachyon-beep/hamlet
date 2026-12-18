# Items Configuration

> Declare profile names in `variables.item_profiles`. Set `item_profile` to one
> of those names on each item type and each item-scoped variable. The
> [variables guide](variables.md#required-variable-meaning) explains which
> fields an exposed or hidden variable needs. For a complete pack, see
> [items_smoke](../../configs/test/items_smoke/). The examples below include
> individual fields and list entries for insertion into existing declarations.

In 0.2.1 every item type declares its lifetime, cooldown and all five interaction lists.
Use `null` for permanent items or no cooldown, and `[]` for an unused interaction.
Remove `tags` from item types. Each appearance rule declares its spawn limit and predicate,
using `null` for no limit or no condition.

The `item` token carries its own `item_slot` beside its holder's inventory slot. See
[Actions](#actions) for the join to item state.

---
## AI-Friendly Frontmatter

**Purpose**: Items catalog schema for world objects that agents can pick up, use, and drop

**When to Read**: Working with Items system, inventory mechanics, consumables, collectibles, durables, or item-based interactions

**AI-Friendly Summary**:
Items are world objects that agents can interact with through GET, USE_SLOT_N, and DROP_SLOT_N actions. Each item type is defined in an experiment-level catalog (`items.yaml`) with VFS-backed state (durability, quality, etc.), Effects-based interactions (on_pickup/on_use/on_drop), and lifecycle properties (duration, cooldown). Level-specific appearance configs control spawn rules (count, placement, schedule). Items use fixed-size inventories per agent and support scheduled respawning. The separation of catalog (experiment-level types) from appearance (level-specific spawning) enables curriculum progression without duplicating item definitions.

**Reading Strategy**:
- **Quick Reference**: Jump to "Field Reference" sections for specific field documentation
- **Examples**: See "Complete Examples" section for real item types (consumables, durables, collectibles)
- **First-Time Users**: Read "Overview" → "File Structure" → "Catalog vs Appearance" → "Complete Examples"
- **Integration**: Read "VFS State" and "Interactions" sections for Effects integration

**Related Documents**:
- `docs/config-schemas/effects.md` - Effects command language for item interactions
- `docs/config-schemas/variables.md` - VFS variable definitions (item scope)
- `src/townlet/items/manager.py` - ItemManager implementation
- `src/townlet/items/instance.py` - ItemInstance runtime state
- `src/townlet/items/inventory.py` - Inventory management
- `src/townlet/items/action_handlers.py` - Action execution (GET, USE_SLOT_N, DROP_SLOT_N)

---

**Status**: Phase 1-3 Implementation (Items Integration)
**Version**: 1.0

---

## Overview

The Items system enables world objects that agents can pick up, use, and drop. Items have persistent state (via VFS), lifecycle management (duration, cooldown, respawning), and Effects-based interactions (on_pickup, on_use, on_drop).

### Key Principles

1. **Catalog-Appearance Separation**: Item types defined once (experiment-level), spawn rules per level
2. **VFS-Backed State**: Items use VFS profiles for persistent state (durability, quality, charges)
3. **Effects-Based Interactions**: All item behaviors use Effects command language
4. **Fixed-Size Inventories**: Each agent has max_items_per_agent inventory slots
5. **Lifecycle Management**: Items can expire (duration), respawn (`schedule`), and have cooldowns

### Architectural Position

Items integrate with:
- **VFS**: Item-scoped variables for durability, quality, charges, etc.
- **Effects**: on_pickup/on_use/on_drop use Effects command pipelines
- **Actions**: GET, USE_SLOT_N, DROP_SLOT_N expand action space
- **Inventory**: Fixed-size per-agent storage with DENY_PICKUP policy

### Benefits

1. **Curriculum Progression**: Same item types, different spawn rules per level
2. **VFS Integration**: Items have persistent state (durability degrades, charges consumed)
3. **Declarative Configuration**: Change item behaviors without code changes
4. **Pedagogical Value**: Teaches resource management, inventory planning, item lifecycles
5. **Reproducibility**: Items part of compiled world with provenance tracking

---

## File Structure

Items configuration has two distinct declaration families. Their scope and content shape,
not their filenames, distinguish the catalog from appearance. See
[declaration discovery](declarations.md).

### 1. Items Catalog (Experiment-Level)

**Scope**: Pack-scope item catalog, conventionally `<config_pack>/items.yaml`.
Keep the `items:` catalog mapping with `item_types`; catalog fragments must agree on structural
headers and may not repeat item IDs.

Defines item types once for entire experiment.

```yaml
items:
  version: "1.0"

  item_types:
    - id: token
      name: Token
      icon: "💎"
      exclusive: true
      item_profile: currency
      duration: null
      cooldown: null
      interactions:
        on_pickup: []
        on_use: []
        on_drop: []
        local_commands: []
        inventory_commands: []

  max_items_per_agent: 1
  max_items_in_world: 2
```

**Item arena.** The number of item slots a universe can hold is
`max_items_in_world + max_items_per_agent × agents_per_world` (the group table's `arena_rows`,
`universe/dto/group_table.py`; one agent per world until a shared-world count is declared). Either capacity alone may be 0:
`max_items_per_agent: 0` is a world with items on the ground and no inventory (no `GET`,
`USE_SLOT_*` or `DROP_SLOT_*` actions are composed), and `max_items_in_world: 0` is inventories
with nothing on the ground. A catalog that declares item types with **both** capacities 0 has no
arena and is refused at parse — `items declares N item type(s) but max_items_in_world +
max_items_per_agent × agents_per_world is 0: there is no item arena for them` — never silently
discarded. An `items` declaration with `item_types: []` and both capacities 0 declares no items
and compiles exactly as an absent declaration does (`items_catalog` and `items_hash` are `None`).
An empty `item_types` list with either capacity positive is refused with
`[ITEM_ARENA_CATALOG_EMPTY]` at the positive capacity field. Set both capacities to zero
or omit the optional `items` declaration for a world without items. Such a world has no item
tokens or item actions.

**Items are per world** (S1: the env batch is N independent
single-agent worlds). Every world has its own items: its own level-start spawns, ground
occupancy, capacity, cooldowns, respawn timers, rule spawn counts and item-scope state. A pickup,
spawn, despawn or item effect in one world never touches another. A world whose agent is
done is frozen: its items neither age nor expire, and its respawn timers do not fire (as its
effects and transition rules are frozen). The item manager owns every world's inventory, so an
item that despawns while held (it expired in a slot) leaves its slot in the same call. The arena above is **per
world**, and it is exactly the compiled `item` token capacity, so the observation layout and
every observation hash are independent of the batch size. At runtime the registry holds one
arena block per world, flat: `item_vfs` is `[num_worlds × item_capacity, V]` and world `w`'s
item in compiled slot `s` lives at row `w × item_capacity + s` (`VariableRegistry.item_world(row)`
recovers `w`). Rows are globally unique, so an effect or `item_ref` keyed by row needs no world
beside it; an `item_ref` written in world `w` must name a row of world `w` (or be null, `-1`),
and any other value is refused at the write as an engine defect. A spawn predicate (`when:`) is
evaluated per world: each world spawns when the predicate holds for its own values; there is no
reduction across worlds.

Ground capacity is `max_items_in_world` per world: a spawn into a world already holding that many
items on the ground is refused. The rest of the arena (`max_items_per_agent × agents_per_world`)
is for carried items. Each world draws its item randomness (random placement, `random` spawn
positions, poisson and normal schedules) from its own stream. Each stream is keyed by the explicit training seed, stable world ID and that world’s
episode sequence. Reordering lanes or adding a spectator preserves the placement of an existing
world given the same declarations, local inputs and item draws. When an item despawns its live item-scoped effects, their delayed work and the
item's own pending `delay` blocks are discarded with it (no hook runs: the item's state row is
gone; see [delayed work](effects.md#delayed-work)). A carried item's position,
for `spawn_item position: self` as for its observation token, is its holder's.

### 2. Items Appearance (Level-Specific)

**Scope**: Optional level-scope appearance declaration, conventionally
`<config_pack>/levels/<level_name>/items.yaml`. The `items_appearance` mapping requires `version` and
`items`. Write `items: []` for an empty list. Appearance is a singleton per level, so splitting it into multiple appearance
declarations is refused. A rule is identified by its `item_type`: one rule per item type (see
below).

Defines spawn rules for specific level.

```yaml
items_appearance:
  version: "1.0"

  items:
    - item_type: apple                # Item type ID from catalog; one rule per item type
      max_total: null
      when: null
      spawn_count: 1                  # Number to spawn at level start
      placement: {mode: random}       # Required: {mode: random | fixed | grid | scripted, <its fields>}
      schedule: null                  # Required: {type: periodic | time_window | poisson | normal, <its fields>} or null
```

---

## Catalog Configuration

### Items Catalog Schema

```yaml
# doc-guard: skip
items:
  version: "1.0"

  item_types:
    - id: "apple"
      name: "Apple"
      icon: "🍎"
      exclusive: true
      item_profile: "food"
      description: "Restores energy when consumed"
      duration: null        # Permanent (doesn't expire)
      cooldown: null        # No cooldown
      interactions:
        on_pickup: []
        on_use:
          - modify: "energy"
            value: "energy + 0.3"
        on_drop: []
        local_commands: []
        inventory_commands: []

    - id: "medkit"
      name: "Medkit"
      icon: "💊"
      exclusive: true
      item_profile: "medical"
      description: "Restores health, degrades with use"
      duration: 100         # Despawns after 100 ticks
      cooldown: 50          # Can't respawn for 50 ticks
      interactions:
        on_pickup: []
        on_use:
          - modify: "health"
            value: "health + 0.5"
          - modify: "item.durability"
            value: "item.durability - 10"
        on_drop: []
        local_commands: []
        inventory_commands: []

  max_items_per_agent: 3
  max_items_in_world: 10
```

### Field Reference: Item Type

#### Required Fields

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Unique item type identifier (lowercase, alphanumeric + underscores) |
| `name` | string | Display name |
| `icon` | string | Display icon, up to 16 characters |
| `exclusive` | bool | `true`: single holder — `GET` lifts the item off the ground into the holder's inventory, `DROP` puts it back. `false`: shared — the item stays on the ground while held. No default (No-Defaults Principle); a catalog without it fails to parse |
| `item_profile` | string | Name from `variables.item_profiles` |
| `interactions` | object | Five lists, one for each [interaction](#interactions) |
| `duration` | int \| null | Lifetime in ticks, at least 1, or `null` for a permanent item |
| `cooldown` | int \| null | Ticks before respawn after despawn, at least 0, or `null` for no cooldown |

#### Optional Fields

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `description` | string | null | Human-readable description (metadata only) |

### Field Reference: Catalog Global

| Field | Type | Default | Constraints | Description |
|-------|------|---------|-------------|-------------|
| `max_items_per_agent` | int | required | 0-10 | Inventory capacity per agent; 0 = no inventory |
| `max_items_in_world` | int | required | 0-1000 | Max items on the ground simultaneously; 0 = nothing spawns |

Both may not be 0 while `item_types` is non-empty (see "Item arena" above).

### Validation Rules

1. **Unique IDs**: Item type IDs must be unique within catalog
2. **Lowercase IDs**: Item IDs must be lowercase alphanumeric + underscores
3. Both `item_profile` references must name a profile in `variables.item_profiles`.
4. **Duration Positive**: `duration` must be >= 1 when non-null
5. **Cooldown Non-Negative**: `cooldown` must be >= 0 when non-null

---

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
      spawn_count: 5
      placement: {mode: random}
      schedule: null          # Only the level-start batch, no respawn
```

### Field Reference: Appearance Rule

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `item_type` | string | yes | Item type ID from catalog. One rule per item type |
| `spawn_count` | int | yes | Number to spawn at level start (0 = don't spawn). A `scripted` rule must declare `0`: its script places its items |
| `placement` | object | yes | Where items go; one of the placement modes below |
| `schedule` | object \| null | yes | When items respawn; one of the schedule modes below, or `null` for the level-start batch only. A `scripted` rule must declare `null`: its script is its timing |
| `when` | string \| null | yes | Boolean expression gating spawn (e.g., `energy > 0.5`) or `null` for no condition |
| `max_total` | int \| null | yes | Maximum successful spawns including initial spawns, at least 1, or `null` for no cumulative limit |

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
| `periodic` | `period`: int >= 1 | Respawn `period` ticks after a despawn |
| `time_window` | `start_tick`: int >= 0; `end_tick`: int >= 0 or `null`, `start_tick <= end_tick` | Spawn only inside the inclusive window; `end_tick: null` never closes it (the key is still required) |
| `poisson` | `rate`: float > 0 | After a despawn, respawn each tick with probability `1 - exp(-rate)` |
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

Picking an item up uses the substrate's co-location rule (`is_on_position`): the exact cell on
a grid, within `interaction_radius` on a continuous space, always on aspatial. Continuous
wrap uses the shortest per-axis displacement, so items within reach across a seam can be picked up.

### Validation Rules

1. **Item Type Exists**: `item_type` must reference existing catalog item
2. **One Rule Per Item Type**: a second rule for an `item_type` is refused, naming both locations
3. **Spawn Count Non-Negative**: `spawn_count` must be >= 0
4. **Mode Fields Exact**: each placement `mode` and schedule `type` has exactly its own required fields
5. **Condition is Boolean and served**: `when` must read only the names listed below and type-check to bool; anything else is refused at compile time with `[ITEM-SPAWN-CONDITION]` and the rule's `file:line`

### Spawn Condition Examples

```yaml
# doc-guard: skip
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

Supported symbols (one spelling per reference): the bare id of every global- or agent-scope registry variable (meters included), and the engine clock `tick`. There is no `temporal.*` namespace; `bar.<id>`, `env.*`, `vfs.<id>` and `agent.vfs.<id>` are refused at compile with the spelling to write; derive an hour or a season as a declared global expression variable and read it by its bare id. A pure expression variable a predicate reads is inlined, so the predicate sees it evaluated on the current state; a context-bound `tick`-lifetime one (its expression calls a history operator) refuses, because tick state resets before spawns run. A history operator (`lag`, `delta`, ...) in a predicate refuses at compile: a spawn keeps no history. An agent-scope read is the value of the world's own agent (world `w` holds agent `w`), so each world spawns or not on its own values. Predicates evaluate after the instant's expressions (at `reset()` and on every respawn), so an expression variable reads its evaluated value, never its declared literal. All standard comparison operators and boolean logic (`and`, `or`, `not`) are available via the expression language.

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
- `max_total` counts all successful spawns (initial and respawn) and stops further spawns when reached.

---

## Catalog vs Appearance Separation

### Why Separate?

**Catalog** (Experiment-Level):
- Defines item types ONCE for entire experiment
- Contains VFS profiles, interactions, lifecycle properties
- Shared across all curriculum levels
- Enables consistent item behavior

**Appearance** (Level-Specific):
- Defines spawn rules PER LEVEL
- Contains spawn counts, placements, schedules
- Enables curriculum progression (L0: 1 apple, L1: 10 apples)
- Avoids duplicating item definitions

### Example: Curriculum Progression

**Catalog** (`configs/my_experiment/items.yaml`):
```yaml
# doc-guard: skip
items:
  version: "1.0"
  item_types:
    - id: "apple"
      name: "Apple"
      icon: "🍎"
      exclusive: true
      item_profile: "food"
      duration: null
      cooldown: null
      interactions:
        on_pickup: []
        on_use:
          - modify: "energy"
            value: "energy + 0.3"
        on_drop: []
        local_commands: []
        inventory_commands: []
  max_items_per_agent: 3
  max_items_in_world: 10
```

**L0 Appearance** (`configs/my_experiment/levels/L0_minimal/items.yaml`):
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

**L1 Appearance** (`configs/my_experiment/levels/L1_abundant/items.yaml`):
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

Same item type, different difficulty tuning per level.

---

## Interactions

The universe compiler compiles item interactions as Effects commands. Declare all five lists,
even if empty. The three event lists (`on_pickup`, `on_use`, `on_drop`) contain commands.
The `local_commands` and `inventory_commands` lists contain custom verbs. A local verb
requires co-location with the item. An inventory verb requires the agent to hold it.
Each verb needs a unique action `name` and a non-empty `effects` list. Its `description`
is optional.

### Interaction Types

#### on_pickup
**Trigger**: When item picked up via GET action (added to inventory)
**Context**: `target` = agent performing pickup, `self` = item instance
**Use Cases**: Auto-consume on pickup (coins), record pickup (quests)

#### on_use
**Trigger**: When USE_SLOT_N action executed on inventory slot
**Context**: `target` = agent using item, `self` = item instance
**Use Cases**: Consume item (food), degrade durability (tools), activate effects

#### on_drop
**Trigger**: When DROP_SLOT_N action executed on inventory slot
**Context**: `target` = agent dropping item, `self` = item instance
**Use Cases**: Apply penalty (fragile items), trigger trap, leave marker

### Context Mapping

An item interaction has two entities: the world's agent (per-world isolation: one per world) and the item.

- The agent: agent and global variables (meters included) by bare id
- The item: its state as `item.<name>`, from its item type's `item_profile` only (a name another
  profile declares refuses at compile, naming the profiles that declare it)
- `target.`/`self.` qualifiers and `vfs.` prefixes are refused at compile, naming the spelling to write

### Effects Command Reference

Items support all Effects commands:

**modify**: Mutate bar or VFS variable
```yaml
# doc-guard: skip
- modify: "energy"
  value: "energy + 0.3"

- modify: "item.durability"
  value: "item.durability - 10"
```

**spawn_effect**: Spawn persistent effect on agent
```yaml
# Sibling-key grammar: `spawn_effect: <effect_id>` with `target` and
# `intensity` as sibling keys, not a nested mapping. `CommandConfig` has no `duration`
# key at all — an effect's own duration is declared on the effect, not the spawn command.
- spawn_effect: "food_poisoning"   # an agent-scoped effect
  target: "target"      # the acting agent; `self` is the item
  intensity: 1.0
```

In an item interaction (`on_pickup`, `on_use`, `on_drop`, local and inventory commands) `self` is
the item and `target` is the acting agent. Spawn an agent-scoped effect on `target` and an
item-scoped one on `self`; the other spelling is refused at compile as `[EFFECT-SPAWN-TARGET]`,
at the command's `file:line`, naming the one to write. `for_each: inventory_items` reads
`self` as an agent, so an item interaction refuses it (`[COMMAND-ENTITY]`).

**spawn_item**: Spawn new item instance (e.g., broken tool drops scrap)
```yaml
- spawn_item: scrap_metal        # Item type ID, not a nested mapping.
  quantity: 1
  position: "self"      # the item's cell (its holder's, when carried)
```

**if**: Conditional execution
```yaml
# doc-guard: skip
- if: "item.durability > 0"
  then:
    - modify: "health"
      value: "health + 0.5"
  else:
    - spawn_effect: "broken_item"
      target: "target"   # the acting agent
      intensity: 1.0
```

See `docs/config-schemas/effects.md` for complete Effects command reference.

---

## VFS State

Items use VFS profiles to store persistent state. Each item instance has a unique VFS index (arena row) into the item-scoped tensor `[num_worlds × item_capacity, max_profile_vars]`; world `w` owns rows `[w × item_capacity, (w + 1) × item_capacity)`.

### VFS Profile Configuration

**Scope**: Pack-scope [canonical variable declaration](variables.md).

```yaml
# doc-guard: skip
variables:
  version: '1.0'
  traits: {}
  item_profiles: [durable]
  declarations:
  - id: durability
    scope: item
    expression: null
    item_profile: durable
    type: scalar
    lifetime: episode
    semantic_type: custom
    readable_by: [engine, agent]
    writable_by: [engine]
    initial_value: 100.0
    bounds: [0.0, 100.0]             # a stored numeric scalar of any scope may be bounded
    exposed_to: [agent]
    normalization: {kind: minmax, min: 0.0, max: 100.0, clip: true}
```

Each item with `item_profile: durable` has its own `durability` value. Its interactions
can read that value as `item.durability`. Item state accepts scalar, boolean and
reference literals with episode lifetime. To hide the value from observations, set
`exposed_to: []` and remove `normalization` and `semantic_type`.

### Accessing Item State

**In item interactions** (on_pickup, on_use, on_drop):
```yaml
# doc-guard: skip
# Read item state
- if: "item.durability > 0"
  then:
    - modify: "health"
      value: "health + 0.5"
  else: []

# Modify item state
- modify: "item.durability"
  value: "item.durability - 10"

- modify: "item.charges"
  value: "item.charges - 1"
```

**Item state persists** across:
- Pickup → Use → Use → Drop → Pickup (same instance)
- Duration ticks (item ages while held)
- Inventory transitions (active ↔ held)

**Item state resets** when:
- Item despawns (duration expires)
- Item respawns (new instance)

### VFS Profile Mapping

Set `item_profile: durable` on a torch and a hammer to give each instance its
own `durability` value. To give apples a different set of state variables,
add `consumable` to `variables.item_profiles` and set `item_profile: consumable`
on the apple type and each of its state variables.

| Item type | `item_profile` | Example variable read |
| --- | --- | --- |
| `torch` | `durable` | `item.durability` |
| `hammer` | `durable` | `item.durability` |
| `apple` | `consumable` | `item.freshness` |

### What the brain sees of an item type

An item type owns what acting on an item does: its `on_pickup`, `on_use` and `on_drop`
commands, its custom verbs, `duration`, `cooldown` and `exclusive`. The `item` token carries
none of that, and no type or profile. A type reaches the brain only through the
`variable_element` rows of the variables its profile exposes.

So two types can give the same observation while acting on them differs. This holds for types
that share a profile, whatever it exposes, and for types whose profiles expose nothing.
`python -m townlet.universe check` lists each such pair as
[aliased item types](declarations.md#checking-pack-behavior). It is a report: the pack compiles the same
with or without it, and a world that is partially observed on purpose needs no change. A custom
verb's action is named by its type (`ITEM_LOCAL_<TYPE>_<VERB>`, `ITEM_INVENTORY_<TYPE>_<VERB>`),
so the action mask can still separate two types where either declares one.

To let the brain tell two types apart today, give each its own profile and expose a variable on
it (a marker). What that buys depends on the brain:

- **`flat_mlp`** reads the marker's rows by position, so it separates the types. It does not
  carry that to slots it never saw occupied in training.
- **`token_set`** sees that a row of that profile is present. In the measurements behind the
  [item identity review](../design/item-identity-review.md#23-whether-a-brain-can-use-what-it-is-given-measured)
  (sections 2.3 and 2.4), set brains did not learn to bind such a row to its item through
  today's slot coordinate (`item_slot` on the item row, `owner_slot` on the variable row). They
  learned how many items of each type exist, not which item is which. The same join carries
  every exposed item variable, so a set brain probably cannot tell which item holds which value
  either (inferred, not measured).

Slot number also correlates with type at reset. A spawn takes the lowest free arena slot, and
the level-start spawns run in appearance-rule order, so the first rule's items hold the lowest
slots. A brain can read that through `item_slot` (or, on `flat_mlp`, through row position). It
is not a declared signal, and it changes when the rules are reordered.

---

## Lifecycle

### Spawning

**Initial Spawn** (level start, tick 0, in every world):
- ItemManager.spawn_initial_items() reads the level's appearance rules
- Each rule spawns its `spawn_count` items from its `placement`, in every world whose `when:`
  holds. Every schedule spawns this batch at once (a `poisson` or `normal` schedule times
  respawns, never the level-start batch), except `time_window`, which holds the batch until
  `start_tick` and drops it if the window has closed
- A world whose `when:` refuses the batch arms the rule's respawn timer instead
- Allocates VFS slot, initializes VFS variables to defaults

**Respawn** (during episode):
- When an item despawns, its rule's `schedule` arms a respawn timer **relative to the despawn
  tick**: `periodic` at `+ period`; `normal` at `+ max(1, round(N(mean, std_dev)))`; `poisson`
  at `+ 1`, then each tick admits the spawn with probability `1 - exp(-rate)`; `time_window` at
  the next tick inside the window. `schedule: null` arms nothing
- ItemManager.process_respawns() checks timers each tick and spawns one item when a timer
  fires; it retries on the schedule when placement, capacity or cooldown refuses it
- Timers are per world and per item type (hence one rule per item type)

**Scripted placement** (`mode: scripted`):
- The script is the rule's only spawn list and only timing, so a scripted rule declares
  `spawn_count: 0` and `schedule: null`; any other value is refused at parse, naming the fix
- On each event's tick, **every** due event places one item at its cell (two events on one tick
  place two items), in every world whose `when:` holds. Events fire in tick order whatever
  their authored order
- An event refused by `when:`, an occupied cell, ground capacity or `max_total` is **dropped,
  not retried**: its tick is when it happens, not a lower bound
- A scripted item that despawns is not respawned: no respawn timer is armed for it

### Duration

Items can be **permanent** (duration = null) or **temporary** (duration = int).

**Permanent Items**:
```yaml
- id: "gold_coin"
  duration: null    # Never expires
```
- Item persists until picked up and consumed
- Useful for collectibles, permanent resources

**Temporary Items**:
```yaml
- id: "fresh_bread"
  duration: 100     # Despawns after 100 ticks
```
- Item despawns after `duration` ticks (age tracked even when held)
- Useful for spoilable food, timed powerups
- Duration counts down each tick (active AND held)

### Cooldown

After despawn, item type may have cooldown before respawning:

```yaml
- id: "rare_gem"
  cooldown: 200     # Can't spawn for 200 ticks after despawn
```

**Cooldown prevents**:
- Immediate respawn after pickup (prevents farming)
- Spawn flooding (multiple items despawn → all try to respawn)

**Cooldown tracking**:
- Per item TYPE (not per instance)
- If 3 "rare_gem" instances despawn, only most recent sets cooldown

### Despawning

Items despawn when:
1. **Duration expires** (ItemManager.tick() checks duration_remaining)
2. **Consumed by interaction** (e.g., on_use reduces charges to 0, then effects can spawn_item to remove)
3. **Manually despawned** (ItemManager.despawn_item())

**Despawn process**:
1. Remove from `active_items` or `held_items` registry
2. Free VFS slot (added back to `vfs_free_slots`)
3. Set cooldown timer if configured
4. Arm the rule's respawn timer from its `schedule` (none for `schedule: null`)

---

## Inventory Management

### Fixed-Size Inventories

Each agent has fixed inventory capacity:

```yaml
max_items_per_agent: 3    # Each agent can hold 3 items
```

**Storage**: GPU tensor `[batch_size, max_items_per_agent]` with instance IDs
- Value -1 = empty slot
- Value >= 0 = instance_id of held item

### Actions

**GET**: Pick up item at agent's position
- Finds item at `agent.position`
- Adds to first empty inventory slot
- Fails if inventory full (DENY_PICKUP policy)
- Executes `on_pickup` Effects
- An item of the agent's own world only (items are per world)
- An exclusive item moves from its world's ground (`WorldItemState.active`) to held state
  (`WorldItemState.held`); a shared item stays on the ground with the agent recorded as a holder
- A carried item is still observed: its `item` token (`carried = 1`, the holder's inventory slot
  in `owner_slot`) and its item-state rows publish at the holder's position, in the holder's world
- A visible item in arena slot `s` carries `item_slot = s / item_capacity`, whether on the
  ground or held. To find its state in the same world, match that number to `owner_slot`
  on present item-scope `variable_element` rows. A capacity of four gives slot 3 the
  coordinate `0.75` on both sides. Hidden items and their state rows publish all zeros.
- The item's separate `owner_slot` is the holder's inventory slot divided by
  `max_items_per_agent` while held. On the ground, `owner_slot` and
  `owner_slot_applicable` are both zero. A held item in inventory slot 0 has
  `owner_slot_applicable = 1`.

**USE_SLOT_N**: Use item in slot N
- N = 0, 1, 2, ... (zero-indexed)
- Executes `on_use` Effects
- Item remains in inventory (unless Effects despawn it)
- Fails if slot empty

**DROP_SLOT_N**: Drop item from slot N
- Removes from inventory slot
- Executes `on_drop` Effects
- Places item at agent's position
- Fails if slot empty

### DENY_PICKUP Policy

When inventory full, GET action fails:
- No pickup
- No `on_pickup` Effects execute
- Item remains on ground

**Pedagogical Value**: Teaches inventory management, opportunity cost

---

## Complete Examples

### 1. Consumable (Food)

**Catalog**:
```yaml
# doc-guard: skip
- id: "apple"
  name: "Apple"
  icon: "🍎"
  exclusive: true
  item_profile: "food"
  description: "Fresh apple, restores energy"
  duration: null        # Permanent until consumed
  cooldown: null
  interactions:
    on_pickup: []       # No effect on pickup
    on_use:
      - modify: "energy"
        value: "energy + 0.3"
      # The item stays in the inventory after use; no command removes it
    on_drop: []
    local_commands: []
    inventory_commands: []
```

**Appearance**:
```yaml
- item_type: "apple"
  max_total: null
  when: null
  spawn_count: 5
  placement: {mode: random}
  schedule: {type: periodic, period: 100}   # Respawn 100 ticks after a despawn
```

**Canonical item state** (within the `variables` declaration):
```yaml
# doc-guard: skip
item_profiles: [food]
declarations:
  - id: freshness
    item_profile: food
    scope: item
    expression: null
    type: scalar
    lifetime: episode
    readable_by: [engine, agent]
    writable_by: [engine]
    initial_value: 1.0
    bounds: [0.0, 1.0]
    exposed_to: []
    description: "Food freshness (1.0 = fresh, 0.0 = spoiled)"
```

---

### 2. Durable (Tool)

**Catalog**:
```yaml
# doc-guard: skip
- id: "torch"
  name: "Torch"
  icon: "🔥"
  exclusive: true
  item_profile: "durable"
  description: "Light source, degrades with use"
  duration: 200         # Burns out after 200 ticks
  cooldown: 50
  interactions:
    on_pickup: []
    on_use:
      - modify: "item.durability"
        value: "item.durability - 5"
      - modify: "mood"
        value: "mood + 0.1"  # Light improves mood
      - if: "item.durability <= 0"
        then:
          # sibling-key grammar: no `duration` key on CommandConfig
          - spawn_effect: "darkness"
            target: "target"   # the acting agent
            intensity: 1.0
        else: []
    on_drop: []
    local_commands: []
    inventory_commands: []
```

**Appearance**:
```yaml
- item_type: "torch"
  max_total: null
  when: null
  spawn_count: 2
  placement: {mode: random}
  schedule: null        # Don't respawn (limited resource)
```

Add the following state to the `variables` declaration.

```yaml
item_profiles: [durable]
declarations:
  - id: durability
    item_profile: durable
    scope: item
    type: scalar
    lifetime: episode
    expression: null
    readable_by: [engine, agent]
    writable_by: [engine]
    initial_value: 100.0
    bounds: [0.0, 100.0]
    exposed_to: [agent]
    semantic_type: custom
    normalization: {kind: minmax, min: 0.0, max: 100.0, clip: true}
```

---

### 3. Collectible (Currency)

**Catalog**:
```yaml
# doc-guard: skip
- id: "coin"
  name: "Coin"
  icon: "🪙"
  exclusive: true
  item_profile: "currency"
  description: "Gold coin, adds money on pickup"
  duration: null        # Permanent
  cooldown: null
  interactions:
    on_pickup:
      - modify: "money"
        value: "money + 0.1 * item.multiplier"
    on_use: []          # No use action (consumed on pickup)
    on_drop: []
    local_commands: []
    inventory_commands: []
```

**Appearance**:
```yaml
- item_type: "coin"
  max_total: null
  when: null
  spawn_count: 10
  placement: {mode: random}
  schedule: {type: periodic, period: 50}    # Respawn 50 ticks after a despawn
```

Add the following state to the `variables` declaration.

```yaml
item_profiles: [currency]
declarations:
  - id: multiplier
    item_profile: currency
    scope: item
    type: scalar
    lifetime: episode
    expression: null
    readable_by: [engine, agent]
    writable_by: [engine]
    initial_value: 1.0
    bounds: null
    exposed_to: []
```

---

### 4. Medical (Healing)

**Catalog**:
```yaml
# doc-guard: skip
- id: "medkit"
  name: "Medkit"
  icon: "💊"
  exclusive: true
  item_profile: "medical"
  description: "Medical kit with limited charges"
  duration: 100         # Expires after 100 ticks
  cooldown: 50
  interactions:
    on_pickup: []
    on_use:
      - if: "item.charges > 0"
        then:
          - modify: "health"
            value: "health + 0.5"
          - modify: "item.charges"
            value: "item.charges - 1"
        else:
          # sibling-key grammar: no `duration` key on CommandConfig
          - spawn_effect: "empty_medkit"
            target: "target"   # the acting agent
            intensity: 1.0
    on_drop: []
    local_commands: []
    inventory_commands: []
```

**Appearance**:
```yaml
- item_type: "medkit"
  max_total: null
  when: null
  spawn_count: 1
  placement: {mode: random}
  schedule: {type: periodic, period: 200}
```

Add the following state to the `variables` declaration.

```yaml
item_profiles: [medical]
declarations:
  - id: charges
    item_profile: medical
    scope: item
    type: scalar
    lifetime: episode
    expression: null
    readable_by: [engine, agent]
    writable_by: [engine]
    initial_value: 3.0
    bounds: [0.0, 5.0]
    exposed_to: [agent]
    semantic_type: custom
    normalization: {kind: minmax, min: 0.0, max: 5.0, clip: true}
```

---

### 5. Spoilable (Perishable Food)

**Catalog**:
```yaml
# doc-guard: skip
- id: "fresh_bread"
  name: "Fresh bread"
  icon: "🍞"
  exclusive: true
  item_profile: "perishable"
  description: "Fresh bread, spoils over time"
  duration: 50          # Spoils after 50 ticks
  cooldown: null
  interactions:
    on_pickup: []
    on_use:
      - if: "item.freshness > 0.5"
        then:
          - modify: "satiation"
            value: "satiation + 0.4"
          - modify: "mood"
            value: "mood + 0.1"  # Fresh bread tastes good
        else:
          - modify: "satiation"
            value: "satiation + 0.2"  # Less filling when stale
          - modify: "health"
            value: "health - 0.1"  # Spoiled food hurts health
      - modify: "item.freshness"
        value: "item.freshness - 0.2"  # Degrades with each use
    on_drop: []
    local_commands: []
    inventory_commands: []
```

**Appearance**:
```yaml
- item_type: "fresh_bread"
  max_total: null
  when: null
  spawn_count: 3
  placement: {mode: random}
  schedule: {type: periodic, period: 75}
```

Add the following state to the `variables` declaration.

```yaml
item_profiles: [perishable]
declarations:
  - id: freshness
    item_profile: perishable
    scope: item
    type: scalar
    lifetime: episode
    expression: null
    readable_by: [engine, agent]
    writable_by: [engine]
    initial_value: 1.0
    bounds: [0.0, 1.0]
    exposed_to: [agent]
    semantic_type: custom
    normalization: {kind: minmax, min: 0.0, max: 1.0, clip: true}
```

---

## Integration with Other Systems

### VFS Integration

**Item-scoped variables** stored in VFS registry:
- Tensor shape: `[num_worlds × item_capacity, max_profile_vars]`, one block per world
- Each item instance has a unique `vfs_index` (its arena row, in its own world's block)
- VFS slot allocated on spawn, freed on despawn
- State persists across inventory transitions

**Access control**:
- Items can read/write their own VFS variables via `item.*`
- Agents can read item VFS variables when interacting (future: for observation)

### Effects Integration

**Items use Effects for ALL interactions**:
- `on_pickup`: Effects executed when GET succeeds
- `on_use`: Effects executed when USE_SLOT_N succeeds
- `on_drop`: Effects executed when DROP_SLOT_N succeeds

The universe compiler compiles each interaction once.
**Execution**: ItemActionHandler executes via CommandExecutor with ExecutionContext

### Action Space Integration

The three built-in item action types are
- `GET`: Pickup item at position (global action)
- `USE_SLOT_N`: Use item in slot N (per-slot action)
- `DROP_SLOT_N`: Drop item from slot N (per-slot action)

With `max_items_per_agent: 3` and no custom verbs, the inventory contributes seven actions.
- Action space adds: `GET`, `USE_SLOT_0`, `USE_SLOT_1`, `USE_SLOT_2`, `DROP_SLOT_0`, `DROP_SLOT_1`, `DROP_SLOT_2`
- Total: 7 item-related actions

---

## Common Patterns

### Pattern: Auto-Consume on Pickup

**Use Case**: Coins, quest items that auto-consume
```yaml
# doc-guard: skip
# A coin's interactions
interactions:
  on_pickup:
    - modify: "money"
      value: "money + 0.1"
  on_use: []    # No use action needed
  on_drop: []
  local_commands: []
  inventory_commands: []
```

### Pattern: Durability Degradation

**Use Case**: Tools, weapons, armor
```yaml
# doc-guard: skip
# A pickaxe's interactions (its profile declares `durability`)
interactions:
  on_pickup: []
  on_use:
    - modify: "item.durability"
      value: "item.durability - 5"
    - if: "item.durability > 0"
      then:
        - modify: "resources"
          value: "resources + 0.1"
      else: []
  on_drop: []
  local_commands: []
  inventory_commands: []
```

### Pattern: Charge Consumption

**Use Case**: Batteries, medical kits, scrolls
```yaml
# doc-guard: skip
# A battery's interactions (its profile declares `charges`)
interactions:
  on_pickup: []
  on_use:
    - if: "item.charges > 0"
      then:
        # The effect declaration sets the duration.
        # `target` and `intensity` are both required by `spawn_effect`.
        - spawn_effect: "powered"
          target: "target"   # the acting agent
          intensity: 1.0
        - modify: "item.charges"
          value: "item.charges - 1"
      else: []
  on_drop: []
  local_commands: []
  inventory_commands: []
```

### Pattern: Quality-Based Effects

**Use Case**: High-quality items more effective
```yaml
# doc-guard: skip
# A potion's interactions (its profile declares `quality`)
interactions:
  on_pickup: []
  on_use:
    - modify: "health"
      value: "health + (0.3 * item.quality)"
    # Quality 1.0 = +0.3, Quality 0.5 = +0.15
  on_drop: []
  local_commands: []
  inventory_commands: []
```

### Pattern: Temporary Spawn with No Respawn

**Use Case**: One-time pickups, quest items
```yaml
# Appearance config
- item_type: "quest_key"
  max_total: null
  when: null
  spawn_count: 1
  placement: {mode: random}
  schedule: null          # Never respawns
```

---

## Validation

### Compile-Time Validation

**Universe Compiler validates**:
1. Item type IDs unique
2. Every `item_profile` names an entry in `variables.item_profiles`
3. Effects commands well-formed
4. Appearance references existing item types

**Validation failures**:
- Duplicate item IDs → Error
- Missing or unknown `item_profile` → Error at the declaration
- Invalid Effects command → Error
- Appearance references unknown item type → Warning (skipped at runtime)

### Runtime Validation

**ItemManager enforces**:
1. Max items in world (capacity limit, per world)
2. Max items per agent (inventory limit)
3. Cooldown periods (prevent spam spawning)
4. VFS slot allocation (finite pool)

**Validation failures**:
- Spawn at capacity → Returns None (silent failure)
- Pickup with full inventory → Returns False (DENY_PICKUP)
- Use empty slot → Returns False (no-op)

---

## Performance Considerations

### VFS Slot Pool

**Fixed-size allocation**:
- Pre-allocate `item_capacity` arena rows per world
- Row recycling on despawn, within the item's own world
- O(1) allocation/deallocation using free set

**Recommendation**: Set `max_items_in_world` >= (num_item_types × spawn_count)

### Held Items Tick

**Both active AND held items tick**:
- Active items: On grid, visible
- Held items: In inventories, not visible
- Both age (duration_remaining decreases)

**Pedagogical Value**: Food spoils even when carried

### Respawn Timers

**Per-type timers, per world**:
- Only one respawn timer per item type in each world
- Multiple despawns → most recent sets timer
- O(num_item_types) timer checks per tick

---

## Migration from Legacy

For a 0.2.0 catalog, remove `tags`, declare `duration` and `cooldown` (use `null` where
omitted), and supply `[]` for each unused interaction list. Keep existing verbs and all their
effects. In a level appearance declaration, add `items: []` if the list was omitted. Add
`max_total: null` and `when: null` to rules that previously omitted those keys. Preserve
existing limits and conditions. For each item state variable, declare `expression: null`.
Replace `vfs_profile` on item types and `profile` on item variables with `item_profile`.
Keep the names in `variables.item_profiles`. Omit `semantic_type` on hidden variables.

---

## See Also

- **Effects Language**: `docs/config-schemas/effects.md` - Effects command reference
- **VFS Variables**: `docs/config-schemas/variables.md` - VFS profile configuration
- **Action Space**: `docs/config-schemas/enabled_actions.md` - Action space configuration
- **Implementation**: `src/townlet/items/` - Items system source code
- **Tests**: `tests/test_townlet/unit/items/` - Items unit tests
