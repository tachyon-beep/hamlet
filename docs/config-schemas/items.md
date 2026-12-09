# Items Configuration

> ⚠️ **Restored to the live tree 2026-08-26 — stale in several load-bearing places. Tracked as `hamlet-6f27878731`.**
>
> Verified 2026-08-26: **no YAML snippet in this document parses as written**, and the required
> fields **`name`**, **`icon`** and **`tags`** are absent from the document's own field table.
>
> The filed ticket names three further defects:
> 1. Every `if` example uses a nested `{condition: ..., then: ...}` mapping. The real
>    `CommandConfig` DTO (`effects_config.py:100`) takes the expression as the **value of the
>    `if` key itself** and refuses the nested form.
> 2. The `item_profiles` examples show `{id, scope, type, initial_value, normalization}` at
>    *profile* level. The real `ItemVFSProfileConfig` is `{profile_name, variables: [...]}` with
>    per-variable `{name, type, initial_value, exposed_to}`.
> 3. Contrary to "Migration from Legacy", exposed item state appears in `variable_element`
>    tokens. Read the [variables schema](variables.md) for the current authoring contract.
>
> An author following this document hits a parse error that looks like a blocked capability
> rather than a doc bug.
>
> ✅ **The catalog-vs-appearance split documented here is REAL** (`raw_configs_v21.py:274-280`) —
> do not treat that part as suspect.


---
## AI-Friendly Frontmatter

**Purpose**: Items catalog schema for world objects that agents can pick up, use, and drop

**When to Read**: Working with Items system, inventory mechanics, consumables, collectibles, durables, or item-based interactions

**AI-Friendly Summary**:
Items are world objects that agents can interact with through GET, USE_SLOT_N, and DROP_SLOT_N actions. Each item type is defined in an experiment-level catalog (`items.yaml`) with VFS-backed state (durability, quality, etc.), Effects-based interactions (on_pickup/on_use/on_drop), and lifecycle properties (duration, cooldown). Level-specific appearance configs control spawn rules (count, interval, position). Items use fixed-size inventories per agent and support periodic respawning. The separation of catalog (experiment-level types) from appearance (level-specific spawning) enables curriculum progression without duplicating item definitions.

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
5. **Lifecycle Management**: Items can expire (duration), respawn (spawn_interval), and have cooldowns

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
    - id: string                    # Unique item type identifier
      exclusive: bool               # Required: true = a pickup lifts the item off the ground
      vfs_profile: string           # VFS profile ID (item scope)
      description: string           # Human-readable description (optional)
      duration: int | null          # Lifetime in ticks (null = permanent)
      cooldown: int | null          # Ticks before can respawn (null = no cooldown)
      interactions:
        on_pickup: CommandConfig[]  # Effects when picked up
        on_use: CommandConfig[]     # Effects when used (USE_SLOT_N)
        on_drop: CommandConfig[]    # Effects when dropped

  max_items_per_agent: int          # Inventory capacity (0-10)
  max_items_in_world: int           # Max concurrent items on the ground (0-1000)
```

**Item arena.** The number of item slots a universe can hold is
`max_items_in_world + max_items_per_agent × agents_per_world` (`token_spec.item_capacity`; one
agent per world until a shared-world count is declared). Either capacity alone may be 0:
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

**Items are per world** (owner ruling S1, 2026-10-25: the env batch is N independent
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
world given the same declarations, local inputs and item draws. When an item despawns its live item-scoped effects and their delayed work
are discarded with it (no hook runs: the item's state row is gone). A carried item's position,
for `spawn_item position: self` as for its observation token, is its holder's.

### 2. Items Appearance (Level-Specific)

**Scope**: Optional level-scope appearance declaration, conventionally
`<config_pack>/levels/<level_name>/items.yaml`. Its existing bare shape has `version` and an
`items` list. Appearance is a singleton per level: these ordered rules have no rule identifier,
so splitting it into multiple appearance declarations is refused.

Defines spawn rules for specific level.

```yaml
items_appearance:
  version: "1.0"

  items:
    - item_type: string               # Item type ID from catalog
      spawn_count: int                # Number to spawn at level start
      spawn_interval: int | null      # Ticks between respawns (null = no respawn)
      spawn_position: random | fixed  # Position strategy
```

---

## Catalog Configuration

### Items Catalog Schema

```yaml
items:
  version: "1.0"

  item_types:
    - id: "apple"
      vfs_profile: "food"
      description: "Restores energy when consumed"
      duration: null        # Permanent (doesn't expire)
      cooldown: null        # No cooldown
      interactions:
        on_pickup: []
        on_use:
          - modify: "bar.energy"
            value: "bar.energy + 0.3"
        on_drop: []

    - id: "medkit"
      vfs_profile: "medical"
      description: "Restores health, degrades with use"
      duration: 100         # Despawns after 100 ticks
      cooldown: 50          # Can't respawn for 50 ticks
      interactions:
        on_pickup: []
        on_use:
          - modify: "bar.health"
            value: "bar.health + 0.5"
          - modify: "item.durability"
            value: "item.durability - 10"
        on_drop: []

  max_items_per_agent: 3
  max_items_in_world: 10
```

### Field Reference: Item Type

#### Required Fields

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Unique item type identifier (lowercase, alphanumeric + underscores) |
| `exclusive` | bool | `true`: single holder — `GET` lifts the item off the ground into the holder's inventory, `DROP` puts it back. `false`: shared — the item stays on the ground while held. No default (No-Defaults Principle); a catalog without it fails to parse |
| `vfs_profile` | string | Named item profile from the canonical variables catalog |
| `interactions` | object | Item interaction commands (on_pickup, on_use, on_drop) |

#### Optional Fields

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `description` | string | null | Human-readable description (metadata only) |
| `duration` | int \| null | null | Item lifetime in ticks (null = permanent) |
| `cooldown` | int \| null | null | Ticks before can respawn after despawn (null = no cooldown) |

### Field Reference: Catalog Global

| Field | Type | Default | Constraints | Description |
|-------|------|---------|-------------|-------------|
| `max_items_per_agent` | int | required | 0-10 | Inventory capacity per agent; 0 = no inventory |
| `max_items_in_world` | int | required | 0-1000 | Max items on the ground simultaneously; 0 = nothing spawns |

Both may not be 0 while `item_types` is non-empty (see "Item arena" above).

### Validation Rules

1. **Unique IDs**: Item type IDs must be unique within catalog
2. **Lowercase IDs**: Item IDs must be lowercase alphanumeric + underscores
3. **VFS Profile Exists**: `vfs_profile` must reference existing item-scoped profile
4. **Duration Positive**: `duration` must be >= 1 if specified
5. **Cooldown Non-Negative**: `cooldown` must be >= 0 if specified

---

## Appearance Configuration

### Items Appearance Schema

```yaml
items_appearance:
  version: "1.0"

  items:
    - item_type: "apple"
      spawn_count: 3          # Spawn 3 apples at level start
      spawn_interval: 100     # Respawn every 100 ticks
      spawn_position: random

    - item_type: "medkit"
      spawn_count: 1
      spawn_interval: 200
      spawn_position: random

    - item_type: "coin"
      spawn_count: 5
      spawn_interval: null    # Only spawn at level start, no respawn
      spawn_position: random
```

### Field Reference: Appearance Rule

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `item_type` | string | (required) | Item type ID from catalog |
| `spawn_count` | int | 1 | Number to spawn at level start (0 = don't spawn) |
| `spawn_interval` | int \| null | null | Ticks between respawns (null = no periodic respawn) |
| `spawn_position` | enum | random | Position strategy: `random` or `fixed` |
| `when` | string \| null | null | Boolean expression gating spawn (e.g., `bar.energy > 0.5`) |
| `placement` | object | null | Advanced placement: `random` (default), `fixed` with `fixed_positions`, `grid` with `grid_spacing`, `scripted` with `script` events. See "Placement and substrates" below |
| `schedule` | object | null | Advanced scheduling: `periodic`, `time_window` (start_tick/end_tick), `poisson` (rate), `normal` (mean/std_dev) |
| `max_total` | int \| null | null | Maximum total spawns for this rule (caps all attempts) |

### Placement and substrates

Each world places its own items.

- `random` asks the substrate's own position initialization (`initialize_positions`), so it works
  on every substrate: 2-D/3-D grids, N-D grids, continuous spaces of any rank, and aspatial
  (position `()`).
- `fixed`, `grid` and `scripted` name grid **cells**, so they need a discrete grid substrate
  (`grid`, square or cubic, or `gridnd`). A cell has the grid's rank (`[x, y]` on a square grid,
  `[x, y, z]` on a cubic one, one coordinate per axis on `gridnd`) and must lie inside it. `grid`
  mode places on every cell whose coordinates are all multiples of `grid_spacing`, in the
  substrate's own cell order. Any other combination is refused at compile with
  `ITEM-PLACEMENT-SUBSTRATE` and the appearance declaration's `file:line`: a `fixed`/`grid`/
  `scripted` placement on a continuous or aspatial substrate, or a cell of the wrong rank or out
  of bounds.

Picking an item up uses the substrate's co-location rule (`is_on_position`): the exact cell on
a grid, within `interaction_radius` on a continuous space, always on aspatial. Continuous
wrap uses the shortest per-axis displacement, so items within reach across a seam can be picked up.

### Validation Rules

1. **Item Type Exists**: `item_type` must reference existing catalog item
2. **Spawn Count Non-Negative**: `spawn_count` must be >= 0
3. **Spawn Interval Positive**: `spawn_interval` must be >= 1 if specified
4. **Condition is Boolean and served**: `when` must read only the names listed below and type-check to bool; anything else is refused at compile time with `[ITEM-SPAWN-CONDITION]` and the rule's `file:line`

### Spawn Condition Examples

```yaml
# Weather-dependent spawn
items:
  - item_type: "rain_boots"
    spawn_count: 2
    spawn_position: random
    spawn_interval: 50
    when: "is_raining"

# Time-gated spawn: the engine clock is the global variable `tick`
  - item_type: "night_flower"
    spawn_count: 1
    spawn_position: random
    when: "tick % 1000 > 500"  # Only after halfway through the day

# State-based gate with boolean logic
  - item_type: "health_potion"
    spawn_count: 3
    spawn_interval: 25
    spawn_position: random
    when: "(bar.energy < 0.4) and danger_level >= 3"
```

Supported symbols (one spelling per reference, VFS round-2 S5): `bar.<meter>`, and the bare id of every global- or agent-scope registry variable, including the engine clock `tick`. There is no `temporal.*` namespace; `env.*`, `vfs.<id>`, `agent.vfs.<id>` and a bare meter name are refused at compile with the spelling to write; derive an hour or a season as a declared global expression variable and read it by its bare id. A pure expression variable a predicate reads is inlined, so the predicate sees it evaluated on the current state; a context-bound `tick`-lifetime one (its expression calls a history operator) refuses, because tick state resets before spawns run. A history operator (`lag`, `delta`, ...) in a predicate refuses at compile: a spawn keeps no history. An agent-scope read is the value of the world's own agent (world `w` holds agent `w`), so each world spawns or not on its own values. Predicates evaluate after the instant's expressions (at `reset()` and on every respawn), so an expression variable reads its evaluated value, never its declared literal. All standard comparison operators and boolean logic (`and`, `or`, `not`) are available via the expression language.

### Advanced Spawn Rules Examples

```yaml
# Fixed placement with max_total
- item_type: "apple"
  spawn_count: 2
  placement:
    mode: fixed
    fixed_positions: [[0, 0], [1, 1]]
  max_total: 2

# Grid placement every 3 cells
- item_type: "coin"
  spawn_count: 4
  placement:
    mode: grid
    grid_spacing: 3

# Scripted spawns at specific ticks
- item_type: "medkit"
  spawn_count: 2
  placement:
    mode: scripted
    script:
      - {tick: 5, position: [0, 0]}
      - {tick: 10, position: [2, 2]}

# Time-windowed + Poisson respawn
- item_type: "enemy"
  schedule:
    type: time_window
    start_tick: 100
    end_tick: 300
  placement:
    mode: random
  # respawns governed by poisson when timer fires
  # (set respawn timer via despawn handling)

# Normal-distributed respawn timing
- item_type: "rare_drop"
  schedule:
    type: normal
    mean: 200
    std_dev: 10
```

Notes:
- `placement` supersedes legacy `spawn_position`; `schedule` supersedes legacy `spawn_interval`.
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
- Contains spawn counts, intervals, positions
- Enables curriculum progression (L0: 1 apple, L1: 10 apples)
- Avoids duplicating item definitions

### Example: Curriculum Progression

**Catalog** (`configs/my_experiment/items.yaml`):
```yaml
items:
  version: "1.0"
  item_types:
    - id: "apple"
      vfs_profile: "food"
      interactions:
        on_use:
          - modify: "bar.energy"
            value: "bar.energy + 0.3"
  # ... other settings
```

**L0 Appearance** (`configs/my_experiment/levels/L0_minimal/items.yaml`):
```yaml
items_appearance:
  version: "1.0"
  items:
    - item_type: "apple"
      spawn_count: 1          # Sparse resources (hard)
      spawn_interval: null
```

**L1 Appearance** (`configs/my_experiment/levels/L1_abundant/items.yaml`):
```yaml
items_appearance:
  version: "1.0"
  items:
    - item_type: "apple"
      spawn_count: 10         # Abundant resources (easy)
      spawn_interval: 50      # Frequent respawns
```

Same item type, different difficulty tuning per level.

---

## Interactions

All item interactions use Effects command language. Commands are compiled at Universe Compiler stage and executed by CommandExecutor.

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

An item interaction has two entities: the world's agent (S1: one per world) and the item.

- The agent: meters as `bar.<name>`, agent and global variables by bare id
- The item: its state as `item.<name>`, from its item type's `vfs_profile` only (a name another
  profile declares refuses at compile, naming the profiles that declare it)
- `target.`/`self.` qualifiers and `vfs.` prefixes are refused at compile, naming the spelling to write

### Effects Command Reference

Items support all Effects commands:

**modify**: Mutate bar or VFS variable
```yaml
- modify: "bar.energy"
  value: "bar.energy + 0.3"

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
at the command's `file:line`, naming the one to write. `for_each: inventory_items` and
`for_each: active_effects` read `self` as an agent, so an item interaction refuses them
(`[COMMAND-ENTITY]`).

**spawn_item**: Spawn new item instance (e.g., broken tool drops scrap)
```yaml
- spawn_item: scrap_metal        # Item type ID, not a nested mapping.
  position: "self"      # the item's cell (its holder's, when carried)
```

**if**: Conditional execution
```yaml
- if:
    condition: "item.durability > 0"
    then:
      - modify: "bar.health"
        value: "bar.health + 0.5"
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
variables:
  version: '1.0'
  item_profiles: [durable]
  declarations:
  - id: durability
    scope: item
    profile: durable
    type: scalar
    lifetime: episode
    semantic_type: custom
    initial_value: 100.0
    exposed_to: [agent]
    normalization: {kind: minmax, min: 0.0, max: 100.0, clip: true}
```

Item state currently supports scalar/bool/reference literal values and episode lifetime.
Expressions, tensor/vector storage and other lifetimes are refused. Item catalog
`vfs_profile: durable` selects the named schema group; its state definitions use the same
variable model as registry state.

### Accessing Item State

**In item interactions** (on_pickup, on_use, on_drop):
```yaml
# Read item state
- if:
    condition: "item.durability > 0"
    then:
      - modify: "bar.health"
        value: "bar.health + 0.5"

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

Each item type specifies a `vfs_profile` field:

```yaml
item_types:
  - id: "torch"
    vfs_profile: "durable"    # References variables.item_profiles
```

**Multiple items can share profiles**:
```yaml
item_types:
  - id: "torch"
    vfs_profile: "durable"    # Uses durability profile
  - id: "hammer"
    vfs_profile: "durable"    # Uses same profile (different instances)
  - id: "apple"
    vfs_profile: "consumable" # Uses different profile
```

---

## Lifecycle

### Spawning

**Initial Spawn** (level start):
- ItemManager.spawn_initial_items() reads appearance config
- Spawns `spawn_count` items per type at random positions
- Allocates VFS slot, initializes VFS variables to defaults
- Item added to `active_items` registry

**Periodic Respawn** (during episode):
- When item despawns, timer set to `spawn_interval` ticks
- ItemManager.process_respawns() checks timers each tick
- Attempts spawn when timer expires
- Respawn may fail if at capacity or on cooldown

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
4. Set respawn timer if `spawn_interval` configured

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
- id: "apple"
  vfs_profile: "food"
  description: "Fresh apple, restores energy"
  duration: null        # Permanent until consumed
  cooldown: null
  interactions:
    on_pickup: []       # No effect on pickup
    on_use:
      - modify: "bar.energy"
        value: "bar.energy + 0.3"
      # Note: To actually remove from inventory, need custom consume logic
      # Phase 1-3: Items remain in inventory after use
    on_drop: []
```

**Appearance**:
```yaml
- item_type: "apple"
  spawn_count: 5
  spawn_interval: 100   # Respawn every 100 ticks
  spawn_position: random
```

**Canonical item state** (within the `variables` declaration):
```yaml
item_profiles: [food]
declarations:
  - id: freshness
    profile: food
    scope: item
    type: scalar
    lifetime: episode
    semantic_type: custom
    initial_value: 1.0
    exposed_to: []
    description: "Food freshness (1.0 = fresh, 0.0 = spoiled)"
```

---

### 2. Durable (Tool)

**Catalog**:
```yaml
- id: "torch"
  vfs_profile: "durable"
  description: "Light source, degrades with use"
  duration: 200         # Burns out after 200 ticks
  cooldown: 50
  interactions:
    on_pickup: []
    on_use:
      - modify: "item.durability"
        value: "item.durability - 5"
      - modify: "bar.mood"
        value: "bar.mood + 0.1"  # Light improves mood
      - if:
          condition: "item.durability <= 0"
          then:
            # sibling-key grammar: no `duration` key on CommandConfig
            - spawn_effect: "darkness"
              target: "target"   # the acting agent
              intensity: 1.0
    on_drop: []
```

**Appearance**:
```yaml
- item_type: "torch"
  spawn_count: 2
  spawn_interval: null  # Don't respawn (limited resource)
  spawn_position: random
```

**VFS Profile**:
```yaml
item_profiles:
  - id: "durable"
    scope: item
    type: scalar
    initial_value: 100.0
    description: "Item durability"
    normalization:
      kind: minmax
      min: 0.0
      max: 100.0
```

---

### 3. Collectible (Currency)

**Catalog**:
```yaml
- id: "coin"
  vfs_profile: "currency"
  description: "Gold coin, adds money on pickup"
  duration: null        # Permanent
  cooldown: null
  interactions:
    on_pickup:
      - modify: "bar.money"
        value: "bar.money + 0.1"  # Add 10 currency units
    on_use: []          # No use action (consumed on pickup)
    on_drop: []
```

**Appearance**:
```yaml
- item_type: "coin"
  spawn_count: 10
  spawn_interval: 50    # Respawn every 50 ticks
  spawn_position: random
```

**VFS Profile**:
```yaml
item_profiles:
  - id: "currency"
    scope: item
    type: scalar
    initial_value: 1.0
    description: "Coin value multiplier (for different denominations)"
```

---

### 4. Medical (Healing)

**Catalog**:
```yaml
- id: "medkit"
  vfs_profile: "medical"
  description: "Medical kit with limited charges"
  duration: 100         # Expires after 100 ticks
  cooldown: 50
  interactions:
    on_pickup: []
    on_use:
      - if:
          condition: "item.charges > 0"
          then:
            - modify: "bar.health"
              value: "bar.health + 0.5"
            - modify: "item.charges"
              value: "item.charges - 1"
          else:
            # sibling-key grammar: no `duration` key on CommandConfig
            - spawn_effect: "empty_medkit"
              target: "target"   # the acting agent
              intensity: 1.0
    on_drop: []
```

**Appearance**:
```yaml
- item_type: "medkit"
  spawn_count: 1
  spawn_interval: 200
  spawn_position: random
```

**VFS Profile**:
```yaml
item_profiles:
  - id: "medical"
    scope: item
    type: scalar
    initial_value: 3.0
    description: "Number of charges (uses) remaining"
    normalization:
      kind: minmax
      min: 0.0
      max: 5.0
```

---

### 5. Spoilable (Perishable Food)

**Catalog**:
```yaml
- id: "fresh_bread"
  vfs_profile: "perishable"
  description: "Fresh bread, spoils over time"
  duration: 50          # Spoils after 50 ticks
  cooldown: null
  interactions:
    on_pickup: []
    on_use:
      - if:
          condition: "item.freshness > 0.5"
          then:
            - modify: "bar.satiation"
              value: "bar.satiation + 0.4"
            - modify: "bar.mood"
              value: "bar.mood + 0.1"  # Fresh bread tastes good
          else:
            - modify: "bar.satiation"
              value: "bar.satiation + 0.2"  # Less filling when stale
            - modify: "bar.health"
              value: "bar.health - 0.1"  # Spoiled food hurts health
      - modify: "item.freshness"
        value: "item.freshness - 0.2"  # Degrades with each use
    on_drop: []
```

**Appearance**:
```yaml
- item_type: "fresh_bread"
  spawn_count: 3
  spawn_interval: 75
  spawn_position: random
```

**VFS Profile**:
```yaml
item_profiles:
  - id: "perishable"
    scope: item
    type: scalar
    initial_value: 1.0
    description: "Freshness level (1.0 = fresh, 0.0 = spoiled)"
    normalization:
      kind: minmax
      min: 0.0
      max: 1.0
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

**Compilation**: ItemManager compiles Effects at initialization using CommandCompiler
**Execution**: ItemActionHandler executes via CommandExecutor with ExecutionContext

### Action Space Integration

**Items add 3 action types**:
- `GET`: Pickup item at position (global action)
- `USE_SLOT_N`: Use item in slot N (per-slot action)
- `DROP_SLOT_N`: Drop item from slot N (per-slot action)

**Example**: With `max_items_per_agent: 3`:
- Action space adds: `GET`, `USE_SLOT_0`, `USE_SLOT_1`, `USE_SLOT_2`, `DROP_SLOT_0`, `DROP_SLOT_1`, `DROP_SLOT_2`
- Total: 7 item-related actions

---

## Common Patterns

### Pattern: Auto-Consume on Pickup

**Use Case**: Coins, quest items that auto-consume
```yaml
- id: "coin"
  interactions:
    on_pickup:
      - modify: "bar.money"
        value: "bar.money + 0.1"
    on_use: []    # No use action needed
```

### Pattern: Durability Degradation

**Use Case**: Tools, weapons, armor
```yaml
- id: "pickaxe"
  interactions:
    on_use:
      - modify: "item.durability"
        value: "item.durability - 5"
      - if:
          condition: "item.durability > 0"
          then:
            - modify: "bar.resources"
              value: "bar.resources + 0.1"
```

### Pattern: Charge Consumption

**Use Case**: Batteries, medical kits, scrolls
```yaml
- id: "battery"
  interactions:
    on_use:
      - if:
          condition: "item.charges > 0"
          then:
            # The effect declaration sets the duration.
            # `target` and `intensity` are both required by `spawn_effect`.
            - spawn_effect: "powered"
              target: "target"   # the acting agent
              intensity: 1.0
            - modify: "item.charges"
              value: "item.charges - 1"
```

### Pattern: Quality-Based Effects

**Use Case**: High-quality items more effective
```yaml
- id: "potion"
  interactions:
    on_use:
      - modify: "bar.health"
        value: "bar.health + (0.3 * item.quality)"
      # Quality 1.0 = +0.3, Quality 0.5 = +0.15
```

### Pattern: Temporary Spawn with No Respawn

**Use Case**: One-time pickups, quest items
```yaml
# Appearance config
- item_type: "quest_key"
  spawn_count: 1
  spawn_interval: null    # Never respawns
  spawn_position: random
```

---

## Validation

### Compile-Time Validation

**Universe Compiler validates**:
1. Item type IDs unique
2. VFS profiles exist (item scope)
3. Effects commands well-formed
4. Appearance references existing item types

**Validation failures**:
- Duplicate item IDs → Error
- Missing VFS profile → Error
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

**Phase 1-3 Limitations**:
- No custom item commands (only Effects: modify, spawn_effect, spawn_item, if)
- Items don't auto-consume on use (require explicit Effects to remove)
- No item-to-item interactions
- No item observations (agents can't see what's in inventory via obs)

**Future Phases**:
- Item observations (inventory composition visible)
- Crafting system (combine items)
- Item-to-item effects (poison apple damages nearby food)
- Item wear/repair system
- Item rarity/quality on spawn

---

## See Also

- **Effects Language**: `docs/config-schemas/effects.md` - Effects command reference
- **VFS Variables**: `docs/config-schemas/variables.md` - VFS profile configuration
- **Action Space**: `docs/config-schemas/enabled_actions.md` - Action space configuration
- **Implementation**: `src/townlet/items/` - Items system source code
- **Tests**: `tests/test_townlet/unit/items/` - Items unit tests
