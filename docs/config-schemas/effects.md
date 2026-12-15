# effects.yaml Configuration

> **⚠️ `delay` and `sample` have no command section.** The `for_each` collections
> (`all_agents`, `inventory_items`, an expression) are in the `for_each` command section below;
> `for_each: all_agents` is the surface for a declarative step over every agent of a world.
>
> **Time and position in effects.**
> One account for every command pipeline (effects, affordance interactions, item interactions):
> - **✅ Time: the bare `tick` variable**, the engine-written step counter. The effects
>   schema admits the engine's ambient names by bare name, exactly as VFS profile
>   expressions do. A declared clock (a global variable whose `expression` derives from
>   `tick`, e.g. `day_phase: "tick % 24"`) is read by its bare id like any global.
> - **❌ `temporal.*`** has no schema entry in a command pipeline and refuses at compile.
> - **❌ Context-bound functions** — every function whose `requires` names temporal history
>   (`lag`, `delta`, `moving_average`, `ema`, `rate_of_change`, `rising_edge`,
>   `falling_edge`) — **refuse at compile**, by one
>   predicate on the function registry: only the VFS profile evaluator keeps a history. Declare a variable
>   with `expression: "lag(energy, 1)"` in the pack-scope variables declaration and read
>   that variable from the command.
> - **✅ Position: `distance_to_affordance`, `in_range`, `direction_to_affordance`** evaluate
>   per agent. The environment hands every effect tick the agent positions, the deployed
>   affordance positions and the substrate. An undeployed affordance is at distance `inf`.
>   They measure with the substrate's declared `distance_metric` and boundary (the shortest
>   path around a `wrap` axis) and take no metric argument.
> - Inside an interaction pipeline (`affordances.yaml`, `items.yaml`) position reads still
>   raise at runtime: the affordance engine passes no positions, and the item handler passes
>   only agent positions (so `spawn_item position: self` from a carried item is its holder's).

> The [expression reference](expressions.md) lists the supported math functions.
> `sqrt` requires a nonnegative argument. `sin` and `cos` take radians.


---
## AI-Friendly Frontmatter

**Purpose**: Declarative effect definitions with command pipeline language for HAMLET simulation behavior

**When to Read**: Working with effects system, affordance interactions, item behaviors, temporal mechanics, or any state mutation logic

**AI-Friendly Summary**:
The Effects System is HAMLET's foundational command pipeline language for all simulation behavior. It provides declarative, reusable effect definitions (buffs/debuffs) that attach to agents, items, affordances, or global world state. Each effect has lifecycle hooks (on_spawn, on_tick, on_despawn, on_interrupt) that execute command pipelines for state mutation. Effects support four reapply policies (stack, renew, merge, replace) and use VFS expression language for all value computations. Commands include modify, spawn_effect, spawn_item, if/else conditionals, and for_each loops. All commands are compile-time validated for path correctness and type safety. Effects are the bedrock of World Compiler (T0 Pillar 3) - bars, VFS, cascades, items, and affordances all use effects for mutation logic.

**Reading Strategy**:
- **Quick Reference**: Jump to "Field Reference" for specific field documentation
- **Examples**: See "Effect Examples" section for real patterns
- **Command Types**: Read "Command Pipeline Language" for all available operations
- **First-Time Users**: Read "Overview" → "File Structure" → "Reapply Policies" → "Command Language" → "Examples"

**Related Documents**:
- `docs/config-schemas/variables.md` - VFS variable definitions
- `docs/config-schemas/affordances.md` - Affordance configuration (uses effects)
- `docs/config-schemas/expressions.md` - Expression language

---

**Scope**: Optional pack-scope effects declaration, conventionally `<config_pack>/effects.yaml`.
The bare `effect_definitions` shape is recognized by content; fragments may live in nested
`.yaml`/`.yml` documents. Effect identifiers must be unique across the scope, with both origins
reported on collision. See [declaration discovery](declarations.md).

**Status**: Phase 3 Complete + Phase 4 Command Extensions Implemented

**Pattern**: Effects is the foundational command language for ALL simulation behavior. All behavioral parameters must be explicitly specified (no-defaults principle) to ensure reproducibility.

---

## Overview

The Effects System is HAMLET's declarative command pipeline language that provides a unified way to express all simulation behavior: affordance interactions, item dynamics, temporal changes and agent state mutations.

### What Are Effects?

Effects are **reusable, time-limited modifications** to entity state - similar to buffs and debuffs in games like World of Warcraft or status effects in tabletop RPGs. They:

- Attach to agents, items, affordances, or global world state
- Execute commands at lifecycle stages (spawn, tick, despawn)
- Have explicit duration (auto-despawn when timer expires)
- Support stacking policies (stack, renew, merge, replace)
- Are compiled once and reused many times

**Examples**:
- **Agent buffs**: "caffeinated" (energy regen), "inspired" (mood boost), "wet" (hygiene penalty)
- **Agent debuffs**: "poisoned" (health damage), "exhausted" (energy drain), "sick" (all stats reduced)
- **Item states**: "spoiled" (food decay), "rusty" (tool degradation), "enchanted" (bonus effects)
- **World state**: "nighttime" (global visibility modifier), "rush_hour" (affordance availability)

### Key Principles

1. **Reusable Effect Catalog**: Define effects once, reference by ID everywhere
2. **Command Pipeline Execution**: Ordered, explicit commands at lifecycle stages
3. **VFS Expression Language**: Pure functional expressions for all value computations
4. **Compile-Time Validation**: Type checking for paths, references, and expressions
5. **Scope-Aware Context**: Effects attach to global/agent/item/affordance with appropriate access
6. **No Hidden Defaults**: All parameters explicit (duration, intensity, policy)

### Architectural Position

Effects is the **bedrock** of the World Compiler (T0 Pillar 3):
- **Compiled First**: Before VFS, items and affordances
- **Used By All**: All other World components use effects for mutation logic
- **Type-Safe**: Expression ASTs compiled at load time, validated against VFS schema
- **GPU-Native**: Executes on GPU tensors via CommandExecutor

### Benefits

1. **Declarative Configuration**: Change simulation behavior without code changes
2. **Reproducibility**: Effects part of compiled world with provenance tracking
3. **Composability**: Mix and match effects across affordances, items, and agents
4. **Pedagogical Value**: Expose complex behaviors (stacking, merging, timing) as teaching moments
5. **Performance**: Pre-compiled expression ASTs, vectorized execution

---

## File Structure

This complete declaration gives each agent room for two simultaneous instances of
`focus`. Each instance lasts 20 ticks and is observable while active.

```yaml
effects:
  version: "1.0"
  traits: {}
  max_active_effects:
    global: 0
    agent: 2
    item: 0
    affordance: 0
  effect_definitions:
    - id: focus
      description: "Show a focus marker on the agent."
      scope: agent
      duration: 20
      reapply_policy: stack
      observable: true
      on_spawn: []
      on_tick: []
      on_despawn: []
      on_interrupt: []
```

**Required fields on each effect**
- `id`: Unique identifier for referencing this effect
- `scope`: Determines attachment point and available context
- `duration`: Lifecycle length (auto-despawn when reaches 0)
- `observable`: Whether the agent receives a token for a live instance
- `reapply_policy`: Behavior when same effect spawned on same target
- All command pipeline fields (`on_spawn`, `on_tick`, `on_despawn`, `on_interrupt`) must be present (can be empty lists)

**Optional fields on each effect**
- `description`: Documentation string

---

## Field Reference

### Top-Level Fields

#### `version` (string, REQUIRED)

**Type**: `str`
**Required**: Yes
**Example**: `version: "1.0"`

Effects schema version. Always "1.0" for current implementation.

**Validation**: Must be "1.0"

#### `traits` (mapping, REQUIRED)

**Type**: `dict[str, list[str]]`
**Required**: Yes
**Example**: `traits: {protective: [shielded]}`

Maps a role name to the effect ids that play it; write `traits: {}` when the pack names none. An
effect's token carries its scope, duration, reapply policy and traits, not what its commands do,
so a trait is how two effects alike in those parameters but different in role reach a
`token_set` brain apart. Each trait is one learned vector, selected for an effect slot by the
token's `context_index`, and carried to another pack by its name. The rules (identifier names,
non-empty lists, entities of this family, fragments merging by trait name) are those of
[variables traits](variables.md#traits).

---

#### `max_active_effects` (mapping, required for a nonempty catalog)

When `effect_definitions` contains at least one effect, supply all four keys below.
Omit the map for `effect_definitions: []`. Each value is an integer from **0 through 64**
and limits how many instances can be active at once on **one target**. All effect ids
on the target share its limit, including hidden effects.

| Key | Target in one world | Effect slots reserved per observation |
| --- | --- | --- |
| `global` | The world itself | `global` |
| `agent` | One agent | `agent` × agents per world |
| `item` | One item row | `item` × item capacity |
| `affordance` | One affordance | `affordance` × affordance capacity |

Add the four contributions to get the observation's effect slot count. The
[example above](#file-structure) reserves two slots in a single-agent world, even
before anything spawns. Only observable instances populate those slots.

Use zero for a scope with no spawns. An authored `spawn_effect` into a zero-capacity
scope fails compilation with `EFFECT-SPAWN-CAPACITY` at that budget, naming the
effect and spawn site. A value above 64 fails with `CONFIG_LIMIT_EXCEEDED`.

At runtime a full target refuses any spawn that would add an instance, including
`stack`. In the example, a third `focus` spawn before either instance expires leaves
both existing timers counting down as usual. The step records the refusal in `info["effect_spawn_refusals"]`
with the world, effect id, scope, target key, budget, live count and step. Other worlds
continue independently. Reapplying an existing effect with `renew`, `merge` or
`replace` needs no additional slot.

---

#### `effect_definitions` (list, REQUIRED)

**Type**: `list[EffectDefinition]`
**Required**: Yes (can be empty list)
**Example**: See "Effect Examples" section

List of effect definitions. Each effect is a reusable simulation behavior with lifecycle hooks.

---

### Effect Definition Fields

#### `id` (string, REQUIRED)

**Type**: `str`
**Required**: Yes
**Example**: `id: "energy_regen"`

Unique identifier for this effect. Used to spawn effects via `spawn_effect(effect_id=...)` or reference in affordance/item configs.

**Validation**:
- Must be unique across all effects in catalog
- Recommended naming: lowercase with underscores
- Must match regex: `^[a-z_][a-z0-9_]*$`

**Use Cases**:
- Affordances spawn effects when interacted with
- Items apply effects when used
- Other effects spawn secondary effects
- Cascades trigger conditional effects
- Temporal systems apply periodic effects

---

#### `description` (string, OPTIONAL)

**Type**: `str`
**Required**: No
**Example**: `description: "Regenerates energy over time"`

Human-readable description of effect behavior. Used for documentation and debugging.

**Best Practices**:
- Describe the observable behavior, not implementation details
- Mention key parameters (duration, intensity impact)
- Note any special interactions or side effects

---

#### `scope` (enum, REQUIRED)

**Type**: `"global" | "agent" | "item" | "affordance"`
**Required**: Yes
**Example**: `scope: agent`

Determines where the effect can attach and what context is available to commands.

**Scope Semantics**:

**`agent`** - Effect attaches to individual agents
- **Access**: variables (meters included) by bare id
- **Storage**: Per-agent effect list `[num_agents]`
- **Examples**: `energy_regen`, `poison`, `caffeinated`, `hungry`
- **Typical Duration**: 1-100 ticks

**`item`** - Effect attaches to item instances
- **Access**: the item's state as `item.<name>`; variables (meters included) by bare id (the item's world's agent)
- **Storage**: Per-item effect list `[num_items]`
- **Examples**: `item_decay`, `flaming`, `cursed`, `enchanted`
- **Typical Duration**: 10-1000 ticks (long-lived items)

**`global`** - Effect attaches to world state
- **Access**: variables (meters included) by bare id, all in its world (per-world isolation: a world has one agent)
- **Storage**: One effect list per world
- **Examples**: `day_cycle`, `nighttime`, `heatwave`, `rush_hour`
- **Typical Duration**: 100-10000 ticks (persistent world state)

**`affordance`** - Effect attaches to an affordance in its world
- **Access**: variables (meters included) by bare id in its world; no affordance-scope state (see Example 8)
- **Storage**: One effect list per (world, entity)
- **Examples**: `broken`, `locked`, `occupied`, `on_cooldown`
- **Typical Duration**: 5-50 ticks (temporary state changes)

**Every effect lives in one world.** The env batch is N independent single-agent worlds
(S1), and an effect instance belongs to exactly one of them:

- an **agent**-scoped effect lives in its agent's world, an **item**-scoped one in its item's
  world (a spawn naming an agent or item of another world is refused: worlds are independent);
- a **global**- or **affordance**-scoped effect lives in the world whose event spawned it (the
  interaction, item verb or effect cascade that ran `spawn_effect`). Each world that triggers
  it gets its own instance, its own reapply policy (`renew`/`merge`/`stack`/`replace` act per
  world), its own duration and its own delayed work;
- a spawner bound to no world (none exists in a pack today: there is no level-start spawner;
  only direct engine or test callers build one) spawns **one instance per live world**.

Everything an effect does lands in its own world only: globals and agent variables, meters
included (bare `X`; an agent variable's write is its world's agent's row), `for_each: all_agents` (its world's agents —
under S1 the one agent), `spawn_item` (into its world) and sampling (`sample`, `uniform()`, `normal_dist()`, which draw from the
world's own random stream, seeded from the run seed, world and episode). A global- or
affordance-scoped effect reads and writes its world's agent by the same bare spellings an
agent-scoped effect uses (S1: a world has one agent). When a world's agent is done, that world's effects write
nothing (the env ticks effects under the live mask, as VTC rules are masked), so a persistent
global carries no posthumous advance into the next episode.

**Path Resolution** (one spelling per reference, the same in every consumer):
- `x`: a registry variable, read and written in the effect's world by its declared scope (a
  global is the world's value, an agent variable — a meter included — the world's agent's row)
- `item.<name>`: the state of the item the pipeline is bound to (an item-scoped effect, an item
  interaction, a `for_each: inventory_items` element); refused where no item is bound. An item
  interaction reads its item type's `item_profile` only. An item-scoped effect's or an inventory
  element's item is chosen at run time, so it reads only state every item profile declares with
  one type (the intersection); a name some profile lacks refuses at compile, naming the profiles
  that declare it.
- A variable may not take a reserved name (`tick`, `agent_id`, `intensity`, `elapsed_ticks`,
  `duration_remaining`): it refuses at its declaration line. `tick` and `agent_id` are read-only
  engine names; a write to either refuses ("the engine name, which is no state a write can change").
- `delay` needs a substrate that keeps time (`stratum.temporal_support: enabled`) in every
  pipeline, interactions and item hooks included; otherwise it refuses at the command's line.
  It does not need an effects declaration: a custom action, an affordance or an item can delay
  in a pack that declares no effects. See [delayed work](#delayed-work) for when a pending block
  is dropped instead of run.
- `tick`, and the effect's locals `intensity`, `elapsed_ticks`, `duration_remaining`
- Every other spelling (`bar.x`, `vfs.x`, `global.vfs.x`, `target.vfs.x`, `self.vfs.x`, `target.bar.m`,
  `self.bar.m`, `temporal.*`, `env.*`) refuses at compile, naming the one to write

---

#### `duration`

Every effect declares its duration in ticks. Write a positive YAML integer such as
`duration: 20` or quote an [expression](expressions.md) such as
`duration: "where(intensity >= 2.0, 12, 6)"`. The latter lasts 12 ticks when the
incoming intensity is at least 2 and 6 ticks otherwise. There is no seconds unit.

The runtime evaluates an expression **once per admitted spawn**, before any hook runs.
It reads the target's world, including that world's agent variables and the incoming
`intensity`. An item effect can also read the bound item's shared state, for example
`duration: "where(item.condition > 50.0, 8, 4)"`. The counters `elapsed_ticks` and
`duration_remaining` are unavailable here. A masked or over-budget spawn never
evaluates the duration expression.

The count must fit a positive signed 64-bit integer. A YAML literal must be an integer.
An expression may yield an exactly integral float such as `2.0`. Float expressions use
the usual float32 precision. The timer never rounds or truncates the evaluated result.
A zero, negative, fractional, nonfinite, out-of-range or nonnumeric
result on a live spawn raises `ExpressionDomainError` with the effect id, source line
and world. Syntax errors and unavailable names fail at compile time.

On spawn, both total and remaining ticks take this count and `elapsed_ticks` starts at zero.
Each effects tick runs `on_tick`, reduces the remaining count by one, and increases
`elapsed_ticks` by one. When the count reaches zero, `on_despawn` runs and the instance
leaves. A duration of one therefore allows one `on_tick` execution.

- `stack` gives each instance its own count.
- `renew` evaluates the duration again with the incoming intensity. It replaces both
  counts and preserves the instance, its original intensity and its elapsed ticks.
  It runs no lifecycle hooks.
- `merge` adds intensity to the live instance and keeps its timer without evaluating duration.
- `replace` evaluates the new duration before interrupting the old instance. An invalid
  count leaves the old instance intact.

**Episode boundary**: effects are episode-scoped. `env.reset()` discards them before anything
in the new episode can spawn: every global, agent, item and affordance effect is discarded,
all pending delayed (`delay`) work is dropped (see [delayed work](#delayed-work)), the delay
clock returns to tick 0 and instance ids restart at 0. This is a hard clear: no `on_despawn` or `on_interrupt` runs, because
meters and episode-scoped VFS state have already been re-initialised and a hook would write into
the new episode. An instance never carries over. A legitimately re-spawned effect is one that a
spawn path re-creates after the reset (an interaction, a cascade, or a `delay` block scheduled in
the new episode); it starts fresh, with full `duration` and `elapsed_ticks = 0`. There is no
`on_reset` hook, so an effect cannot be declared live at tick 0.

#### Delayed work

The tick count must be an integer expression. A scalar variable is read as float32,
even if its formula is an integer literal. To choose a delay using a scalar, return
integers on both branches, for example `delay: "where(energy > 0.0, 2, 0)"`.

A `delay` block, from any pipeline, waits in the environment's schedule and runs at its due
tick, before effects tick that tick; a zero-delay block runs later in the same tick. It runs
with the context it was scheduled in, narrowed to the worlds still live. A pending block is
**dropped, never run**, when:

- **the episode ends** first: every pending block is dropped at the boundary, so a `delay: 5`
  scheduled four ticks before the episode's end never runs, in this episode or the next (a
  checkpoint is taken only at a completed boundary, so none crosses one either);
- **its agent dies**: an agent that reaches a terminal loses its pending agent-scoped work;
- **its item despawns**: an item's pending work goes with it;
- **its effect leaves**: cancelling, replacing or despawning an effect instance drops the work
  that instance scheduled, and no other instance's.

Nothing else drops a pending block.

A delay is measured from the tick its command runs, in every list: an effect hook's, a custom
action's, an item's, an instant interaction's, and each `per_tick` and `on_completion` firing
of a multi-tick interaction. A `delay: 2` in the `per_tick` list of a three-tick interaction
schedules three blocks, each due two ticks after the tick it was scheduled on. `tick` reads the same clock
in every list.

**Validation**: a non-negative integer, at most 1000 ticks

---

#### `intensity` on the spawn command

Each `spawn_effect` command must supply a finite float32 intensity, such as
`intensity: 1.0`. The effect definition can read that value in its duration expression.

**Usage in Commands**:
```yaml
# doc-guard: skip
on_tick:
  - modify: energy
    value: "energy + (0.05 * intensity)"  # intensity is available as variable
```

**Typical Patterns**:
- **Scaling Effects**: Multiply all value changes by intensity
- **Threshold Effects**: Use intensity in conditionals (`if intensity > 2.0 then ...`)
- **Diminishing Returns**: `sqrt(intensity)` or `log(1 + intensity)`

**Interaction with Reapply Policies**:
- `stack`: Each instance has own intensity (can differ)
- `renew`: Keeps the existing intensity for lifecycle commands
- `merge`: `intensity += new_intensity` (cumulative stacking)
- `replace`: Old intensity discarded, new intensity used

---

#### `reapply_policy` (enum, REQUIRED)

**Type**: `"stack" | "renew" | "merge" | "replace"`
**Required**: Yes
**Example**: `reapply_policy: renew`

Determines behavior when `spawn_effect(effect_id)` is called on entity that already has this effect active.

**Policy Details**:

##### `stack` - Create Independent Instances

**Behavior**: Each application creates a new, independent effect instance

```yaml
reapply_policy: stack

# Timeline:
# A five-tick health_boost spawns on tick 1 and again on tick 3.
# Each instance runs for five effects ticks.
# Result: Both instances tick independently, both execute commands
```

**Use Cases**:
- Food digestion cycles (each meal has own timer)
- Damage-over-time stacking (multiple poison sources)
- Buff stacking (multiple temporary stat boosts)

**Performance**: O(num_instances) - can create many instances if spammed

**Command Execution**: All instances execute their commands (effects compound!)

---

##### `renew` - Refresh Duration

Renewal refreshes the total and remaining tick counts on the same instance.

```yaml
reapply_policy: renew

# Timeline:
# A 20-tick energy_regen spawns on tick 1 and renews on tick 15.
# The same instance receives a fresh 20 ticks.
# Result: Single instance, timer extended
```

**Use Cases**:
- "Well fed" status (eating extends the buff)
- Regeneration effects (activity refreshes the healing)
- Temporary buffs that extend with repeated application

**Performance**: O(1) - always single instance

**Command Execution**: Single execution per tick (no compounding)

The duration expression reads the incoming intensity. Later hooks keep reading the
instance's original intensity.

---

##### `merge` - Increase Intensity

**Behavior**: Accumulate intensity, keep single instance

```yaml
reapply_policy: merge

# Timeline:
# A 20-tick poison starts at intensity 1.0.
# Another 0.5 brings the intensity to 1.5 and leaves the timer running.
# Result: Single instance, stronger effect
```

**Use Cases**:
- Cumulative drug dosage (multiple applications stack strength)
- Poison stacking (multiple sources increase damage rate)
- Debuff accumulation (repeated failures worsen penalty)

**Performance**: O(1) - always single instance

**Command Execution**: Single execution per tick, but with higher intensity (commands scale by intensity)

**Best Practice**: Use `intensity` in expressions for proper scaling:
```yaml
# doc-guard: skip
on_tick:
  - modify: health
    value: "health - (0.02 * intensity)"  # Scales with merges
```

---

##### `replace` - Clear Old, Spawn New

**Behavior**: Cancel the existing instance's delayed work, interrupt it (execute its `on_interrupt`; `on_despawn` does not run), remove it, then spawn a new instance (execute `on_spawn`)

```yaml
reapply_policy: replace

# Timeline:
# A ten-tick currently_eating starts on tick 1.
# Reapplying on tick 5 interrupts it and creates a fresh ten-tick instance.
# Result: Only newest instance exists
```

**Use Cases**:
- "Currently doing X" status (only one action at a time)
- Replacing buffs (new overwrites old completely)
- State transitions (entering new state exits previous)

**Performance**: O(1) - always single instance

**Command Execution**: Old effect's `on_interrupt` executes, new effect's `on_spawn` executes. The old
effect's `on_despawn` does not run: put cleanup that must also run on replacement in `on_interrupt`.

---

#### `observable` (bool, REQUIRED)

**Type**: `bool`
**Required**: Yes
**Example**: `observable: true`

Whether agents can observe this effect in their observations.

**True** - Effect visible to agent:
```yaml
observable: true
# Examples: "hungry", "wet", "caffeinated", "injured"
# Agent should know about these for decision-making
```

**False** - Effect hidden from agent:
```yaml
observable: false
# Examples: "in_trouble_at_work", "cursed", "monitored", "marked_for_promotion"
# Agent cannot directly observe, but may infer from consequences
```

The token carries the current instance's total duration and remaining fraction. A
renewal updates both. The compiler uses zero for the static duration feature of an
expression, since the value is unknown until spawn. A catalog containing an expression
adds one field to each compact effect row so replay retains the evaluated total.
The network's duration feature keeps its usual bounded log encoding.

With a `token_set` encoder and `slot_identity: none`, two observable effects can
be distinguished by duration alone only when both declare integer literals with
different encoded values. The compiler treats any duration expression, even
`"10"`, as potentially matching another timer. Scope, reapply policy and traits
also distinguish effects. If the effects have different identities but play the
same role, `slot_identity: learned` gives each catalog entry its own embedding.

**Pedagogical Value**: Hidden effects teach agents to infer latent state from consequences (e.g., "Why is my boss mad? Oh, I must be in trouble")

---

#### `on_spawn` (list[CommandConfig], REQUIRED)

**Type**: `list[CommandConfig]`
**Required**: Yes (can be empty list)
**Example**:
```yaml
# doc-guard: skip
on_spawn:
  - modify: health
    value: "health + 0.2"
```

Command pipeline executed **immediately** when effect spawned. Executes before first tick.

**Execution Order**:
1. Effect instance created
2. `on_spawn` commands execute
3. Effect added to active effects
4. (Later) `on_tick` commands execute each step

**Typical Uses**:
- Instant stat changes (health boost, energy penalty)
- Set initial flags (`is_buffed = true`)
- Trigger secondary effects (`spawn_effect: "visual_glow"`)
- Initialization logic for complex effects

**Performance**: Executes once per spawn (not every tick)

**Empty List**: Valid pattern for effects with no spawn logic (all behavior in on_tick)

---

#### `on_tick` (list[CommandConfig], REQUIRED)

**Type**: `list[CommandConfig]`
**Required**: Yes (can be empty list)
**Example**:
```yaml
# doc-guard: skip
on_tick:
  - modify: energy
    value: "energy + (0.05 * intensity)"
```

Command pipeline executed **every tick** while effect active. Core effect behavior.

**Execution Order**:
1. `effect_manager.tick()` called (in `env.step()` after action execution)
2. For each active effect: execute `on_tick` commands
3. Decrement `duration_remaining`
4. If `duration_remaining == 0`, execute `on_despawn` and remove

**Typical Uses**:
- Regeneration/degeneration (bars change over time)
- Periodic checks (if conditions then trigger)
- State updates (modify VFS variables based on current state)
- Temporal logic (day/night cycles, time-based state changes)

**Performance**: Executes every tick for every active effect - keep command lists short!

**Empty List**: Valid for instant-only effects (all logic in `on_spawn`)

**Important**: Effects tick AFTER action execution, so they can react to current state.

---

#### `on_despawn` (list[CommandConfig], REQUIRED)

**Type**: `list[CommandConfig]`
**Required**: Yes (can be empty list)
**Example**:
```yaml
on_despawn:
  - modify: is_buffed
    value: false
```

Command pipeline executed **immediately** before an expiring effect is removed from active effects.

**Execution Trigger**: natural expiration only — `duration_remaining` reaches 0 during the tick.
Nothing else runs it:
- `reapply_policy: replace` runs the old instance's `on_interrupt` instead.
- The episode reset and an item leaving its row are hard clears: neither `on_despawn` nor
  `on_interrupt` runs (see `duration` above).

**Typical Uses**:
- Cleanup flags (`is_buffed = false`)
- Reversal of on_spawn changes (if not handled by duration naturally)
- Final effects (penalty for buff expiring, reward for surviving duration)
- Logging/analytics (record effect completion)

**Performance**: Executes once per despawn (not every tick)

**Empty List**: Valid pattern for effects with no cleanup logic

**Important**: `on_despawn` does **not** execute when an effect is interrupted. Cleanup that must run on
every removal belongs in both `on_despawn` and `on_interrupt`.

---

#### `on_interrupt` (list[CommandConfig], REQUIRED)

**Type**: `list[CommandConfig]`
**Required**: Yes (can be empty list)
**Example**:
```yaml
on_interrupt:
  - modify: interrupted
    value: true
```

Command pipeline executed when a reapplication interrupts an active instance.

**Execution Triggers**:
- `reapply_policy: replace` — the old instance is interrupted, then removed
- `reapply_policy: merge` — the existing instance is interrupted and kept, with the summed intensity

There is no cancel command, and entity death or removal does not run it (the episode reset and an
item leaving its row are hard clears). The remaining duration is read-only.

**Difference from on_despawn**:
- `on_despawn`: Executes ONLY on natural expiration
- `on_interrupt`: Executes ONLY when a `replace` or `merge` reapplication interrupts the instance

**Typical Uses**:
- Different cleanup for interrupted vs completed effects
- Penalties for premature termination
- Analytics (track interruption rate)

**Performance**: Executes once per interruption (not every tick)

**Empty List**: Most effects have empty on_interrupt (use on_despawn for all cleanup)

---

## Command Pipeline Language

Effects execute commands at lifecycle stages (on_spawn, on_tick, on_despawn, on_interrupt). Commands are typed, validated at compile-time, and executed on GPU tensors.

### Supported Command Types

**Implemented Commands**:
- ✅ `modify` - Set variable/bar value using expression
- ✅ `let` - Name a value for the commands after it in the same list
- ✅ `spawn_effect` - Spawn another effect
- ✅ `spawn_item` - Create item instance
- ✅ `if` - Conditional execution
- ✅ `for_each` - Iterate over collections

All command types are fully implemented and production-ready.

---

### `modify` Command

**Purpose**: Set target variable/bar to new value computed from expression

**Schema**:
```yaml
- modify: <path>
  value: <expression>
```

**Fields**:
- `modify` (string, REQUIRED): Path to target variable (e.g., `energy`, `is_night`)
- `value` (string, REQUIRED): Expression string evaluating to new value

**Path Resolution** (one spelling per reference):
- `energy`: the world's agent's energy meter (a bounded agent variable)
- `item.durability`: the bound item's durability (an item-scoped effect, an item interaction,
  an inventory loop element)
- `is_night`: a global variable, the world's value
- `mood`: an agent variable, the world's agent's row
- Every pipeline is bound to one world: an affordance or item interaction to its agent's, an
  effect to its own (see "Every effect lives in one world" above). It reads and writes that
  world's rows only, never the batch (S1: a world has one agent, so an agent variable or a
  meter names the same row from an agent-, item-, global- or affordance-scoped effect).
  Item-variable writes are gated by the item's own world under a masked `if`/`switch`, and
  `spawn_item` spawns into the pipeline's world.
- `tick` (bare): the engine step counter. `temporal.*` refuses at compile; a declared clock is
  a global variable read by its bare id.
- An old spelling (`bar.x`, `vfs.x`, `target.vfs.x`, `global.vfs.x`, `self.vfs.x`, `target.bar.m`,
  `self.bar.m`) refuses at compile with the one spelling to write, at `file:line`.

**Expression Language**:
Effects use HAMLET's VFS expression language (pure functional, type-safe):

**Operators**:
- Arithmetic: `+`, `-`, `*`, `/`, `%`, `**` (power)
- Comparison: `<`, `<=`, `>`, `>=`, `==`, `!=`
- Logical: `and`, `or`, `not`
- Conditional: `where(<test>, <a>, <b>)` or `if <test> then <a> else <b>` (a Python
  `<a> if <test> else <b>` does not parse)

**Functions**:
- `clamp(value, min, max)`: Clamp value to range
- `min(a, b)`: Minimum of two values
- `max(a, b)`: Maximum of two values
- `abs(x)`: Absolute value
- `sqrt(x)`: Square root
- `sin(x)`, `cos(x)`: Trigonometric functions

**Variables Available in Expressions**:
- `intensity`, `elapsed_ticks`, `duration_remaining`: the active effect's locals (an
  interaction has no active effect, so they refuse there)
- Variables (meters included) by bare id, the bound item's state as `item.<name>`

**Type Safety**:
- Expressions type-checked at compile-time
- Path must exist in VFS schema (validated by CommandCompiler)
- Expression return type must match target path type
- Type mismatches cause compilation errors (fail-fast)

**Write semantics** (2026-10-24, review F1):
- A write to an agent variable `X` (a meter included) is the pipeline's world's agent's row (per-world isolation); only a pipeline bound to
  no world (a direct engine or test caller) writes the whole batch, a scalar `value`
  broadcasting.
- Every write lands **in place** in the existing tensor. The variable is never rebound to a
  new tensor or a broadcast view, so a scalar `modify: X` followed by a
  row write to the same variable in the same tick changes only the target's row
  (world-less: `[0.3, 0.3, 0.3]` then `[0.3, 0.4, 0.3]`, never `[0.4, 0.4, 0.4]`). The executor
  checks after every command that no variable was rebound or left with a broadcast stride.
- Inside a masked `if`/`switch` branch (below) a batch write lands only on the agents
  the condition holds for, and a row write lands only if that agent's row is live.

**Examples**:

```yaml
# doc-guard: skip
# Simple increment: energy is bounded [0, 1], so the engine holds it to its
# bounds at `clamp_and_validate`, after the effects tick
- modify: energy
  value: "energy + 0.05"

# Clamp in the expression for a narrower range, an unbounded variable, or a
# later command in the same pipeline that reads the value
- modify: energy
  value: "clamp(energy + (0.05 * intensity), 0.0, 0.8)"

# Conditional modification
- modify: health
  value: "where(is_poisoned, health - 0.1, health)"

# Temporal logic (bare `tick`; `temporal.*` refuses in an effect)
- modify: is_night
  value: "tick % 24 >= 18"

# Complex computation
- modify: mood
  value: "clamp(mood + (sqrt(intensity) * 0.02), 0.0, 1.0)"
```

**Performance**:
- Expressions compiled to AST at world load time (one-time cost)
- AST evaluated on GPU tensors each execution (vectorized)
- Pre-compilation eliminates runtime parsing overhead

---

### `let` Command

**Purpose**: Name a value once and read it from the commands after it.

**Schema**:
```yaml
- let: <name>
  value: <expression>
```

**Fields**:
- `let` (string, REQUIRED): the name, spelled like an expression identifier
  (`[A-Za-z_][A-Za-z0-9_]*`, not a keyword)
- `value` (string, REQUIRED): an expression of type `float`, `int` or `bool`

**Semantics**:
- The value is evaluated **once, where the command stands**. A later write to a variable the
  value read does not change it.
- The commands after the `let` in the **same list** read the name bare, and so do the lists
  nested in them (`if` branches, `switch` cases, `for_each` bodies, `parallel` branches).
- The binding **ends with its list**. Each hook (`on_spawn`, `on_tick`, …) and each interaction
  stage (`on_start`, `per_tick`, `on_completion`) is a list of its own: `on_completion` does
  not see what `per_tick` bound, and an `on_start` binding is not there on a later tick. A
  `delay` block runs after its list has ended, so it sees no binding either.
- A `let` writes nothing: it is never stored, observed or checkpointed.

**Refused at compile**, at the command's `file:line`:
- reading the name before its `let`, after its list has ended, or in a `delay` block
- binding a name twice in one list or in a list nested in it
- a name a variable already has, or a name the engine binds (`tick`, `agent_id`, `self`,
  `target`, `intensity`, `elapsed_ticks`, `duration_remaining`)
- a `value` that is not a number or a bool
- a `let` that is itself a `parallel` branch (no command could read it)

**Example**:

```yaml
# Scale a benefit by a fatigue factor computed once, before any write
- let: eff
  value: "where(energy < 0.2, 0.5, 1.0)"
- modify: money
  value: "money + 22.5 * eff"
- modify: energy
  value: "energy - 0.3"
```

---

### `spawn_effect` Command

**Purpose**: Spawn another effect (cascading effects, secondary triggers)

**Schema**:
```yaml
- spawn_effect: <effect_id>
  target: <expression>      # Required: "self", "target", or an int expression over state
  intensity: <float>        # Required
```

**Fields**:
- `spawn_effect` (string, REQUIRED): Effect ID from catalog
- `target` (expression, REQUIRED): Target entity for new effect
- `intensity` (float, REQUIRED): Intensity multiplier for spawned effect

**Target Resolution**: `self` and `target` name what the pipeline binds.

| pipeline | `self` | `target` |
|---|---|---|
| agent-scoped effect | the effect's agent | the effect's agent |
| item-scoped effect | the effect's item | the effect's item |
| global- or affordance-scoped effect | nothing | nothing |
| affordance interaction | nothing | the interacting agent |
| item interaction (`on_pickup`, `on_use`, `on_drop`, local and inventory commands) | the item | the acting agent |
| custom action (`commands`) | nothing | the acting agent |
| inside `for_each` | unchanged | the loop's element (an item for `inventory_items`, else an agent) |

An agent-scoped effect must target a name bound to an agent, and an item-scoped one a name
bound to an item; a global-scoped effect lives in the spawning world and takes any bound name.
(No pipeline binds an affordance, so an affordance-scoped effect spawned on `self` or `target`
is keyed by an agent or item row: avoid it until an affordance spelling exists.) Anything else (a name bound to nothing, or to the wrong kind of entity, such as
`target: "self"` for an agent-scoped effect from an item's `on_use`) is refused at compile as
`[EFFECT-SPAWN-TARGET]`, at the command's `file:line`, naming the spelling to write. An
`agent_ref` or `item_ref` target expression is held to the same rule.
- Expression: an `int` expression that reads state (e.g. `slot`), evaluated when
  the command runs; the entity it names must be in the pipeline's world.
- A constant target (`0`, `3`, `1 + 1`: an expression that reads no state) is refused at
  compile as `[EFFECT-SPAWN-TARGET]`, at the command's `file:line`. A row is one world's
  entity (an agent row is its world, an item row belongs to one world), so a constant is
  another world's entity in every world but one (S1). An affordance's spawn may only target
  `target` (its interacting agent): that is the one spawn target its token identity represents.

**Use Cases**:
- **Chained Effects**: Poisoned → spawn "nauseous" after 5 ticks
- **Secondary Effects**: Eating food → spawn "digesting" effect
- **Conditional Triggers**: If health < 0.2 → spawn "critical_condition"
- **Visual Effects**: Buff applied → spawn "visual_glow" effect

**Examples**:

```yaml
# doc-guard: skip
# Simple cascade, in an agent-scoped effect's on_spawn: poison causes nausea
- spawn_effect: "nauseous"
  target: "self"
  intensity: 1.0

# Conditional spawn, in an on_tick: low energy triggers weakness
- if: "energy < 0.2"
  then:
    - spawn_effect: "weakness"
      target: "self"
      intensity: 2.0
  else: []
```

A spawn's `intensity` is a literal float: it cannot be an expression, so a spawn cannot
scale with the spawning effect's own `intensity`.

**Validation**:
- Effect ID must exist in catalog (compile-time check)
- Target expression must evaluate to valid entity
- A spawn cycle that cannot stop is refused at compile as `[EFFECT-SPAWN-CYCLE]`, at the
  `file:line` of its first edge, naming its members in order (see below).

**Spawn cycles**: an effect whose `on_spawn` runs `spawn_effect` unconditionally (at the top of
the list, or in a `parallel` branch) has an edge to the effect it spawns. Re-applying an effect
whose `reapply_policy` is `stack` or `replace` runs its `on_spawn` again; `merge` runs only
`on_interrupt`, and `renew` runs nothing. A cycle of such edges in which every member stacks or
replaces never stops by itself: in one instant it fills `max_active_effects` or raises at the
cascade depth limit (10 nested spawns), whichever comes first, so a budget edit would turn one
into the other. The compiler refuses it across the whole catalog, whatever spawns it. To keep the
loop, delay an edge (`delay`), give a member `reapply_policy: merge` or `renew`, or put an edge
under a condition (`if`, `switch`, `for_each`).

A cycle under a condition compiles, so it can still reach the depth limit when its condition
holds on every pass. The step then raises, naming the world, the depth, the `on_spawn` chain and
its cycle: the run fails; no world goes on with the cascade cut short.

**Performance**:
- Spawning creates new effect instance (O(1) operation)
- Reapply policy of spawned effect determines behavior

---

### `spawn_item` Command

**Purpose**: Create item instances in the world (loot drops, crafting, resource generation)

**Schema** (every field required):
```yaml
- spawn_item: <item_type_id>
  position: self | target | random
  quantity: <int >= 1>
```

**Fields**:
- `spawn_item` (string, REQUIRED): Item type ID from the item catalog
- `position` (string, REQUIRED): `self` or `target` (that entity's cell; a carried item's is
  its holder's), or `random` (a free cell found from `self`'s position). The name must bind
  an entity in the pipeline (see the table under `spawn_effect`): `self`/`random` from an
  affordance interaction or a global-scoped effect, and `target` from a global-scoped effect,
  are refused at compile as `[COMMAND-ENTITY]`.
- `quantity` (int ≥ 1, REQUIRED): number of items placed by one execution of the command;
  each finds its own spawn location. An item arena at capacity places fewer, silently.
- No `initial_state`: an authored override map is refused as an extra field, because
  compile-time write authorization cannot see one. A spawned item starts from its VFS
  profile's declared initial values; change them afterwards with `modify` on the item.

**Examples**:

```yaml
# Drop loot on death
- id: "enemy_death"
  on_despawn:
    - spawn_item: "gold_coin"
      position: target
      quantity: 3

# Periodic resource generation
- id: "apple_tree"
  on_tick:
    - if: "tick % 100 == 0"
      then:
        - spawn_item: "apple"
          position: random
          quantity: 1
      else: []
```

**Validation**:
- `quantity` is required; a missing or null one refuses at parse
- Item type must exist in the item catalog
- `spawn_item` has no per-agent row: inside an `if`/`switch` branch that holds for only
  some agents it is refused at runtime (see `if`)

---

### `if` Command

**Purpose**: Conditional command execution based on runtime state

**Schema**:
```yaml
- if: <boolean_expression>
  then:
    - <command>
    - <command>
  else:
    - <command>
```

**Fields**:
- `if` (expression, REQUIRED): Boolean expression (condition)
- `then` (list[Command], REQUIRED): Commands to execute if true
- `else` (list[Command], REQUIRED): Commands to execute if false; write `else: []` for none

**Condition Expressions**:
Must evaluate to boolean type. Use comparison operators and logical combinators.

**Semantics — masked execution** (2026-10-24, review F2): the condition is evaluated
**per agent**, and each branch runs with its side of the condition as a **write mask**.
One keyword, one meaning: the command form of `if` agrees with the expression form
(`if c then a else b`, which is element-wise).

- A per-agent condition (`health < 0.5`, one bool per agent) runs `then` for the
  agents it holds for and `else` for the agents it does not — both branches may run in
  the same tick, each on its own agents. Nothing is reduced with `any()`/`all()`.
- Inside a masked branch, a batch write (`modify: energy`) lands only on the live
  agents; a row write (`energy`, an agent variable `X`)
  lands only if that agent's row is live; an agent-scoped `spawn_effect` spawns only if
  its target agent's row is live. A nested `if` intersects its mask with the enclosing one.
- A scalar condition (`health < 0.5`, `intensity > 1.0`) is the degenerate
  mask: it holds for every agent or for none, so exactly one branch runs, unmasked.
- `then` runs to completion before `else`. Each agent's row is written by exactly one
  branch, so row-local expressions are unaffected, but an aggregate read in `else`
  (`mean(energy)`, a `for_each` over `all_agents`) sees `then`'s writes.
- A global variable has one row per world, so a per-agent mask is a per-world mask on it:
  a masked write lands in the live worlds only.
- Every other target has one world, and the mask is per world: an item variable lands if
  its item's world is live, `spawn_item` and a global- or affordance-scoped `spawn_effect`
  act in the pipeline's world if it is live, and a `delay`
  block carries the mask it was scheduled under. Only a 0-dimensional bar (no per-world
  row at all) needs the whole mask live, and is refused at runtime otherwise.

**Use Cases**:
- **Threshold Effects**: If health < 0.2, apply crisis penalties
- **State-Dependent Behavior**: If night, reduce visibility
- **Resource Checks**: If has currency, unlock premium effects
- **Conditional Spawning**: If poisoned, spawn nauseous effect

**Examples**:

```yaml
# doc-guard: skip
# Simple threshold check
- if: "energy < 0.2"
  then:
    - modify: in_crisis
      value: "true"
    - spawn_effect: "energy_crash"
      target: "self"
      intensity: 1.0
  else:
    - modify: in_crisis
      value: "false"

# Multiple conditions
- if: "energy < 0.2 and health < 0.3"
  then:
    - spawn_effect: "critical_condition"
      target: "self"
      intensity: 3.0
  else: []

# Nested conditionals
- if: "health < 0.5"
  then:
    - if: "health < 0.2"
      then:
        - spawn_effect: "near_death"
          target: "self"
          intensity: 1.0
      else:
        - spawn_effect: "injured"
          target: "self"
          intensity: 1.0
  else: []

# Time-based logic
- if: "tick % 24 >= 18"
  then:
    - modify: is_night
      value: "true"
  else:
    - modify: is_night
      value: "false"
```

**Validation**:
- Condition must be boolean type (compile-time check); at runtime it must be a scalar
  or one value per agent
- Both then and else branches type-checked and write-authorized, whichever runs
- Nested conditionals supported (arbitrary depth); masks intersect

**Performance**:
- Condition evaluated once per execution, over the whole batch
- A branch no agent is live for is skipped (every write under an empty mask is a no-op)
- Pre-compiled ASTs for condition and branches

---

### `switch` Command

**Purpose**: Select one of several command lists by equality against a selector

**Schema**:
```yaml
- switch: <expression>
  cases:
    - when: <expression>
      do:
        - <command>
    - when: <expression>
      do:
        - <command>
  default:
    - <command>
```

**Fields**:
- `switch` (expression, REQUIRED): Selector value
- `cases` (list, REQUIRED): Ordered `when`/`do` pairs; `when` is compared to the selector
  with `==`
- `default` (list[Command], REQUIRED): Commands for a selector no case matched; `default: []`
  for none (at least one of `cases` and `default` must be non-empty)

**Semantics — masked first-match, per agent**: the same rule as `if`. The selector and
every `when` are evaluated over the batch; a case runs for the agents it matches that no
earlier case took, with that set as its write mask; `default` runs for the agents no case
took. A scalar selector is the degenerate mask (one case or the default runs, unmasked).
A string selector compares as a scalar. Cases run in authored order, then `default`; a
later case's aggregate reads see earlier cases' writes.

```yaml
# doc-guard: skip
# level per agent [1, 2, 3] → energy per agent [0.1, 0.2, 0.9]
- switch: "level"
  cases:
    - when: "1"
      do: [{modify: energy, value: "0.1"}]
    - when: "2"
      do: [{modify: energy, value: "0.2"}]
  default:
    - modify: energy
      value: "0.9"
```

The no-per-agent-row rule from `if` applies: an item, affordance, `spawn_item` or
`delay` target inside a case that holds for only some agents is refused at runtime.

---

### `for_each` Command

**Purpose**: Run a command list once per element of a collection, with `target` bound to it

**Schema**:
```yaml
- for_each: all_agents | inventory_items | <expression>
  do:
    - <command>           # an inventory_items element is the bound item (`item.<x>`)
```

**Fields**:
- `for_each` (string, REQUIRED): a collection name, or an expression evaluating to indices
- `do` (list[Command], REQUIRED): commands run once per element; for `inventory_items` the
  element is the bound item, read and written as `item.<x>`; for `all_agents` it is the
  world's one agent (per-world isolation), the same row a bare agent variable (a meter included) names anyway
- There is no iterator name: the element is `target` (or the bound item). An authored `as:` is
  refused as an extra field.

**Collections**:
- `all_agents`: every agent of the pipeline's world. Under S1 a world holds one agent, so
  this is that agent, the same row a bare agent variable (a meter included) names from any effect.
  It keeps its meaning when agents-per-world becomes a declared parameter.
- `inventory_items`: the attached agent's held items (item rows). Resolved from `self` as an
  agent, so it is refused at compile (`[COMMAND-ENTITY]`) wherever `self` is not an agent
  (item interactions, affordance interactions, item-, global- and affordance-scoped effects).
  No runtime pipeline serves the inventory yet, so it also raises from an agent-scoped effect.
- An `<expression>` collection names agent rows; every element must be an agent of the
  pipeline's world (refused at runtime otherwise: worlds are independent).
- `nearby_agents` (and its `radius`) is deleted: no other agent shares an agent's world, so it
  was always empty. Authoring it is refused at parse (`radius` is not a field).
- `active_effects` is refused at compile (`[EFFECT-COMPILE]`) in every pipeline. It would run the
  body on the agent's own row once per active effect on that agent, never on an effect: no command
  binds an effect. To act once per active instance, put the commands in that effect's own `on_tick`
  (or `on_spawn`/`on_despawn`) pipeline.

**Examples**:

```yaml
# doc-guard: skip
# Penalise the world's agent(s), from a global-scoped effect
- for_each: all_agents
  do:
    - modify: comfort
      value: "comfort - 0.1"
```

**Validation**:
- Body commands type-checked with `target` bound to the element's row kind
- No nested `for_each`; collections over 256 elements raise

**Performance**:
- Loops execute sequentially (not vectorized); keep collections small

---

## Effect Examples

Real examples demonstrating common patterns and use cases:

### Example 1: Energy Regeneration (RENEW Policy)

```yaml
# doc-guard: skip
- id: "energy_regen"
  description: "Regenerates energy over time, timer refreshes when reapplied"
  scope: agent
  duration: 20
  reapply_policy: renew
  observable: true

  on_spawn: []

  on_tick:
    - modify: energy
      value: "clamp(energy + (0.05 * intensity), 0.0, 1.0)"

  on_despawn: []
  on_interrupt: []
```

**Behavior**:
- Regenerates 5% energy per tick for 20 ticks
- If reapplied while active, resets duration to 20 (extends buff)
- Observable by agent (shows as "energy_regen" status)
- No spawn/despawn logic (all behavior in on_tick)

**Use Case**: Food consumption grants sustained energy recovery

**Key Pattern**: RENEW policy for single-instance buffs that extend on reapplication

---

### Example 2: Instant Health Boost (STACK Policy)

```yaml
# doc-guard: skip
- id: "health_boost"
  description: "Instant health restoration, multiple uses stack"
  scope: agent
  duration: 1
  reapply_policy: stack
  observable: true

  on_spawn:
    - modify: health
      value: "clamp(health + (0.2 * intensity), 0.0, 1.0)"

  on_tick: []
  on_despawn: []
  on_interrupt: []
```

**Behavior**:
- Instant +20% health when spawned
- The first effects tick expires the instance. Its `on_tick` list is empty.
- Each application stacks (multiple boosts possible)
- All logic in on_spawn (instant effect pattern)

**Use Case**: Consumable healing items (each use gives separate heal)

**Key Pattern**: Duration 1 + on_spawn logic for instant effects

---

### Example 3: Poison (MERGE Policy)

```yaml
# doc-guard: skip
- id: "poison"
  description: "Deals damage over time, intensity stacks when reapplied"
  scope: agent
  duration: 20
  reapply_policy: merge
  observable: true

  on_spawn: []

  on_tick:
    - modify: health
      value: "clamp(health - (0.02 * intensity), 0.0, 1.0)"

  on_despawn: []
  on_interrupt: []
```

**Behavior**:
- Deals 2% health damage per tick
- If reapplied, intensity accumulates (1.0 → 1.5 → 2.0)
- Single instance with escalating damage
- Duration not affected by reapplication (keeps counting down)

**Use Case**: Multiple poison sources stack severity (not duration)

**Key Pattern**: MERGE policy + intensity scaling for accumulating debuffs

**Important**: Note how `intensity` scales the damage - crucial for MERGE policy!

---

### Example 4: Caffeinated Buff (Complex State Management)

```yaml
# doc-guard: skip
- id: "caffeinated"
  description: "Energy boost with crash effect on expiration"
  scope: agent
  duration: 30
  reapply_policy: renew
  observable: true

  on_spawn:
    - modify: is_caffeinated
      value: "true"
    - modify: energy
      value: "clamp(energy + 0.3, 0.0, 1.0)"

  on_tick:
    - modify: mood
      value: "clamp(mood + (0.01 * intensity), 0.0, 1.0)"

  on_despawn:
    - modify: is_caffeinated
      value: "false"
    - spawn_effect: "caffeine_crash"
      target: "self"
      intensity: 1.0

  on_interrupt:
    - modify: is_caffeinated
      value: "false"
```

**Behavior**:
- Instant energy boost on application
- Gradual mood improvement while active
- Sets VFS flag for other systems to check
- Spawns crash effect on natural expiration
- Cleans up flag even if interrupted

**Use Case**: Coffee consumption with realistic crash mechanics

**Key Pattern**: on_spawn (instant), on_tick (sustained), on_despawn (consequence)

---

### Example 5: Wet Effect (State + Conditional Logic)

```yaml
# doc-guard: skip
- id: "wet"
  description: "Reduces hygiene when wet, spawns cold if too long"
  scope: agent
  duration: 50
  reapply_policy: renew
  observable: true

  on_spawn:
    - modify: is_wet
      value: "true"

  on_tick:
    - modify: hygiene
      value: "clamp(hygiene - (0.01 * intensity), 0.0, 1.0)"
    - if: "elapsed_ticks > 30"
      then:
        - spawn_effect: "cold"
          target: "self"
          intensity: 1.0
      else: []

  on_despawn:
    - modify: is_wet
      value: "false"

  on_interrupt:
    - modify: is_wet
      value: "false"
```

**Behavior**:
- Sets wet flag, reduces hygiene over time
- If wet for >30 ticks, spawns cold effect
- Renew policy extends duration (stay wet longer if re-exposed)
- Cleanup handled in both on_despawn and on_interrupt

**Use Case**: Environmental effects with conditional escalation

**Key Pattern**: Conditional spawning based on effect lifetime

**Note**: Uses the effect local `elapsed_ticks` (bare; `effect.elapsed_ticks` refuses at compile) to track how long the effect has been active

---

### Example 6: Global Day/Night Cycle

```yaml
- id: "global_day_cycle"
  description: "Updates global day/night state based on time"
  scope: global
  duration: 10000
  reapply_policy: stack
  observable: false

  on_spawn: []

  on_tick:
    - modify: is_night
      value: "tick % 24 >= 18 or tick % 24 < 6"
    - modify: time_of_day
      value: "tick % 24"

  on_despawn: []
  on_interrupt: []
```

**Behavior**:
- Sets global `is_night` flag based on time-of-day
- Updates every tick from the engine `tick`
- Duration 10000 for long-lived world state effect
- Not observable (global state, not agent-specific status)

**Use Case**: Day/night state for the world whose event spawns it (no level-start spawner exists; each world that triggers it gets its own instance)

**Key Pattern**: Global scope + temporal expressions for world state

**Note**: Uses the bare `tick` for time-based logic and bare global ids for world state. A pack
with a declared clock variable (`expression: "tick % 24"`) can read that instead.

---

### Example 7: Item Decay (ITEM Scope)

```yaml
- id: "item_decay"
  description: "Food items spoil over time, become inedible"
  scope: item
  duration: 200
  reapply_policy: stack
  observable: false

  on_spawn: []

  on_tick:
    - modify: item.freshness
      value: "clamp(item.freshness - (0.005 * intensity), 0.0, 1.0)"
    - if: "item.freshness < 0.1"
      then:
        - modify: item.is_spoiled
          value: true
        - spawn_effect: "spoiled"
          target: "self"
          intensity: 1.0
      else: []

  on_despawn: []
  on_interrupt: []
```

**Behavior**:
- Reduces item freshness over time
- When freshness drops below 10%, marks as spoiled
- Spawns "spoiled" effect for additional consequences
- Stack policy allows multiple decay effects (compounding decay)

**Use Case**: Perishable food items in simulation

**Key Pattern**: Item scope + conditional state transitions

**Note**: Items have their own VFS variables (`item.<name>`)

---

### Example 8: Affordance State (not reachable from an effect)

An effect cannot read or write affordance state. There is no affordance-availability path
(the engine-side `affordance.X.available` store that nothing could reach was deleted on
2026-10-31) and no affordance-scoped variable path, so a pipeline that names either is refused
at compile (`[EFFECT-COMPILE]`, at the command's line). An affordance's availability is its
`available_when`. An affordance-scoped effect still lives in its world and runs its
pipelines there, reading and writing its world's agent by bare variable ids (meters included).

Affordance-scoped state (one row per affordance in each world, see
[variables.md](variables.md)) is written by an action's occupancy claim
(`claim_if_free` / `capacity_claim`) or by a transition rule.

---

### Example 9: Inspired Buff (Secondary Effect Spawn)

```yaml
# doc-guard: skip
- id: "inspired"
  description: "Boosts mood and spawns creativity effect"
  scope: agent
  duration: 40
  reapply_policy: replace
  observable: true

  on_spawn:
    - modify: mood
      value: "clamp(mood + 0.2, 0.0, 1.0)"
    - spawn_effect: "creative"
      target: "self"
      intensity: 1.5

  on_tick:
    - modify: mood
      value: "clamp(mood + (0.005 * intensity), 0.0, 1.0)"

  on_despawn:
    - modify: was_recently_inspired
      value: "true"

  on_interrupt: []
```

**Behavior**:
- Instant mood boost on spawn
- Spawns secondary "creative" effect with higher intensity
- Sustained mood gain while active
- Leaves flag when expires (for analytics or future effects)
- Replace policy: Only one inspiration at a time

**Use Case**: Art/music affordances grant inspiration with cascading benefits

**Key Pattern**: Effect spawning effects for complex behaviors

---

### Example 10: World Process (FOR_EACH over the world's agents)

```yaml
# doc-guard: skip
- id: "cold_snap"
  description: "A world-scale process that bites the world's agent each tick"
  scope: global
  duration: 20
  reapply_policy: renew
  observable: true

  on_spawn: []

  on_tick:
    - modify: temperature
      value: "temperature - 0.1"
    - for_each: all_agents
      do:
        - modify: health
          value: "clamp(health - (0.02 * intensity), 0.0, 1.0)"

  on_despawn: []
  on_interrupt: []
```

**Behavior**:
- Lives in the world whose event spawned it; each world that triggers it has its own
- Each tick lowers that world's `temperature` and bites that world's agent
- Renew policy refreshes the world's one instance

**Use Case**: Weather, seasons, world-scale hazards

---

## Compilation and Validation

Effects are compiled by the World Compiler as part of universe compilation:

### Compilation Pipeline

```
effects.yaml → EffectsConfig (Pydantic) → EffectCatalog (runtime) → EffectManager (execution)
     ↓                ↓                          ↓                           ↓
  Parse YAML    Validate schema          Compile commands             Execute commands
                Type-check paths        Pre-compile ASTs             Update GPU tensors
```

### Compile-Time Checks

**Schema Validation** (Pydantic):
- All required fields present
- Field types correct (int, float, string, enum)
- Enum values valid (scope, reapply_policy)
- List structures correct (on_spawn, on_tick, on_despawn, on_interrupt)

**Path Validation** (CommandCompiler):
- `modify` paths exist in VFS schema
- Paths accessible from effect scope
- Path types match expression return types

**Expression Validation** (ExpressionParser + TypeChecker):
- Expressions parse correctly (valid syntax)
- Types inferred correctly (type checker validates operations)
- Return type matches target path type
- Variables referenced exist in context (target, global, temporal, intensity)

**Reference Validation**:
- `spawn_effect` effect_id exists in catalog
- `spawn_item` item_type exists in item catalog
- Circular dependencies detected (effect A spawns B spawns A)

### Compilation Errors

**Invalid Path**:
```
TypeCheckError: Path 'invalid' not found in schema.
Available: ['energy', 'health', ...]
```

**Type Mismatch**:
```
TypeCheckError: Type mismatch for path 'energy':
expected float, got bool
```

**Expression Syntax Error**:
```
ParseError: Invalid expression syntax at position 15:
'energy +' (expected operand)
```

**Missing Effect Reference**:
```
ReferenceError: Effect 'nonexistent_effect' not found in catalog
(referenced in spawn_effect command)
```

### Performance Optimization

**Pre-Compilation**:
- Expression strings → AST at world load time (one-time cost)
- ASTs stored in CommandNode.value_ast (reused every execution)
- Eliminates runtime parsing overhead

**Vectorized Execution**:
- CommandExecutor evaluates ASTs on GPU tensors
- Entire batch of agents processed in parallel
- Single CUDA kernel for expression evaluation

**Scoped Collections**:
- Effects stored in scope-specific collections (agent_effects, global_effects, etc.)
- Prevents O(all_effects) searches for scoped operations
- Typical overhead: <1% of step time for 10-50 active effects

---

## Integration with Other Systems

### Affordances

Affordances spawn effects when interacted with:

```yaml
# affordances.yaml
affordances:
  - name: "BED"
    interactions:
      on_start:
        - spawn_effect: "energy_regen"
          target: "target"   # the interacting agent; `self` binds nothing here
          intensity: 1.5
```

**Integration**: AffordanceEngine validates `spawn_effect` references exist in EffectCatalog

### Items

Items apply effects when used/equipped/consumed:

```yaml
# items.yaml
items:
  item_types:
    - id: "healing_potion"
      interactions:
        on_use:
          - spawn_effect: "health_boost"
            target: "target"   # the acting agent; `self` is the item
            intensity: 2.0
```

**Integration**: Items use same command language as effects

### Declared variables

Effects read/write supported variables from the canonical pack-scope roster. Every
declaration states its access roles; an effect's write needs `writable_by: [engine]`.

```yaml
# doc-guard: skip
variables:
  version: '1.0'
  traits: {}
  item_profiles: []
  declarations:
  - id: is_caffeinated
    scope: agent
    type: bool
    lifetime: episode
    expression: null
    readable_by: [engine]
    writable_by: [engine]
    initial_value: false
    bounds: null
    exposed_to: []
```

See [variables](variables.md) for scope and consumer restrictions. A registered symbol
is not a promise that every effect execution context supports every scope.

---

## Best Practices

### Naming Conventions

**Effect IDs**:
- Lowercase with underscores: `energy_regen`, `health_boost`
- Descriptive of behavior, not source: `caffeinated` (not `drank_coffee`)
- Verb forms for actions: `regenerating`, `bleeding`
- Noun forms for states: `poisoned`, `buffed`, `cursed`

**Descriptions**:
- Active voice: "Regenerates energy over time" (not "Energy is regenerated")
- Mention key parameters: "Deals 2% health damage per tick"
- Note interactions: "Stacks with other poison sources"

### Duration Guidelines

**Instant Effects**: `duration: 1`
- All logic in `on_spawn`
- Empty `on_tick` and `on_despawn`
- Use for consumables, instant stat changes

**Short-Term Effects**: `duration: 5-20`
- Typical agent buffs/debuffs
- Food digestion, temporary stat boosts
- Balance: Long enough to matter, short enough to require reapplication

**Medium-Term Effects**: `duration: 50-200`
- Item decay, slow transformations
- Multi-tick processes (crafting, building)

**Long-Term Effects**: `duration: 500-5000`
- Global world state (day/night cycles)
- Persistent item enchantments
- Slow environmental changes

**Avoid**: Very short durations (<5) for on_tick effects (high overhead, little benefit)

### Intensity Patterns

**Linear Scaling** (simple, predictable):
```yaml
# doc-guard: skip
value: "energy + (0.05 * intensity)"
```

**Diminishing Returns** (prevents overpowering stacks):
```yaml
# doc-guard: skip
value: "energy + (0.05 * sqrt(intensity))"
```

**Threshold Effects** (discrete breakpoints):
```yaml
# doc-guard: skip
value: "energy + where(intensity > 2.0, 0.1, 0.05)"
```

**Avoid**: Hardcoded values that don't scale with intensity (breaks MERGE policy!)

### Reapply Policy Selection

**Use `stack` when**:
- Each application is independent (food digestion)
- Want cumulative effects (multiple damage sources)
- Duration should NOT reset

**Use `renew` when**:
- Want single instance with extended duration (buffs)
- Don't want intensity stacking (power cap)
- Encourage frequent reapplication (stay fed)

**Use `merge` when**:
- Want intensity stacking but single instance (poison)
- Severity should accumulate (cumulative dosage)
- Duration should NOT reset

**Use `replace` when**:
- Only one instance should exist (current action)
- Old effect should be interrupted (state transition)
- Want the old effect's `on_interrupt` to run as it is replaced

### Performance Optimization

**Minimize on_tick Commands**:
- Executes every tick for every active effect
- Keep command lists short (1-3 commands ideal)
- Complex logic should be in expressions, not multiple commands

**Use Clamping**:
- A bounded variable (a meter) is clamped to its declared `bounds` at `clamp_and_validate`,
  after the effects tick; a later command in the same pipeline can still read a value past
  them. Write `clamp(value, low, high)` where that matters, for a narrower range, or on an
  unbounded variable

**Batch Related Modifications**:
- Modify multiple bars in single effect rather than spawning multiple effects
- Reduces active effect count, improves cache locality

**Avoid Redundant Effects**:
- Don't spawn effects unnecessarily
- Use renew/merge policies to prevent duplicate instances

### Pedagogical Patterns

**"Interesting Failures"**:
- Low energy causing health damage (teaches resource management)
- Buff stacking leading to overpowered agents (teaches balance)
- Poison merging causing rapid death (teaches threat prioritization)

**Observable vs Hidden Effects**:
- Make causal effects observable (agent should know they're poisoned)
- Make latent states hidden (agent infers "boss is mad" from consequences)
- Teaches agents to model unobservable state from observations

**Reapply Policy Lessons**:
- Compare `stack` vs `renew` in curriculum
- Show emergent behavior from different policies
- Let students experiment with policy changes without code changes

---

## Troubleshooting

### Common Issues

**Q: Effect not executing commands**
- Verify effect spawned correctly (`effect_manager.get_all_active_effects()`)
- Check `duration_remaining > 0` (may have already expired)
- Ensure `effect_manager.tick()` called in env.step()
- Verify commands are in correct lifecycle hook (on_spawn vs on_tick)

**Q: Type check error for valid path**
- Check VFS schema includes the path (the canonical variables declaration)
- Verify path accessible from effect scope
- Ensure expression return type matches path type (bool vs float)

**Q: Effect spawned but not ticking**
- Check scope matches target entity
- Verify `current_step` passed to `tick()`
- Ensure `env_state` passed for context building

**Q: Intensity not scaling properly**
- Verify expressions multiply by `intensity` variable
- Check merge policy used if expecting intensity stacking
- Check the required intensity on the `spawn_effect` command.

**Q: Effects despawning too early/late**
- Check `duration` field matches intended tick count
- Verify `duration: 1` used for instant effects (common mistake: `duration: 0`)
- Remember tick occurs AFTER commands execute

### Validation Errors

**Missing Required Field**:
```yaml
# ERROR: Missing reapply_policy
- id: "energy_regen"
  scope: agent
  duration: 20
  # reapply_policy: renew  # REQUIRED!
```
**Fix**: Add `reapply_policy: <policy>` to every effect definition

**Invalid Scope**:
```yaml
# ERROR: Invalid scope value
- id: "buff"
  scope: "player"  # Should be: agent, item, global, or affordance
```
**Fix**: Use one of the four valid scope values

**Type Mismatch in Expression**:
```yaml
# doc-guard: skip
# ERROR: Boolean assigned to float path
- modify: energy  # Type: float
  value: "energy > 0.5"  # Returns: bool
```
**Fix**: Ensure expression returns correct type (`where(energy > 0.5, 1.0, 0.0)` for a conditional value)

**Path Not Found**:
```yaml
# doc-guard: skip
# ERROR: Path doesn't exist in VFS schema
- modify: mana      # If no variable `mana` is declared
  value: "0.5"
```
**Fix**: Add variable to VFS schema or correct path typo

---

## See Also

- **VFS Variables**: `docs/config-schemas/variables.md` - Variable system that effects modify
- **Affordances**: `docs/config-schemas/affordances.md` - How affordances spawn effects
- **Expression Language**: `docs/config-schemas/expressions.md` - Expression syntax and semantics
- **Training Config**: `docs/config-schemas/training.md` - How to run experiments with effects

---

**Status**: Phase 3 Complete + Phase 4 Command Extensions Implemented
**Version**: 1.0
**Last Updated**: 2025-11-21
