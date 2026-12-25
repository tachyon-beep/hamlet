# effects.yaml Configuration

The `scope` of an **effect** selects the entity that owns the effect.
The location of a **variable** determines its scope.
See [groups](groups.md) for agent, item and affordance members and
[variables](variables.md) for world state. For items, see
[collection and placement commands](#collection-and-placement-commands),
[iteration](#for_each-command) and [removal](#remove_item-command).

> **Time and position in effects.**
> The following rules apply to effects, affordance interactions, custom actions and item programs.
> - **✅ Time: the bare `tick` variable**, the engine-written step counter. The effects
>   schema admits the engine's ambient names by bare name, exactly as VFS profile
>   expressions do. A declared clock (a global variable whose `expression` derives from
>   `tick`, e.g. `day_phase: "tick % 24"`) is read by its bare id like any global.
> - **❌ `temporal.*`** has no schema entry in a command pipeline and refuses at compile.
> - **❌ Context-bound functions** — every function whose `requires` names temporal history
>   (`lag`, `delta`, `moving_average`, `ema`, `rate_of_change`, `rising_edge`,
>   `falling_edge`) — **refuse at compile**, by one
>   predicate on the function registry: only the VFS profile evaluator keeps a history. Declare a variable
>   with `expression: "lag(energy, 1)"` in the agent group's `members` and read
>   that variable from the command.
> - **Position reads** use the current world’s agent positions, deployed affordances and substrate
>   in effect hooks, affordance interactions, item programs and custom action commands.
>   Use `distance_to_affordance("EAT", -1.0)` when some levels omit `EAT`.
>   `direction_to_affordance` takes a fallback vector with one component per position axis.
>   Without a fallback, both calls require a deployment in every applicable level.
>   `in_range` reads false where the affordance is absent.
>   See the [affordance functions](expressions.md#affordance).

> The [expression reference](expressions.md) lists the supported math functions.
> `sqrt` requires a nonnegative argument. `sin` and `cos` take radians.


An effect runs command lists on spawn, tick, despawn or interruption. Hooks share
their command language with item programs, affordance interactions and custom actions.
Use `spawn_effect` to start an effect, `interrupt_effect` to stop selected instances,
`spawn_item` to create an item and `remove_item` to despawn the bound item.

| To find | Go to |
| --- | --- |
| What an effect is, and a complete declaration | [Overview](#overview), [File structure](#file-structure) |
| The fields | [Field reference](#field-reference), [Execution limits](#execution-limits) |
| When an effect starts, renews and ends | [Duration](#duration), [Delayed work](#delayed-work), [Reapply policy](#reapply_policy-enum-required) |
| The commands | [Command language](#command-pipeline-language) |
| Whole effects to copy | [Examples](#effect-examples) |
| An error or a surprise | [Compilation errors](#compilation-errors), [Troubleshooting](#troubleshooting) |

**Scope**: Pack-scope effects declaration, conventionally `<config_pack>/effects.yaml`. Required when the pack
runs any command, because it carries the [execution limits](#execution-limits). Optional otherwise.
Everything goes under the `effects` key. Fragments may live in nested
`.yaml`/`.yml` documents. Effect identifiers must be unique across the scope, with both origins
reported on collision. See [declaration discovery](declarations.md).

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
  execution_limits:
    max_work_per_world_tick: 100000
    max_pending_per_world: 10000
    max_delay_ticks: 1000
    max_cascade_depth: 10
  effect_definitions:
    - id: focus
      description: "Show a focus marker on the agent."
      scope: agent
      duration: 20
      reapply_policy: stack
      observable: true
      subject_disclosure: null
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
- `subject_disclosure` controls whether that token identifies a visible subject.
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
Omit the map for `effect_definitions: []`. Each value is a nonnegative integer
and limits how many instances can be active at once on **one target**. All effect ids
on the target share its limit, including hidden effects.

| Key | Target in one world | Effect slots reserved per observation |
| --- | --- | --- |
| `global` | The world itself | `global` |
| `agent` | One agent | `agent` × agents per world |
| `item` | One item row | `item` × `items.arena_capacity` |
| `affordance` | One affordance | `affordance` × affordance capacity |

Add the four contributions to get the observation's effect slot count. The
[example above](#file-structure) reserves two slots in a single-agent world, even
before anything spawns. Only observable instances populate those slots.

Use zero for a scope with no spawns. An authored `spawn_effect` into a zero-capacity
scope fails compilation with `EFFECT-SPAWN-CAPACITY` at that budget, naming the
effect and spawn site. More than 64 slots per world triggers a warning.
Check the [publication budget](declarations.md#resource-estimates) using the
world count, total slots and fields per slot.

At runtime a full target refuses any spawn that would add an instance, including
`stack`. In the example, a third `focus` spawn before either instance expires leaves
both existing timers counting down as usual. The step records the refusal in `info["effect_spawn_refusals"]`
with the world, effect id, scope, target key, budget, live count and step. Other worlds
continue independently. Reapplying an existing effect with `renew`, `merge` or
`replace` needs no additional slot.

---

<a id="execution-limits"></a>

#### `execution_limits` (mapping, required for any command program)

Four settings bound what one world's commands may do before the step
fails. The engine has no values of its own. Copy the starting values
below into the pack's `effects` declaration and change any of them.

```yaml
effects:
  version: "1.0"
  traits: {}
  # Starting values for what one world may run before the step fails. Change them to suit your pack.
  execution_limits:
    max_work_per_world_tick: 100000
    max_pending_per_world: 10000
    max_delay_ticks: 1000
    max_cascade_depth: 10
  effect_definitions: []
```

| Setting | Counts | When a world goes past it |
| --- | --- | --- |
| `max_work_per_world_tick` | Commands, extra `spawn_item` attempts and [delay deliveries](#delayed-work) in one tick | The step fails |
| `max_pending_per_world` | Delayed blocks waiting at once | The `delay` that needs another place fails the step |
| `max_delay_ticks` | Ticks one `delay` may request | That `delay` fails the step |
| `max_cascade_depth` | [Hooks that start other hooks](#spawn_effect-command), carried through delays | The spawn or interruption fails the step |

Declare all four if the pack has a command anywhere: an effect hook, an
affordance interaction, an item program or a custom action's `commands`.
A pack without effects uses `effect_definitions: []` as above. A pack
without commands can omit the mapping. A template cannot supply a limit.

Each value is a whole number from 1 to 18,446,744,073,709,551,615. The
compiled artifact stores integers in at most 64 bits. `max_cascade_depth`
has a second ceiling. A hook runs inside the command that started it, and
Python supports about 1,000 nested calls. The ceiling is 100 if every
`spawn_effect` and `interrupt_effect` stands directly in its hook. It
falls as they move inside more `if`, `for_each`, `switch`, `parallel` or
`spawn_item` blocks, to 61 for one block and 44 for two. A command inside
a `delay` does not count, since the block runs later from the queue. The
diagnostic states the ceiling for your pack.

A missing or unsupported value fails compilation at its line and refers
here. A pack that has commands and no mapping fails with
`EXECUTION-LIMITS`. At run time each failure names the world, the tick,
the command chain, the limit and the line that declares it. A chain that
passed through delays lists where each `delay` was written. Under the
starting values an effect that keeps respawning itself through zero-tick
delays meets `max_cascade_depth` before the work limit.

`uv run python -m townlet.universe validate`, `inspect` and the trainer's
preflight list the limits with their lines. The values belong to
`effects_hash`. Changing one starts a different experiment: an earlier
checkpoint cannot resume, and [comparisons](comparison.md) name the
changed limit.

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

Use the effect's unique identifier in the `spawn_effect` command of an
item program, custom action, interaction or another effect.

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

**Every effect lives in one world.** A run steps many independent worlds side by side, with
one agent in each, and an effect instance belongs to exactly one of them:

- an **agent**-scoped effect lives in its agent's world, an **item**-scoped one in its item's
  world (a spawn naming an agent or item of another world is refused: worlds are independent);
- a **global**- or **affordance**-scoped effect lives in the world whose event spawned it (the
  interaction, item program or effect cascade that ran `spawn_effect`). Each world that triggers
  it gets its own instance, its own reapply policy (`renew`/`merge`/`stack`/`replace` act per
  world), its own duration and its own delayed work;
- a spawner bound to no world (none exists in a pack today: there is no level-start spawner;
  only direct engine or test callers build one) spawns **one instance per live world**.

Everything an effect does lands in its own world only: globals and agent variables, meters
included (bare `X`; an agent variable's write is its world's agent's row), `for_each: all_agents` (its world's agents —
the one agent), `spawn_item` (into its world) and [sampling](#command-draws).
A global- or
affordance-scoped effect reads and writes its world's agent by the same bare spellings an
agent-scoped effect uses, because a world has one agent. When a world's agent is done, that world's effects write
nothing (the env ticks effects under the live mask, as VTC rules are masked), so a persistent
global carries no posthumous advance into the next episode.

**Path Resolution** (one spelling per reference, the same in every consumer):
- `x`: a registry variable, read and written in the effect's world by its declared scope (a
  global is the world's value, an agent variable — a meter included — the world's agent's row)
- `item.<name>` reads the bound item's member. An item program binds its
  own group. In an item-scoped effect the member needs a compatible type
  on every possible target group. A loop over a named collection checks
  the groups in its `holds`. A `spawn_item` body checks the new group.
- Bare variables cannot use the [reserved names](variables.md#one-spelling-per-reference)
  or an agent collection's name. `tick` and `agent_id` are read-only.
- `delay` needs a substrate that keeps time (`stratum.temporal_support: enabled`) in every
  pipeline, interactions and item programs included; otherwise it refuses at the command's line.
  It does not need an effect: a custom action, an affordance or an item can delay in a pack whose
  `effects` declaration has an empty catalogue and its [execution limits](#execution-limits).
  See [delayed work](#delayed-work) for when a pending block is dropped instead of run.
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
leaves. A duration of one therefore allows one `on_tick` execution. See
[effect counters](#effect-counters) for what each hook reads.

- `stack` gives each instance its own count.
- `renew` evaluates the duration again with the incoming intensity. It replaces both
  counts and preserves the instance, its original intensity and its elapsed ticks.
  It runs no lifecycle hooks.
- `merge` adds intensity to the live instance and keeps its timer without evaluating duration.
- `replace` evaluates the new duration before interrupting the old instance. An invalid
  count leaves the old instance intact.

##### Effect counters

`elapsed_ticks` and `duration_remaining` are exact `int` values in every hook, on a fresh
compile and from a loaded artifact. `intensity` stays a `float`. For an effect of duration 3:

| Hook | `elapsed_ticks` | `duration_remaining` |
| --- | --- | --- |
| First `on_tick` | 0 | 3 |
| Last `on_tick` | 2 | 1 |
| `on_despawn` | 3 | 0 |

`on_tick` reads both counts before they move. A renewal sets the remaining count to the new
duration and leaves the elapsed count alone. `on_interrupt` reads the departing instance's counts.

The [integer rules](expressions.md#arithmetic-operators) apply to both counters. `+`, `-`, `*`,
`%` and `**` between ints stay exact, and a result beyond int64 raises
`ExpressionDomainError` with the effect, source line, expression and world. `/` is real
division and gives a float, as does any operation with a float operand. In particular:

- A write needs the target's own type. To write a count into a `scalar`, make it a float with
  `1.0 * elapsed_ticks`. To keep the exact count, declare the target `type: int`.
- Both branches of `if ... then ... else ...`, and a `switch` and its cases, need one type:
  `if done then 0 else duration_remaining`, or `when: "5"` for `switch: "elapsed_ticks"`.
- Give a decaying power a float base. `0.9 ** elapsed_ticks` and `2.0 ** -elapsed_ticks` are
  floats, while `2 ** -elapsed_ticks` is outside the integer domain from the second tick.
- A `delay` can use a counter directly, for example `delay: "duration_remaining - 1"`.

Repeated renewals can keep one instance alive for any number of ticks. The elapsed count stops
at 9,223,372,036,854,775,807, the largest int64. The effects tick that would pass it raises
`OverflowError` with the effect, world and tick, whether or not a hook reads the counter.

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

The pack's [execution limits](#execution-limits) set how many blocks one
world may hold, how long one delay may be and how much work one world may
do in one tick. A full queue or a busy tick in another world does not use
any of this world's allowance.

Each dispatched command costs one unit of work. A `spawn_item` with
quantity greater than one costs one per attempt, including refused
attempts. Each block also costs one at its due tick, even if its owner
was interrupted, replaced or removed first. Commands inside a live
block count individually. Draining the pending queue frees queue slots
but never refunds work. Actions, immediate hooks, due blocks and both
drains share `max_work_per_world_tick`. Exhaustion fails the step. No
observation, training example, recording frame or checkpoint comes from
it. To refuse work and carry on instead, author that condition in VFS.

The tick count must be an integer expression. You can read a variable declared
with [`type: int`](variables.md#integer-indices) directly. A `scalar` variable is read as float32,
even if its formula is an integer literal. To choose a delay using a scalar, return
integers on both branches, for example `delay: "where(energy > 0.0, 2, 0)"`.

A `delay` evaluates its tick count when queued. Its body reads state
when delivered. At the due tick, after `after_tick`, the environment
runs ready blocks in enqueue order, then ticks effects and drains any
zero-delay work they created. Each new zero-delay block joins behind
the siblings already waiting in that drain. Even a zero-delay block
runs after the enclosing immediate commands. It runs with the context
it was scheduled in, narrowed to the worlds still live. A pending block is
**dropped, never run**, when:

- **the episode ends** first: every pending block is dropped at the boundary, so a `delay: 5`
  scheduled four ticks before the episode's end never runs, in this episode or the next (a
  checkpoint is taken only at a completed boundary, so none crosses one either);
- **its agent dies**: an agent that reaches a terminal loses its pending agent-scoped work;
- **its item despawns** by expiry or removal. A delay created by a collection
  loop loses its work if either the item owner or the bound target leaves.
  This includes work already due when a sibling command removes the item.
- **its effect leaves**. Replacing or despawning an effect instance drops its
  work, including any due block still waiting its turn and any delay in its
  final hook. Immediate writes in that hook still apply. A final hook's
  delay takes no queue space and does not evaluate its tick count. Renewing
  or merging a live instance keeps its work. A surviving merge can also
  schedule work from its interrupt hook.

A delay is measured from the tick its command runs, in every list: an effect hook's, a custom
action's, an item's, an instant interaction's, and each `per_tick` and `on_completion` firing
of a multi-tick interaction. A `delay: 2` in the `per_tick` list of a three-tick interaction
schedules three blocks, each due two ticks after the tick it was scheduled on. `tick` reads the same clock
in every list.

**Validation**: a non-negative integer, at most the declared `max_delay_ticks`

---

#### `intensity` on the spawn command

Each `spawn_effect` command must supply a finite float32 intensity, such as
`intensity: 1.0`. The effect definition can read that value in its duration expression.

**Usage in Commands**:
```yaml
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
subject_disclosure: null
# Examples: "hungry", "wet", "caffeinated", "injured"
# Agent should know about these for decision-making
```

**False** - Effect hidden from agent:
```yaml
observable: false
subject_disclosure: null
# Examples: "in_trouble_at_work", "cursed", "monitored", "marked_for_promotion"
# Agent cannot directly observe, but may infer from consequences
```

The token carries the current instance's total duration and remaining fraction. A
renewal updates both. The compiler uses zero for the static duration feature of an
expression, since the value is unknown until spawn. A catalog containing an expression
adds one field to each compact effect row so replay retains the evaluated total.
The network's duration feature keeps its usual bounded log encoding.

#### `subject_disclosure` (required)

A worker can see a timer without knowing which object it belongs to.
Choose one value for every effect definition.

| Scope and visibility | Value | What the worker receives |
| --- | --- | --- |
| Observable item or affordance | `visible` | An association while the subject itself is visible, including a carried item |
| Observable item or affordance | `hidden` | The effect with no association |
| Agent, global or unobservable | `null` | No subject coordinate |

For example, this item effect marks the tool undergoing a repair.

```yaml
- id: repair
  scope: item
  duration: 4
  observable: true
  subject_disclosure: visible
  reapply_policy: renew
  on_spawn: []
  on_tick: []
  on_despawn: []
  on_interrupt: []
```

When `owner_slot_applicable` is 1, match the effect's `owner_slot` to
`item_slot` in the same world. For an affordance, multiply `owner_slot`
by the number of compiled affordance rows and round to the nearest row
index. Slot zero is valid. When the link is withheld, both fields are
zero. The timer still runs. Changing an association alone cannot reveal
the subject through row order or padding. An authored reward, action
gate or exposed reading can separately reveal a consequence of an effect.

Operator frames carry `active_effects` for the successor. Each entry names
the effect, scope, world-local instance and subject slot, remaining and
elapsed ticks, and intensity. `item_instance` identifies the live item
within its world and episode, including after movement or collection
transfer. It changes when another item occupies the old row. For other
scopes it is null. Agent effects use subject slot zero and global effects
use null. Changing disclosure changes `effects_hash`.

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
on_tick:
  - modify: energy
    value: "energy + (0.05 * intensity)"
```

Command pipeline executed **every tick** while effect active. Core effect behavior.

**Execution Order**:
1. `effect_manager.tick()` called (in `env.step()` after action execution)
2. For each active effect, in [tick order](#tick-order): execute `on_tick` commands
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

##### Tick order

Within each scope, a world's effects tick from oldest to newest, whether they share a target or
not. The scopes tick in this order: `global`, `agent`, `item`, `affordance`.

In this example, both effects change the agent's `score`, which starts at 0:

```yaml
effect_definitions:
  - id: bonus
    scope: agent
    duration: 5
    reapply_policy: renew
    observable: false
    subject_disclosure: null
    on_spawn: []
    on_tick:
      - modify: score
        value: "score + 10.0"
    on_despawn: []
    on_interrupt: []
  - id: doubled
    scope: agent
    duration: 5
    reapply_policy: renew
    observable: false
    subject_disclosure: null
    on_spawn: []
    on_tick:
      - modify: score
        value: "(score + 1.0) * 2.0"
    on_despawn: []
    on_interrupt: []
```

An action starts them in this order:

```yaml
- spawn_effect: bonus
  target: target
  intensity: 1.0
- spawn_effect: doubled
  target: target
  intensity: 1.0
```

After one tick `score` is 22: first 0 + 10, then (10 + 1) × 2. Started the other way round, they
give 12. The order of the definitions makes no difference.

- A renewal or a merge keeps the effect's place. A replacement is a new effect, so it goes last.
- An effect that is interrupted or replaced before its turn does not tick. Nor does one whose item
  has left.
- An effect that starts while its own scope is ticking first ticks on the next tick. One that
  starts in a later scope ticks in the same tick. For example, an `agent` effect started by a
  `global` effect's `on_tick` ticks at once.

The [decision on effect order](../architecture/DECISIONS.md#the-order-of-effects) gives the reasons.

---

#### `on_despawn` (list[CommandConfig], REQUIRED)

**Type**: `list[CommandConfig]`
**Required**: Yes (can be empty list)
**Example**:
```yaml
on_despawn:
  - modify: is_buffed
    value: "false"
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
    value: "true"
```

This pipeline runs when an effect is interrupted.

**Execution Triggers**:
- `reapply_policy: replace` — the old instance is interrupted, then removed
- `reapply_policy: merge` — the existing instance is interrupted and kept, with the summed intensity
- [`interrupt_effect`](#interrupt_effect-command) retires the selected instances, then calls their hooks.

Reset and item removal discard attached effects and pending work without
running cleanup commands. The remaining duration is read-only.

**Difference from on_despawn**:
- `on_despawn`: Executes ONLY on natural expiration
- `on_interrupt` handles replacement, merging and explicit interruption.

**Typical Uses**:
- Different cleanup for interrupted vs completed effects
- Penalties for premature termination
- Analytics (track interruption rate)

**Performance**: Executes once per interruption (not every tick)

**Empty List**: Most effects have empty on_interrupt (use on_despawn for all cleanup)

---

## Command Pipeline Language

Effects execute commands at lifecycle stages (on_spawn, on_tick, on_despawn, on_interrupt). Commands are typed, validated at compile-time, and executed against the current world's state.

### Supported Command Types

| Command | Purpose |
| --- | --- |
| `modify`, `let` | Write a value or bind a local name for later commands in the list. |
| `spawn_effect` | Apply an effect to a permitted entity. |
| `interrupt_effect` | Stop selected live instances on a permitted entity. |
| `spawn_item`, `remove_item` | Create instances or remove the bound one. |
| `insert`, `discard` | Add or remove a reference in a named collection. |
| `place`, `unplace`, `attach` | Set a position, remove it or follow another entity. |
| `if`, `switch` | Select a branch. |
| `for_each` | Visit this world's agents, the agent a reference names or the items in a named collection. |
| `parallel` | [Read one entry snapshot](#independent-branches) and write disjoint state. |
| `delay` | Schedule a command list for a later point in the same episode. |
| [`sample`](#sample-command) | Draw from a distribution and store the result. |

### Independent branches

Use `parallel` when several commands must read the same starting values.
For example, exchange two writable scalar variables in one world.

```yaml
- parallel:
    - modify: left
      value: "right"
    - modify: right
      value: "left"
```

Starting at `left = 3` and `right = 7`, both branch orders produce
`left = 7` and `right = 3`. Removing `parallel` makes the two commands an
ordered list and both variables end at 7. Within a branch, later commands
and immediate hooks see that branch's own changes. A nested group takes
its snapshot when it starts.

The compiler follows possible writes through conditions, loops and
synchronous effect hooks, including replacement and interruption. If a
spawn can set `left` in `on_spawn`, a sibling cannot also write `left`.
Use separate result variables and combine them in one subsequent VFS
write to choose how overlapping outcomes resolve.

Object lifetime, placement, collection membership and effect admission
also affect other commands. For example, a sibling cannot remove the
bound object while another command still depends on it. Two spawns
compete for the world's effect instance IDs even if their hooks are empty.
The compiler rejects potential conflicts when the actual instance is
selected at runtime. Use an ordered list if sequence determines the result.

A [delay](#delayed-work) reads its tick expression in its branch. The
body reads live values at delivery and can write a variable that another
branch writes immediately. Even a zero-delay body waits until after the
group. Live jobs due together run in enqueue order. New zero-delay jobs
join behind the ready jobs. An invalidated owner cancels its work.

### Command draws

Use [`sample`](#sample-command) to store a result or `let` to bind one result for the rest
of the command list. These two writes receive the same value.

```yaml
- let: roll
  value: "uniform()"
- modify: first
  value: "roll"
- modify: second
  value: "roll"
```

Writing `uniform()` separately in each command gives two independent draws.
Calls inside **one operand** share an ordered sequence. Each parameter of
`sample` has its own sequence, separate from the distribution draw.
The probabilities of a categorical sample use their declared positions.

For example, run `ROLL` then `BED` in one world and `BED` twice in another.
Append this spare command to `ROLL`, where `scratch` is an unused writable
float. At the same seed and with the same actions, the original roll and
every bed draw in both worlds stay identical.

```yaml
- sample: uniform
  params: {min: 0.0, max: 1.0}
  store_in: scratch
```

The compiler identifies an action, affordance, item program or effect by
name and hook. Within that pipeline it distinguishes the route through
nested commands and the operand being evaluated. Moving a file leaves these
identities intact.

Repeated sites on one route are numbered in authored order within their
own group. The branches of a `parallel` are numbered by the names they
change instead, so listing them in another order keeps every draw.

- Two `sample` commands using the same distribution and `store_in` target
  on that route are successive occurrences, even with different parameters.
  Editing `min` can change the resulting value while preserving the random
  numbers used for `max` and for the distribution itself. An intervening
  sample to another target has its own count.
- Two identical `if` conditions on that route are successive occurrences,
  even when their bodies write different variables. Adding a command to a
  body leaves the guard's draw alone. Nesting the same guard under another
  branch gives it a separate count.

Inserting an earlier occurrence in the same group shifts the later ones.
Use distinct named results when each draw needs a stable identity of its own.

Execution uses the simulation seed, world ID, accepted episode sequence,
tick, site, bound subject and invocation count at that site and subject.
A new occupant of the same item slot is a different subject. Effect hooks
distinguish instances. A delay evaluates its tick count when scheduled.
The block keeps its scheduling history and draws at execution time.
An effect duration draws on creation or renewal. Merging preserves the timer.
An admission rolled back after a denied write also restores its draws.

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
- `item.durability`: the bound item's durability (an item program, item-scoped effect,
  collection loop or `spawn_item` body)
- `is_night`: a global variable, the world's value
- `mood`: an agent variable, the world's agent's row
- Every pipeline is bound to one world: an affordance interaction or item program to its agent's, an
  effect to its own (see "Every effect lives in one world" above). It reads and writes that
  world's rows only, never another world's (a world has one agent, so an agent variable or a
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
- `intensity` (float), `elapsed_ticks` and `duration_remaining` (exact ints): the active effect's locals (an
  interaction has no active effect, so they refuse there)
- Variables (meters included) by bare id, the bound item's state as `item.<name>`

**Protected item members**:

A member with `writable_by: []` accepts no write. The compiler checks a write
to `item.<name>` against every group the item can be from. One group that
denies the write is enough to refuse the pack, even behind a condition.
The same check covers the `store_in` of a [`sample`](#sample-command).

| Where the write is | Groups checked |
| --- | --- |
| An item program | Its own group |
| A loop over a collection | Every group in the collection's `holds` |
| The `do` body of `spawn_item` | The new item's group |
| An item-scoped effect | Every group on which some command can spawn the effect |

For an effect, `target: self` and `target: target` stand for the items that
name can be in that place. A target written as an expression can be an
item from any group. An effect that another effect spawns on its own item
can be on the same groups as that effect. Every authored command counts,
even in an action no level enables. An effect that no command spawns is on
no item, so its own writes to `item.<name>` pass.

To fix a refusal, take the group out of the collection's `holds` or loop over
a second collection without it. Spawn an effect only on groups that allow its
writes.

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
  nested in them (`if` branches, `switch` cases, `for_each` and `spawn_item` bodies, `parallel` branches).
- The binding **ends with its list**. Each hook (`on_spawn`, `on_tick`, …) and each interaction
  stage (`on_start`, `per_tick`, `on_completion`) is a list of its own: `on_completion` does
  not see what `per_tick` bound, and an `on_start` binding is not there on a later tick. A
  `delay` block runs after its list has ended, so it sees no binding either.
- A `let` writes nothing: it is never stored, observed or checkpointed.

**Refused at compile**, at the command's `file:line`:
- reading the name before its `let`, after its list has ended, or in a `delay` block
- binding a name twice in one list or in a list nested in it
- an agent collection's name, a variable name or a
  [reserved name](variables.md#one-spelling-per-reference)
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

### `sample` Command

**Purpose**: Draw from a distribution and store the result.

**Schema**:
```text
- sample: <distribution>
  params: {<name>: <expression>, ...}
  store_in: <path>
```

**Fields**:
- `sample` (string, REQUIRED): a distribution from the table
- `params` (map, REQUIRED): exactly the parameters that distribution reads. Each value is
  a number or an [expression](expressions.md)
- `store_in` (string, REQUIRED): the variable that takes the result, written like a
  [`modify` path](#modify-command)

| Distribution | Parameters | Draws | `store_in` type |
| --- | --- | --- | --- |
| `uniform` | `min` and `max`: any finite number, with `min` no more than `max` | A number from `min` up to, but not including, `max`. Equal bounds give that number. | `scalar` |
| `normal` | `mean`: any finite number. `std`: 0 or more | A number around `mean` with standard deviation `std` | `scalar` |
| `lognormal` | `mean`: any finite number. `std`: 0 or more | *e* raised to a `normal` draw with the same parameters | `scalar` |
| `exponential` | `rate`: above 0 | A waiting time whose average is 1 / `rate` | `scalar` |
| `bernoulli` | `p`: from 0 to 1 | True with probability `p`. A `scalar` stores 1 or 0. | `bool`, `scalar` |
| `categorical` | `probs`: a list of weights, each 0 or more, with a finite sum above 0 | The position of one weight, counted from 0. The weights need not add up to 1. | `int`, `scalar` |

```yaml
- sample: uniform
  params: {min: 0.0, max: 1.0}
  store_in: roll
- sample: normal
  params: {mean: skill, std: 0.1}
  store_in: score
- sample: lognormal
  params: {mean: 0.0, std: 0.5}
  store_in: price
- sample: exponential
  params: {rate: 0.25}
  store_in: wait
- sample: bernoulli
  params: {p: "clamp(skill, 0.0, 1.0)"}
  store_in: caught
- sample: categorical
  params: {probs: [5, 3, 2]}
  store_in: weather
```

A `normal`, `lognormal` or `exponential` draw has no limits of its own. Clamp the result
in a following command:

```yaml
- sample: normal
  params: {mean: 0.0, std: 1.0}
  store_in: score
- modify: score
  value: "clamp(score, -1.0, 1.0)"
```

**Refusals**:
- A missing parameter, or one the distribution does not read, fails at compile.
- A number outside its range fails at compile, at that parameter.
- A calculated parameter is checked when its world draws. A value outside the range stops
  the step with an `ExpressionDomainError` that gives the command, world, tick, value and source line.
  The engine never replaces the value.
- A draw that is infinite or not a number stops the step in the same way. This check comes
  before the target's bounds apply, so a bounded variable cannot hide it.
- A refused draw stores nothing and uses up no random draw. A world that is not live is
  never refused.

[Command draws](#command-draws) explains which draws repeat and which stay independent.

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
| item program selected by an action | the selected item | the acting agent |
| custom action (`commands`) | nothing | the acting agent |
| inside a collection loop | unchanged | the current item |
| inside an agent loop | unchanged | the current agent |
| inside `spawn_item.do` | unchanged | the newly created item |

An agent effect requires an agent and an item effect requires an item.
A global effect lives in the spawning world and takes any bound name.
The compiler rejects unbound names and mismatched references with
`[EFFECT-SPAWN-TARGET]` at the command's source location.

An affordance effect takes an `int` expression over current state. For
example, `target: offer_index` selects the first entry when the author's
integer variable `offer_index` holds 0. Count entries from zero in the
level's full `affordances.affordances` declaration order, including disabled
entries. Reordering the declaration changes the index. Reordering the
world batch leaves it unchanged. Both `spawn_effect` and `interrupt_effect`
reject negative and out-of-range indices before touching effect state.
Neither accepts `self`, `target`, `agent_ref` or `item_ref` for an affordance.

- Expression: an `int` expression that reads state (e.g. `slot`), evaluated when
  the command runs; the entity it names must be in the pipeline's world.
- A constant target (`0`, `3`, `1 + 1`: an expression that reads no state) is refused at
  compile as `[EFFECT-SPAWN-TARGET]`, at the command's `file:line`. A row is one world's
  entity (an agent row is its world, an item row belongs to one world), so a constant is
  another world's entity in every world but one. An affordance index means the same
  in every world, but a constant is refused there too. Hold the index in an integer
  variable and use that as the target. In an affordance interaction, `target` selects
  the interacting agent.

**Use Cases**:
- **Chained Effects**: Poisoned → spawn "nauseous" after 5 ticks
- **Secondary Effects**: Eating food → spawn "digesting" effect
- **Conditional Triggers**: If health < 0.2 → spawn "critical_condition"
- **Visual Effects**: Buff applied → spawn "visual_glow" effect

**Examples**:

```yaml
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

**Spawn cycles.** Compilation and reload check the hooks that reapplying
each effect runs. A stack runs `on_spawn`. A merge runs `on_interrupt`
on the live instance. A replacement interrupts the old instance and
then runs `on_spawn` on the new one. A renewal runs neither hook.
The compiler follows unconditional spawns through these hooks, including
`parallel`, branches selected by constant `if` expressions and delays
proven to be zero on live owners. A delay in a replacement's ending
hook cannot run. A live merge scheduling its own immediate reapplication
from `on_interrupt` is a cycle even if it needs only one queue slot.

An `interrupt_effect` runs `on_interrupt` only when it finds a live
instance. The compiler follows it where the preceding commands prove that,
for example in the effect's own `on_spawn`. The interrupted instance has
left, so spawning that effect from its hook is a fresh admission and runs
`on_spawn` under every policy, including `renew` and `merge`.

A dynamic condition can still create a cycle. The declared
[`max_cascade_depth`](#execution-limits) bounds nested lifecycle calls,
counting interruptions and reapplications. Delayed work carries that
depth to delivery. A positive delay breaks a same-tick cycle, but
repeated reapplication still needs a stopping condition. Exceeding the
limit fails the step and names the effect chain.

**Performance**:
- Spawning creates new effect instance (O(1) operation)
- Reapply policy of spawned effect determines behavior

---

### `interrupt_effect` Command

For example, this command in a tool's program stops the
[repair effect](#subject_disclosure-required) even if it was renewed.

```yaml
- interrupt_effect: repair
  target: self
  which: all
  if_absent: ignore
```

Supply all four fields. The effect ID selects the declaration and scope.
The target follows the same entity and world checks as `spawn_effect`.
In an item program `self` is the item and `target` is the acting agent.
An integer expression must resolve to a valid row in this world. A missing
item or a target from a different world is invalid.

Choose `oldest`, `newest` or `all` for `which`. A renewal preserves creation
order. If the subject has no matching effect, `if_absent: ignore` continues
the list and `if_absent: error` fails the operation.

The command selects once, frees those effect slots and cancels only work
owned by the selected instances. It runs their `on_interrupt` hooks in
creation order. Each hook sees its departing instance's intensity and timer.
It can spawn a new instance without adding it to the original selection.
An ending instance cannot schedule a delay. An independent delay on the
same tool still runs while that tool lives.

### `spawn_item` Command

Each execution attempts `quantity` spawns in the pipeline's world.
This command in an apple program creates a coin at the apple's current
position and reduces the new coin's `condition`. All three item groups in
[items_smoke](../../configs/test/items_smoke/groups.yaml) declare
`condition`.

```yaml
- spawn_item: coin
  position: self
  quantity: 1
  do:
    - {modify: item.condition, value: "item.condition - 1.0"}
```

All four fields are required. Name an existing item group with a matching
behaviour and use a positive integer quantity. Use `do: []` for no
follow-up work. The new instance starts with the group's declared initial
values. The schema refuses an `initial_state` override.

The engine runs `do` once per successful creation, before the next attempt.
The new instance becomes `item` and `target` in that body. `self` stays
bound to the original owner when there is one. After the body, the
enclosing bindings resume. A failed attempt creates nothing and skips
its body. Every attempt checks the [spawn limits](items.md#three-capacity-checks)
and cooldown before drawing a random position. A refused attempt leaves
the next position draw untouched.

Both `spawn_item` and `place` take a `position` of `self`, `target`
or `random`. The first two use the named entity's current position.
`random` tries nearby steps from `self` and can fail if it finds no
free position. These selectors require the corresponding entity to be
bound. To spawn at the acting agent in a custom action, use
`position: target`. Before using the current item as the origin, check
[`located(item)`](expressions.md#spatial-state). A reference alone
supplies no position.

### Collection and placement commands

These commands operate on the **current item**. Use the literal `item`
as the operand. The [binding table](#spawn_effect-command) shows when
`self` and `target` can name other entities.

| Command | Change |
| --- | --- |
| `{insert: item, into: bag, slot: null}` | Record the instance in the first free slot of `bag`. |
| `{insert: item, into: bag, slot: 1}` | Record it in slot 1, which must be empty. |
| `{discard: item, from: bag}` | Clear that item's slot. Other slots keep their positions. |
| `{attach: item, to: target}` | Leave the ground and follow a bound agent or another live item. `to: self` also works when it identifies a different entity. |
| `{unplace: item}` | Clear its ground position or attachment. |
| `{place: item, position: target}` | Disconnect any attachment and place or move the instance at the target's position. |

Use a [declared collection path](groups.md#declare-a-collection) for
`into` or `from`. Every possible group of the current item must be in
that collection's `holds`. The compiler checks the slot against its
capacity. At runtime, inserting a duplicate, filling an occupied slot,
inserting into a full collection or discarding a nonmember raises an
error. Guard writes with an action predicate or an `if`. For example,
this command uses the [watchlist](items.md#tracking-objects-without-moving-them)
to remember an apple without moving it.

```yaml
- if: "count(watchlist) < capacity(watchlist) and not contains(watchlist, item)"
  then:
    - {insert: item, into: watchlist, slot: null}
  else: []
```

For a fixed slot, test `not occupied(watchlist, 0)` in place of the
capacity comparison. A fresh [collection read](expressions.md#named-collections)
sees all preceding commands.

Placement and attachment leave memberships intact. Repositioning a
placed object keeps its ground order. Returning an unplaced or attached
item to the ground puts it last. An attachment must stay in the same
world and cannot create a cycle. Attaching an item to itself is invalid.
If its parent disappears, the item survives without an attachment.

### `remove_item` Command

Use `remove_item: item` as the last command in its immediate list.
This replacement `use` program consumes the smoke pack's apple after
restoring energy.

```yaml
use:
  - {modify: energy, value: "energy + 0.3"}
  - remove_item: item
```

An item program, item-scoped effect, collection loop or `spawn_item`
body binds the instance to remove. Removal destroys that instance,
releases its arena row and clears all references to it. Any lists it
owned disappear, leaving their targets alive. Directly attached children
become unplaced. The engine discards effects on the removed item and
[delayed work](#delayed-work) bound to it, starts the configured cooldown
and arms any applicable respawn timer. To keep the instance alive, use
`discard` to edit a list and `place` to return the item to the ground.

A command list stops once its current item disappears, even through a
branch or nested effect. A loop can still act on other selected items
that remain live. If an earlier iteration removed the original `self`,
commands that need it as a spatial origin, attachment parent or effect
target are skipped. A delay owned by it is skipped too. Accessing a
departed `self`'s collection ends the list that needs it. Reusing the
arena row never transfers pending work to the new occupant.

**Rollback.** A denied write, failed collection change or required missing
effect inside an immediate `spawn_effect` or `interrupt_effect` cascade
restores the state from before that admission attempt. This includes
command and placement draws, removed and spawned items, state rows,
collection slots, ground order, attachments, effects, scheduled commands,
cooldowns, respawn timers and group refusal counters. A full item group
or effect budget simply refuses that spawn. Earlier commands outside the
cascade stay committed. A delayed block runs separately when due.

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

As with `if`, the selected case runs in the pipeline's live world. A delayed block
keeps the mask under which it was scheduled.

---

### `for_each` Command

`for_each` takes a source and a `do` list. It selects elements once
when execution reaches the loop and processes them sequentially. Each
element becomes `target`. The original `self` stays bound. There is no
`as` key. A named list uses its declared capacity. A loop can visit
more than 256 members. Its work grows with the selected list and body.
Each selected target must belong to the executing world.

| Source | Elements |
| --- | --- |
| A [named collection](groups.md#declare-a-collection), such as `bag`, `Workshop.inbox` or `item.contents` | Live items in occupied slots, lowest slot first. Empty slots are skipped. |
| `all_agents` | The agents of this world. Each world currently has one. |
| An [`agent_ref`](variables.md#references) such as `partner`, or a `where` or `if` choosing between references | The agent it names. A null reference selects nobody, so the body does not run and the next command does. |

The compiler refuses `active_effects` because no command binds an effect
instance as a loop element. Put per-instance work in the effect's own hook.

An agent source must provably name an agent of its own world or null, by
the rule for [writing a reference](variables.md#references). A literal, a
numeric variable, a `let`, arithmetic, a random draw or an `item_ref`
does not compile, even in an action no level enables. The compiler
reports the loop's line. Loading a compiled pack repeats the check. A choice may
use `-1` for null and may draw in its condition. A row that still names
another world when the loop runs is an engine defect and stops the run.

An unset reference passes silently. To handle it, test
[`is_null`](expressions.md#logic-and-masks) first. This program visits
the agent `partner` names and counts the times nobody was named.

```yaml
- if: "is_null(partner)"
  then:
    - modify: unmatched
      value: "unmatched + 1.0"
  else:
    - for_each: partner
      do:
        - modify: comfort
          value: "comfort + 0.1"
```

To penalise the agent from a global effect, use a bare variable id.

```yaml
- for_each: all_agents
  do:
    - modify: comfort
      value: "comfort - 0.1"
```

To wear down each item listed in the smoke agent's `bag`, use this loop.
Each group in `bag.holds` must have a writable numeric `condition`
member. An empty collection runs the body zero times.

```yaml
- for_each: bag
  do:
    - modify: item.condition
      value: "item.condition - 1.0"
    - if: "item.condition <= 0.0"
      then:
        - remove_item: item
      else: []
```

A collection loop binds `item` and `target` to each selected instance.
Inserting a new member during the loop does not add it to the current
pass. Removing an instance skips any pending turn for that instance.
A group filter in `count(bag, apple)` only affects that count. A loop
over `bag` visits all occupied slots.

A program on a container can use `item.contents` to select the
container's members. Inside the loop `self.contents` still addresses the
original container's list. This example attaches each listed object to
the container. Give `contents` a `holds` list that excludes the container
type and keep the attachment graph free of cycles.

```yaml
- for_each: item.contents
  do:
    - {attach: item, to: self}
```

Inside a nested agent loop, `target` becomes the agent and `item` stays
bound to the enclosing item. A nested collection loop rebinds both to
its own current item. Leaving the loop restores the enclosing bindings.

## Effect Examples

Real examples demonstrating common patterns and use cases:

### Example 1: Energy Regeneration (RENEW Policy)

```yaml
- id: "energy_regen"
  description: "Regenerates energy over time, timer refreshes when reapplied"
  scope: agent
  duration: 20
  reapply_policy: renew
  observable: true
  subject_disclosure: null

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
- id: "health_boost"
  description: "Instant health restoration, multiple uses stack"
  scope: agent
  duration: 1
  reapply_policy: stack
  observable: true
  subject_disclosure: null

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
- id: "poison"
  description: "Deals damage over time, intensity stacks when reapplied"
  scope: agent
  duration: 20
  reapply_policy: merge
  observable: true
  subject_disclosure: null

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
- id: "caffeinated"
  description: "Energy boost with crash effect on expiration"
  scope: agent
  duration: 30
  reapply_policy: renew
  observable: true
  subject_disclosure: null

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
- id: "wet"
  description: "Reduces hygiene when wet, spawns cold if too long"
  scope: agent
  duration: 50
  reapply_policy: renew
  observable: true
  subject_disclosure: null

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
  subject_disclosure: null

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

This item-scoped effect uses the `condition` member declared by all item groups in
[items_smoke](../../configs/test/items_smoke/groups.yaml). Its `on_tick` removes
an exhausted item and clears every reference to it.

```yaml
- id: item_decay
  scope: item
  duration: 200
  reapply_policy: renew
  observable: false
  subject_disclosure: null
  on_spawn: []
  on_tick:
    - modify: item.condition
      value: "item.condition - (1.0 * intensity)"
    - if: "item.condition <= 0.0"
      then:
        - remove_item: item
      else: []
  on_despawn: []
  on_interrupt: []
```

### Example 8: Affordance variables and collections

An effect cannot read or write an affordance's scalar variable. An
[affordance interaction](affordances.md) can read its own row. A
transition rule or [source-bound action write](enabled_actions.md#selecting-a-place-once)
can write that row. The affordance's
`available_when` controls availability.

A [named collection](groups.md#declare-a-collection) on the affordance
has an explicit path. For example, an effect can use
`count(Workshop.inbox)` or `for_each: Workshop.inbox` to work with
that world's list. This requires a `Workshop` group with an `inbox`
collection.

---

### Example 9: Inspired Buff (Secondary Effect Spawn)

```yaml
- id: "inspired"
  description: "Boosts mood and spawns creativity effect"
  scope: agent
  duration: 40
  reapply_policy: replace
  observable: true
  subject_disclosure: null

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
- id: "cold_snap"
  description: "A world-scale process that bites the world's agent each tick"
  scope: global
  duration: 20
  reapply_policy: renew
  observable: true
  subject_disclosure: null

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
- Every group an item can be from [allows the write](#modify-command)
- Path types match expression return types

**Expression Validation** (ExpressionParser + TypeChecker):
- Expressions parse correctly (valid syntax)
- Types inferred correctly (type checker validates operations)
- Return type matches target path type
- The pipeline binds the variables, item members and effect locals the expression uses.

**Reference Validation**:
- `spawn_effect` effect_id exists in catalog
- `spawn_item` names a group with a matching item behaviour.
- `remove_item: item` has a bound item and ends its immediate command list.
- A collection path resolves on every possible owner. A write fits the collection's allowed groups and any specified slot is in range.
- Circular dependencies detected (effect A spawns B spawns A)

### Compilation Errors

Each message starts with a code, the file and the line. The examples below come from an
effect called `probe` and are wrapped to fit.

**Undeclared write target**, `modify: mana`:
```
[EFFECT-COMPILE] effects.yaml:18 - Effect 'probe' failed to compile at on_tick[0]: MODIFY target
'mana' names no variable. Check the spelling of this undeclared write target in an effect pipeline.
A variable is its bare id, read in this world by its declared scope; the state of the item a context
is bound to is 'item.<name>'.
```

**Type mismatch**, `energy > 0.5` written to `energy`:
```
[EFFECT-COMPILE] effects.yaml:18 - Effect 'probe' failed to compile at on_tick[0]: Type mismatch for
path 'energy': expected float, got bool
```

An int written to a float variable is refused too. Multiply it by 1.0, as in
`1.0 * elapsed_ticks`.

**Syntax error**, `energy +`:
```
[EXPRESSION-SYNTAX] effects.yaml:19 - Effect 'probe': effect_definitions[0].on_tick[0].value:
expression 'energy +' does not parse: Syntax error, found end of text  (at char 8), (line:1, col:9)
```

**Unknown effect** in a `spawn_effect`:
```
[EFFECT-SPAWN-UNKNOWN] effects.yaml:18 - effects:effect_definitions[0].on_tick[0]: spawn_effect
references unknown id 'nonexistent_effect'. Declared effect ids: ['probe'].
```

### Performance Optimization

The compiler stores checked expressions on the command nodes. The executor
reuses them without reparsing. A collection loop visits its selected items
sequentially, so the work per invocation depends on occupied slots.

## Integration with Other Systems

### Affordances

To apply an agent effect on interaction, put this command under
`interactions.on_start` on an instant [affordance](affordances.md).
The pack must declare an agent effect named `energy_regen`.

```yaml
- spawn_effect: energy_regen
  target: target
  intensity: 1.5
```

### Items

A medkit can start the `wear_and_tear` item effect from
[items_smoke](../../configs/test/items_smoke/effects.yaml). Replace the
medkit's `use` program with this list. `self` is the medkit and `target`
is the acting agent.

```yaml
use:
  - spawn_effect: wear_and_tear
    target: self
    intensity: 1.0
```

### Declared variables

For an effect to change the agent's `is_caffeinated` flag, add the following
entry to the agent group's `members`. The write needs `engine` in `writable_by`.

```yaml
- id: is_caffeinated
  type: bool
  lifetime: episode
  expression: null
  readable_by: [engine]
  writable_by: [engine]
  initial_value: false
  bounds: null
  exposed_to: []
```

See [groups](groups.md) for ownership and [variables](variables.md) for
access and consumer restrictions.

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
value: "energy + (0.05 * intensity)"
```

**Diminishing Returns** (prevents overpowering stacks):
```yaml
value: "energy + (0.05 * sqrt(intensity))"
```

**Threshold Effects** (discrete breakpoints):
```yaml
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
- Check that the spawn command ran and that its target had a free slot. A [full target](#max_active_effects-mapping-required-for-a-nonempty-catalog)
  refuses the spawn, and `info["effect_spawn_refusals"]` records it for that step.
- Check that the effect has not already expired. Its [duration](#duration) sets the number of ticks.
- Verify commands are in correct lifecycle hook (on_spawn vs on_tick)

**Q: Type check error for valid path**
- Check the world variables or the members of each reachable group
- Verify path accessible from effect scope
- Ensure expression return type matches path type (bool vs float)

**Q: Effect spawned but not ticking**
- Check scope matches target entity
- Check that the world is still live. After its agent is done, that world's effects write nothing.

**Q: Intensity not scaling properly**
- Verify expressions multiply by `intensity` variable
- Check merge policy used if expecting intensity stacking
- Check the required intensity on the `spawn_effect` command.

**Q: Effects despawning too early/late**
- Check `duration` field matches intended tick count
- Verify `duration: 1` used for instant effects. `duration: 0` is refused.
- `on_tick` runs before the remaining count goes down. See [effect counters](#effect-counters).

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
# ERROR: Boolean assigned to float path
- modify: energy  # Type: float
  value: "energy > 0.5"  # Returns: bool
```
**Fix**: Ensure expression returns correct type (`where(energy > 0.5, 1.0, 0.0)` for a conditional value)

**Path Not Found**:
```yaml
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
- **Learner and run**: `docs/config-schemas/learner.md` and `docs/config-schemas/run.md` - How to train on a pack with effects
