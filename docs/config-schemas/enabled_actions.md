# Enabled actions

A pack declares custom actions in `actions.custom_actions` and actions
that select an object in [`items.actions`](items.md#actions). The
compiler combines both lists with the substrate's actions. All levels
share the action IDs, including IDs of disabled actions. Look up the
composed list in `level.action_metadata`. `WAIT` and `GET` exist only
when the pack declares them.

Every [level](declarations.md#level-settings) must supply `level.enabled_actions.custom`,
conventionally in `levels/<id>/level.yaml`. The compiler checks each name before applying the
following rules.

| Selection | Result |
| --- | --- |
| `enabled_actions: {custom: []}` | Disable every custom action. Leave substrate and item actions unfiltered. |
| `enabled_actions: {custom: [WAIT]}` | Enable just the named custom action. Leave substrate and item actions unfiltered. |
| `enabled_actions: {custom: [UP, WAIT, GET]}` | Naming any substrate or item action makes the list the **complete enabled set** across all sources. Only the named actions may run. |

The examples assume those actions exist in the pack. `enabled_actions: null` is refused.
An enabled action still has to be legal in the current world.

Every custom action must declare a quoted boolean `when` expression. An enabled
action is legal in a world only when the expression holds in that world's
pre-action state. For example, `when: "gold >= price"` can read an agent variable
and a global variable, or a meter by its bare id (`energy`). Use `when: "true"` if the
action has no condition. Omitting the field, using a non-boolean expression, or
reading an unknown name is an error. A masked custom action cannot run its writes.

Every custom action declares `source_affordance` and `writes`. Use `source_affordance: null`
when no affordance is bound and `writes: []` when no state updates are scheduled. For a
plain store use `composition: overwrite`. The separate `clamp` field sets post-write bounds
or takes `null`. See [rule writes](rules.md#writes-that-share-a-target) for how writes combine.
Action writes always declare a concrete phase, nonnegative signed 64-bit integer priority and nonempty `telemetry_label`.
The label identifies the write in diagnostics and does not affect checkpoint compatibility.

Every custom action also declares `commands`, a list in the
[command language](effects.md#command-pipeline-language) shared by
effects, affordances and item programs. Write `commands: []` for none.
The list runs in the movement step in each world that took the action
while live and legal. The `before_movement` writes have already committed.
Commands run in sequence. Sibling branches of `parallel` share their
entry snapshot. Bounded variables
are clamped when the list ends. `target` names the acting agent. There
is no `self` or bound item on entry. A collection loop or the body of
[`spawn_item`](effects.md#spawn_item-command) supplies an item binding.

The action's `writes` are a separate unit at their declared phase. A
write in a phase after movement reads the committed list's result. A
`delay` block runs at its due tick unless its
[owner departs first](effects.md#delayed-work).

**`commands` or `writes`?** Use `commands` for what the action does at once, in order: a step
that reads the one before it, a `spawn_effect`, `spawn_item`, `sample` or `delay`, or anything
that should be committed before the phase's rules run. Use `writes` for a change that belongs to
a phase and should compose with the other writes there: each reads the phase's entry snapshot, and
all of them, rules included, combine by their compositions before one clamp. Do not target one
variable both ways in one action. The two are separate commit units, so the `writes` overwrite or
add to what the `commands` already committed. `uv run python -m townlet.universe check` reports an
action that does this.

A `when` may not call a random draw (`uniform`, `normal_dist`): the compiler refuses it and names the
fix, which is to declare the drawn quantity as a global or agent expression variable and read it by
name. An affordance's `available_when` may draw, because it reads what that affordance's commands
read. Either way the mask and the step read the same value: draws are keyed by tick, and legality is
evaluated before the tick advances.

For `INTERACT`, the mask checks reach and availability at entry. A
legal attempt can still fail every `requires` check. Use `acted("INTERACT")`
in a rule that charges for the attempt. Use `interacted("WORK")` after
resolution to charge only when WORK ran, or `completed("WORK")` to
pay once at completion. If a different offer wins while WORK was
unfinished, `interrupted("WORK")` identifies the abandoned job. See
[interaction selection](affordances.md#interaction-selection).

The compiler refuses a level with no potentially legal action, such as an
aspatial level whose only enabled actions have `when: "false"`. A live world
that runs out of legal actions raises `NoLegalActionError`. The compiler's
`check` command reports reached dead ends as findings.

## Inventory actions

Use an item action to pick one object and run a program on it. Use a
custom action to run a list once for the agent. Either can read or edit
[named collections](groups.md#declare-a-collection).

In [items_smoke](../../configs/test/items_smoke/items.yaml), the author
declares `GET` plus a use and release action for each slot. `GET` selects
the first nearby ground item with a `take` program that also satisfies
the action's `where` expression.
`USE_SLOT_0` searches just the first bag slot for an item with a `use`
program. Emptying that slot masks the action. Increasing bag capacity
leaves this vocabulary unchanged. To address a new slot, add actions
that name it or use `slot: null` to search all occupied slots in order.
See [action sources and selection](items.md#actions).

This custom action destroys **every listed item**. Add it to
`actions.custom_actions` in the smoke pack.

```yaml
- name: EMPTY_BAG
  description: "Destroy every item in the bag"
  source_affordance: null
  writes: []
  when: "count(bag) > 0"
  commands:
    - for_each: bag
      do:
        - remove_item: item
```

Enable it alongside `WAIT` in the level.

```yaml
level:
  enabled_actions: {custom: [WAIT, EMPTY_BAG]}
```

This leaves substrate and item actions unfiltered. The
[condition](expressions.md#named-collections) reads the pre-action
membership. The loop binds `item` and `target` to each listed instance in
slot order. Removal clears every reference to that instance, including
in other lists. After the last item leaves, the next action mask
disables `EMPTY_BAG`.

For a list of bookmarks, use `{discard: item, from: watchlist}` inside
`for_each: watchlist` to forget the references and leave objects intact.
A predicate like `count(bag, apple) > 0` gates the whole action. The loop
still visits every occupied slot.

## Example

### Pack-scope vocabulary (`actions:` declaration)

This example shows names and legality conditions. It assumes the pack declares `gold`,
`price` and `energy`. Each empty `commands` list runs no commands, so selecting an
action here leaves the world unchanged unless a rule responds to it.

```yaml
actions:
  version: "1.0"
  labels: {preset: gaming}
  custom_actions:
    - name: "WAIT"
      description: "Do nothing this tick"
      when: "true"
      source_affordance: null
      writes: []
      commands: []
    - name: "BUY"
      description: "Buy one unit at the current price"
      when: "gold >= price"
      source_affordance: null
      writes: []
      commands: []
    - name: "TELEPORT_HOME"
      description: "Return home"
      when: "true"
      source_affordance: null
      writes: []
      commands: []
    - name: "SPRINT"
      description: "Sprint when there is enough energy"
      when: "energy >= 0.5"
      source_affordance: null
      writes: []
      commands: []
```

On a Grid2D substrate without diagonals or item actions that is four movement actions,
INTERACT and these four custom actions. Ask the compiled `level.action_metadata` for ids and counts.

### Selecting a place once

An action's `source_affordance` binds the named affordance's row in the
acting world. Its transition write values and conditions can read that row
by bare member id. Ordinary writes to affordance members change only the
bound row. This binding applies to `writes`, independently of the action's
`when` and `commands`. Binding a row confers no movement, proximity check
or interaction.

For example, let a worker reserve up to two places at WORK. Add these
members to **each affordance group** in `groups.yaml`, in the same order.
Only WORK will change in this example. The group's `capacity: 1` counts
instances of the offer. The two reference members supply its two places.

```yaml
- id: holder_a
  type: agent_ref
  lifetime: persistent
  initial_value: null
  expression: null
  bounds: null
  readable_by: [engine]
  writable_by: [engine]
  exposed_to: []
- id: holder_b
  type: agent_ref
  lifetime: persistent
  initial_value: null
  expression: null
  bounds: null
  readable_by: [engine]
  writable_by: [engine]
  exposed_to: []
- id: open_places
  type: int
  lifetime: episode
  initial_value: 2
  expression: null
  bounds: null
  readable_by: [engine]
  writable_by: [engine]
  exposed_to: []
```

Add these two members to the **agent group**. At the start of each tick
`selected_place` resets to −1 for no request. A request records 0 or 1
for a grant and 2 for a refusal. `granted` exposes the decision to later
rules and the drive.

```yaml
- id: selected_place
  type: int
  lifetime: tick
  initial_value: -1
  expression: null
  bounds: null
  readable_by: [engine]
  writable_by: [engine]
  exposed_to: []
- id: granted
  type: bool
  lifetime: tick
  initial_value: false
  expression: null
  bounds: null
  readable_by: [engine]
  writable_by: [engine]
  exposed_to: []
```

Append these entries to `actions.custom_actions`. Enable `RESERVE` and
`RELEASE_A` in `level.enabled_actions.custom` on the desired level.
Each eligible empty place scores 2. The final argument scores 1 for
refusal. `argmax` chooses the first highest score. Each later write
uses that one result.

```yaml
- name: RESERVE
  description: Reserve the first open place at WORK
  when: "true"
  source_affordance: WORK
  commands: []
  writes:
    - variable_id: selected_place
      expression: >-
        argmax(where(open_places >= 1 and is_null(holder_a), 2, 0),
               where(open_places >= 2 and is_null(holder_b), 2, 0), 1)
      condition: null
      composition: overwrite
      phase: resolve_affordance_access_and_occupancy
      priority: 0
      clamp: null
      telemetry_label: select_place
    - variable_id: holder_a
      expression: "agent_id"
      condition: "selected_place == 0"
      composition: overwrite
      phase: after_access
      priority: 0
      clamp: null
      telemetry_label: assign_a
    - variable_id: holder_b
      expression: "agent_id"
      condition: "selected_place == 1"
      composition: overwrite
      phase: after_access
      priority: 0
      clamp: null
      telemetry_label: assign_b
    - variable_id: granted
      expression: "selected_place == 0 or selected_place == 1"
      condition: null
      composition: overwrite
      phase: after_access
      priority: 0
      clamp: null
      telemetry_label: record_grant
- name: RELEASE_A
  description: Clear only the first place at WORK
  when: "true"
  source_affordance: WORK
  commands: []
  writes:
    - variable_id: holder_a
      expression: "-1"
      condition: "not is_null(holder_a)"
      composition: overwrite
      phase: after_access
      priority: 0
      clamp: null
      telemetry_label: release_a
```

With both places open, three requests select 0, 1 and 2. The third
request fails even though the worker holds both places. `RELEASE_A`
preserves the second holder, and the next request can reuse the first
place. `persistent` retains the typed holders through episode resets
and remaps them when saved worlds change batch rows. Use `episode` for
reservations that end with the episode.

This example permits repeated reservations. To refuse repeats under
the single-agent model, guard the selection with
`is_null(holder_a) and is_null(holder_b)` and choose 2 otherwise.
Changing `open_places` controls new admissions. Declare it `scalar`
instead of `int` to give each offer's group its own limit. The example
leaves existing holders alone when the limit drops. Put any eviction,
fee or payment in an explicit write or drive term.

### Occupancy writes (affordance contention)

A custom action in the pack's `actions.yaml` may bind an affordance and declare
VFS transition writes. Claim compositions (`claim_if_free`, `capacity_claim`)
target the bound affordance's registry row and resolve contention
deterministically in `resolve_affordance_access_and_occupancy` during
`env.step`:

```yaml
actions:
  version: "1.0"
  labels: {preset: gaming}
  custom_actions:
    - name: "CLAIM_BED"
      description: "Claim the bed if it is free"
      when: "true"
      commands: []
      source_affordance: "SLEEP"        # must name a declared affordance
      writes:
        - variable_id: "occupied_by"    # affordance-scoped VFS variable
          expression: "agent_id"
          condition: null
          composition: "claim_if_free"
          phase: "resolve_affordance_access_and_occupancy"
          priority: 0
          clamp: null
          telemetry_label: "claim_bed_occupancy"
```

To use this action, include `CLAIM_BED` in the level’s `level.enabled_actions.custom` list.

`occupied_by` is an `agent_ref` here, so it records who holds the bed. `capacity_claim` fills
the slots of a numeric vector, and there the write is a number the author chooses, such as `1`
for a slot taken. `agent_id` names an agent and is not a number. Writing it into a numeric
member is refused, because the number would depend on where the world sits in the batch. To
record who holds each of several places, declare one `agent_ref` for each place, as above.

A numeric slot is empty only while its value is below zero. Zero counts as taken. Start each
empty slot at -1, and write -1 to empty it again. An ordinary write to a vector fills every element,
so it empties all of its slots at once.

```yaml
- id: "slots"
  type: "vecNf"
  dims: 2
  initial_value: [-1.0, -1.0]   # two empty slots
```

With `expression: "1"` and `clamp: [0, 2]`, one `capacity_claim` leaves `[1, -1]`. If the slots start
at `[0, 0]` and nothing sets them below zero, no claim can ever succeed, and the compiler warns
with `CLAIM_NEVER_EMPTY`. The `clamp` high endpoint is the number of slots to use. `claim_if_free`
has a single slot and takes `clamp: null`.

Compile-time guarantees: a claim write without `source_affordance` is rejected
at parse; an unknown affordance name or unknown write target is rejected at
compile. See `docs/architecture/VFS.md` §6.4 for the contention semantics.

Today a world has one agent, so a claim never contends: each world's claimant takes its own
world's row. Several agents competing for one place in the same world is not built yet. When it
is, a declared tie-break, seeded and recorded, will decide between them, rather than an implicit
"first valid claimant" or slot order.

### Default curriculum (excerpts)

Every level enables the pack's one custom action, WAIT.

```yaml
level:
  enabled_actions: {custom: [WAIT]}
```

Action IDs and counts come from compiled metadata. Matching counts alone do
not permit resume or transfer. Resume checks `level_hash` and other identity
hashes, and token transfer applies its own compatibility rules.

## Validation

Duplicate names fail when the level is parsed. The compiler checks each entry against
the level's substrate, custom actions and available item actions. An unknown name produces
`ENABLED_ACTIONS_INVALID` at the entry's source line. A level may restrict travel
to one direction or leave a worker stationary. See [grid travel](declarations.md#grid-travel)
for the distinction between a route warning and a lack of legal choices.

## Best Practices

1. **Define the pack-scope action vocabulary first** (`actions:` declaration)
2. **Freeze vocabulary** before training starts (adding actions breaks checkpoint transfer)
3. **Enable progressively** across curriculum (L0 → L1 → L2 adds more actions)
4. **Test action_dim** matches across all configs (use integration tests)
5. **Document disabled actions** in comments (explain why not enabled yet)

## Migration

Review [migrated item actions](items.md#migration-from-legacy) alongside
the level lists. Slot count and ground capacity no longer generate action
names. Keep the names and order in `items.actions` explicit.

Move the existing list into `level.enabled_actions.custom`. For a level that previously used
`enabled_actions: null`, write `enabled_actions: {custom: []}`. Check the resulting pack with
`uv run python -m townlet.universe validate <pack>`.
