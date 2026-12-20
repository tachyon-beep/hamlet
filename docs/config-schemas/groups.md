# Groups, capacity and identity

A group declares which instances a world can contain and what state each one
carries. Use the pack's `groups` declaration for an agent, item types and
affordances. Use [`variables`](variables.md) for state shared by the world.
The compiler reads the wrapper key, so `groups.yaml` is a convention.
Schema 5 introduced groups and retired the `environment` declaration and
the `scope` and `item_profile` fields on variables. The [0.2.1 migration
commands](../../scripts/migration_0_2_1/README.md) cover that historical
step. The [current declarations](declarations.md) also require explicit
stops, reward delivery and sample selection.

## Inspect a working pack

Run these commands from the repository root with the project environment active.

```sh
python -m townlet.universe compile configs/test/items_smoke
python -m townlet.universe inspect configs/test/items_smoke --level L0_smoke
```

Open [the groups](../../configs/test/items_smoke/groups.yaml) alongside
[the item behaviours](../../configs/test/items_smoke/items.yaml).
The agent's `bag` has three reference slots. The pack sets a ground
spawn limit of ten and a shared arena of **13 live items per world**.
Each of the three item groups can fill that arena. Reducing `apple`'s
capacity to two would limit the world to two live apples, wherever they
are. Raising it above 13 would fail compilation. Increasing the size of
`bag` changes how many references it can hold and leaves the arena size
alone.

## Declare the roster

Here is a complete `groups` declaration for a pack with one agent, a named
affordance and no items. The level still needs its [affordance
behaviour](affordances.md) for `Bed` and the other [required
families](declarations.md#closed-declaration-families).

```yaml
groups:
  version: "1.0"
  traits: {}
  member_traits: {}
  groups:
    - name: agent
      kind: agent
      capacity: 1
      identity: observed
      members:
        - id: energy
          type: scalar
          lifetime: episode
          expression: null
          initial_value: 1.0
          bounds: [0.0, 1.0]
          readable_by: [engine, agent]
          writable_by: [engine]
          exposed_to: [agent]
          semantic_type: custom
          normalization: {kind: minmax, min: 0.0, max: 1.0, clip: true}
    - {name: Bed, kind: affordance, capacity: 1, identity: observed, members: []}
```

Declare all four fields under the wrapper. `version` is the string `"1.0"`,
`groups` is an ordered list and both trait mappings are required even when
empty. [Catalog fragments](declarations.md#identity-fragments-and-order)
merge in document order within each sorted path. Group names are unique
across all kinds. Use `[A-Za-z_][A-Za-z0-9_]*`. Avoid the expression
keywords `true`, `false`, `and`, `or`, `not`, `if`, `then` and `else`
and the functions `count`, `capacity`, `contains`, `occupied`, `placed`
and `located`. Affordance names also exclude `item` and `self`.

Each entry requires `name`, `kind`, `capacity`, `identity` and `members`.
Use `members: []` for a group with no state.

| Kind | Capacity | Identity | Match to the rest of the pack |
| --- | --- | --- | --- |
| `agent` | 1 | `observed` | Exactly one such group. |
| `affordance` | 1 | `observed` | One group per name in the level's full affordance vocabulary. `enabled_affordances` selects the deployed subset. |
| `item` | Positive integer up to the shared arena size | `observed` or `interchangeable` | One group per `items.item_types` entry. Its name equals the item's `id`. |

The agent and the affordances occupy fixed slots. Each affordance group
repeats the same ordered **variable** ids and schema. Descriptions and
collection declarations can differ.
For a scalar, give each group its own initial number. For other types, use
the same initial value in every group. See [per-affordance initial
values](variables.md#per-affordance-initial-values).

## Declaring item members

An item group can have its own members. Here is one entry for the `groups`
list. It needs a matching `medkit` behaviour and enough arena space for two
live instances.

```yaml
- name: medkit
  kind: item
  capacity: 2
  identity: observed
  members:
    - id: durability
      type: scalar
      lifetime: episode
      expression: null
      initial_value: 100.0
      bounds: [0.0, 100.0]
      readable_by: [engine, agent]
      writable_by: [engine]
      exposed_to: [agent]
      semantic_type: custom
      normalization: {kind: minmax, min: 0.0, max: 100.0, clip: true}
```

Each instance gets its own durability. A medkit program reads `item.durability`.
The group-qualified name in compiled metadata identifies storage. The
`item` binding in an expression selects the instance being handled. When a
command can run on several groups, check [which groups must declare a
member](items.md#declaring-item-members).

Set `items.arena_capacity` explicitly. Each spawn must fit the
[ground, group and arena limits](items.md#three-capacity-checks).
[Item appearance](items.md#items-appearance-schema) controls when and
where to try a spawn.

## Declare a collection

A collection stores references to live items in this world. The first
member below is from [items_smoke](../../configs/test/items_smoke/groups.yaml).
Add the second to the same agent's `members` to keep a separate list of
apples to revisit.

```yaml
- {id: bag, type: collection, holds: [apple, medkit, coin], capacity: 3}
- {id: watchlist, type: collection, holds: [apple], capacity: 2}
```

Each member needs exactly these four fields. Give it a unique id
in its group. A collection cannot take an engine or pipeline name, a
collection function name, `item`, `all_agents` or `active_effects`. An
agent collection's id must also differ from every bare variable or
command local.
`holds` lists one or more distinct item groups. `capacity` is a positive
integer shared across those groups. The last slot is `capacity - 1`.

Slots start empty. An instance can occupy one slot per collection. The
same apple can be in both lists and still stand on the ground. Removing
one reference leaves the other alone. Destroying the apple clears both.
To let the agent add or forget apples, declare the
[watchlist actions](items.md#tracking-objects-without-moving-them).
Declaring the member supplies storage only.

| Owner | Path | Resolution |
| --- | --- | --- |
| Agent | `watchlist` | The agent in this world. |
| Affordance named `Workshop` | `Workshop.inbox` | The named affordance in this world. |
| Item | `item.contents` | The current item, including the element of a collection loop. |
| Original item | `self.contents` | The item that started the program or owns the effect, even inside a loop. |

Every group can declare several collections. Each live item has its own
members. Two containers of the same group can each have an apple in slot
zero. An item-relative path requires an item binding. If several groups
can own the path, they must all declare it with the same capacity and
set of allowed groups. Removing a container clears its lists and leaves
their targets alive.

Use [collection expressions](expressions.md#named-collections) such as
`count(bag, apple)` or `occupied(Workshop.inbox, 0)`. Use
[`insert` and `discard`](effects.md#collection-and-placement-commands)
to edit membership and [`for_each`](effects.md#for_each-command) to
visit the occupied slots. Choose a single agent member for
[slot metadata](items.md#item-observations) or set `items.projection: null`.

The compiler counts variables and collection members together against
the limit of 200 declarations. The collection tensor has a budget
of 1,000,000 integers across the batch. A reference uses two integers.
Agent and affordance slots have one copy per world. An item owner
also needs one reference to identify the live instance. The compiler
compares separate blocks for scarce owners with shared blocks for
groups competing for the same arena rows. It chooses the smaller plan.

For example, one eligible owner with 256 slots and three static slots
uses `(1 + 256 + 3) × 2 = 520` integers per world. Four worlds reserve
2,080 integers (16,640 bytes). Raising the capacity of a group that can
only be a target leaves that number unchanged. Check the compiler or
trainer estimate before increasing owner capacity or the world count.

## Choose what the brain can distinguish

An item's current arena row can be reused when the item disappears. Use
`identity` to decide which information travels with a new occupant.

| Item declarations | Selector catalog in the compiled level |
| --- | --- |
| All `interchangeable` | Empty. Item tokens have no group selector. |
| All `observed` | One entry per group, in declaration order. |
| Mixed | All observed names in declaration order, followed by one shared `*` entry for every interchangeable group. |

For example, making only `medkit` observed in `items_smoke` produces
`[medkit, "*"]`. A visible item selects an entry with its `context_index`.
The [brain](brain.md#encoder) determines how to use it. A flat encoder uses
one-hot lanes and can also learn slot order. A token encoder with
`slot_identity: learned` learns one embedding per entry. With
`slot_identity: none`, give observed groups distinguishing traits. In a mixed
catalog, a traitless observed entry can be indistinguishable from `*`.
Exposed members can independently reveal differences between groups. Use
[the behaviour check](declarations.md#checking-pack-behavior) to find
different behaviours with indistinguishable observations.

Use `groups.traits` for observed **item groups** and `groups.member_traits` for
**variable members** of any group. The latter always uses `group:member`,
including the agent. For example, in the pack with the observed medkit above,
replace the two empty mappings with these entries.

```yaml
traits:
  restores_health: [medkit]
member_traits:
  remaining_uses: ["medkit:durability"]
  fuel: ["agent:energy"]
```

A role lists distinct carriers and needs at least one. Collections cannot carry
variable traits. World variable traits belong to `variables.traits` and
affordance behaviour traits belong to `affordances.traits`. A token encoder
can use these roles for [transfer](brain.md#slot-identity). Check changes to
the members of a role in the transfer report even when the role name stays
the same.

For structured inspection, add `--format json` to the inspection command.
Changing group declarations changes the pack's `groups_hash` and can affect
layout, observation and resume compatibility. Recompile before inspecting
an edited pack.
