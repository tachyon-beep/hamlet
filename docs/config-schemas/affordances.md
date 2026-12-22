# Affordances Configuration

An affordance is a place where the agent can use `INTERACT`. A pack
declares the affordance's name and state in [groups](groups.md),
its interaction in `affordances`, and its deployment in the level.

For a place called WORK, add this entry to `groups.groups`. Each affordance
group has one instance and observed identity.

```yaml
- name: WORK
  kind: affordance
  capacity: 1
  identity: observed
  members: []
```

Give all affordance groups the same variable names in the same order, with
matching schemas. Each can also declare its own
[collections](groups.md#declare-a-collection). Put each scalar's initial
value on its own group. An interaction reads its own group's value by
bare member id. See
[per-affordance initial values](variables.md#per-affordance-initial-values)
for an example with two groups.

The following behaviour assumes the agent has `energy` and `money`
members and the pack supplies a [world clock](variables.md). Each
`affordances` declaration requires `version`, `traits` and `affordances`.
Use `traits: {}` for no roles. A role such as `traits: {repairs: [REPAIR]}`
belongs here when the declaration includes REPAIR. A level that replaces
the pack's declaration supplies its own traits.

```yaml
affordances:
  version: "1.0"
  traits: {}
  affordances:
  - name: WORK
    interaction_type: instant
    available_when: "time_in_window(day_phase, 9, 17)"
    requires: "energy >= 0.3"
    interactions:
      on_start:
      - modify: energy
        value: energy - 0.3
      - modify: money
        value: money + 22.5
      per_tick: []
      on_completion: []
```

## Fields

| Field | Contract |
| --- | --- |
| `name` | Match an affordance group exactly. Every level must cover the same set of names, including groups the level does not deploy. |
| `interaction_type` | `instant` resolves in one `INTERACT`. `multi_tick` accumulates progress over multiple interactions. |
| `duration_ticks` | Supply a positive integer for `multi_tick`. Omit it for `instant`. |
| `available_when` | A boolean expression read before action selection. If false, this affordance cannot enable `INTERACT`. |
| `requires` | A boolean expression read at interaction resolution. A false result lets the next co-located affordance try. It does not mask `INTERACT`. |
| `interactions` | A mapping of stage names to [command lists](effects.md#command-pipeline-language). |

Use `"true"` for unconditional availability or eligibility. Both expressions
can read agent and world variables, including meters, and the affordance's
own row. Unknown names, nonboolean conditions and extra fields are refused.

An instant interaction runs `on_start`. A multi-tick interaction runs
`on_start` once on the first successful tick of each attempt, `per_tick`
on every successful tick including the first and last, then `on_completion`
on the last tick. Elapsed work needs no calendar. A condition using
`time_in_window` still needs an active day length.
Omit unused stages or give them empty lists. An unknown stage or a nonempty
list that the interaction can never run is an error.

The interaction's `target` is the acting agent. It has no `self` or
bound item on entry. Both predicates and the commands can read
[named collections](expressions.md#named-collections) in this world.
For example, `available_when: "count(bag, apple) > 0"` makes a place
available when the agent's `bag` contains an apple.

To keep a queue at WORK, add this member to the WORK group in a pack
with an `apple` group and matching behaviour.

```yaml
- {id: inbox, type: collection, holds: [apple], capacity: 3}
```

In an apple program, `{insert: item, into: WORK.inbox, slot: null}`
records the apple in the first free slot. Check for space and duplicate
references in the action's `where` or an `if` before inserting. Membership
alone leaves the apple where it was.

For a WORK interaction that clears its queue, use these fields on the
instant affordance.

```yaml
available_when: "count(WORK.inbox) > 0"
requires: "true"
interactions:
  on_start:
    - for_each: WORK.inbox
      do:
        - {discard: item, from: WORK.inbox}
  per_tick: []
  on_completion: []
```

The [loop](effects.md#for_each-command) binds `item` and `target` to each
listed apple. The apples and their references in other collections
survive. A [delay](effects.md#delayed-work) scheduled for an apple
is cancelled if that apple despawns.

## Interaction selection

Each world uses at most one affordance per INTERACT. Among the deployed affordances in reach
whose `available_when` held before the action, the first in the level's declaration order
whose `requires` holds receives it. `requires` is read when the interaction resolves: after
the step's movement and every rule scheduled before `resolve_affordance_access_and_occupancy`
(an `after_movement` INTERACT cost rule, for instance), against the state at that moment.
Where it is false the interaction does not happen at that affordance: the world's interaction
slot stays unset and the next co-located affordance resolves. The commands, progress and the
reported interaction all belong to the affordance that resolved.

An aspatial world considers every deployed offer in the same order.
Changing that order may change the selected offer. Renaming a source
file preserves the order prescribed by the list and its fragments.
Check `Interaction order` in `uv run python -m townlet.universe inspect`.
The report gives the declared conditions and duration alongside each
offer. The authorised step record identifies the attempted action, the
resolved name (or null), elapsed ticks, completion and any interrupted
offer at the decision tick.

## Recipes

### Restarting a three-tick interaction

Suppose an agent has an integer member `balance` starting at 20. Use
these fields on an affordance called BED.

```yaml
interaction_type: multi_tick
duration_ticks: 3
available_when: "true"
requires: "true"
interactions:
  on_start: [{modify: balance, value: "balance - 2"}]
  per_tick: [{modify: balance, value: "balance - 1"}]
  on_completion: [{modify: balance, value: "balance + 10"}]
```

To recover the deposit on interruption, add this entry to `rules.rules`.

```yaml
- id: refund
  phase: after_interactions
  condition: 'interrupted("BED")'
  priority: null
  writes:
  - {variable_id: balance, expression: "balance + 2", composition: overwrite, condition: null, priority: null, clamp: null, phase: null, telemetry_label: null}
```

Interact twice, move away, return, interact three times and leave again.
The successive balances are 17, 16, 18, 18, 15, 14, 23 and 23.
Removing the rule leaves the first deposit spent. Progress clears on
interruption in either case. The next interaction starts afresh.

### A price

A price is a `requires` conjunct and a leading command. The conjunct keeps an agent that
cannot pay from interacting; the command pays, before any benefit is written:

```yaml
requires: "money >= 5.0"
interactions:
  on_start:
  - modify: money
    value: money - 5.0
  - modify: satiation
    value: satiation + 0.4
```

INTERACT stays legal where the agent cannot pay: the attempt resolves to no interaction at that
affordance. A `multi_tick` affordance can charge once in `on_start` or
repeatedly in `per_tick`. The engine checks `requires` on each attempt.

### A shared price

Written twice as a literal, the gate and the charge can drift apart: edit one and an agent can
interact without paying in full, or be refused while it can pay. Declare the price once, as a
variable, and read it in both places:

```yaml
# In variables.declarations
- id: eat_price
  readable_by: [engine, agent]
  writable_by: [engine]
  type: scalar
  lifetime: episode
  semantic_type: custom
  exposed_to: [agent]
  expression: null
  initial_value: 5.0
  bounds: [0.0, 100.0]
  normalization: {kind: minmax, clip: true, min: 0.0, max: 100.0}
```

Read the world variable in the affordance's gate and first command.

```yaml
requires: "energy >= 0.05 and money >= eat_price"
interactions:
  on_start:
  - modify: money
    value: money - eat_price
```

`exposed_to: [agent]` publishes the price. For a hidden price use
`exposed_to: []` and omit `semantic_type` and `normalization`. A rule or
command that writes `eat_price` changes the gate and charge together.

### Scaling by a meter (fatigue)

A `let` binds a value once, for the commands after it in the same list. Bind the scale first,
from the state before anything is written, then read it in the commands it scales. Scale the
benefit, never the cost: a tired agent earns less for the same effort, and still pays in full.

```yaml
requires: "energy >= 0.3"
interactions:
  on_start:
  - let: eff
    value: "where(mood < 0.4, 0.7 + 0.3 * (mood / 0.4), 1.0)"
  - modify: energy
    value: energy - 0.3
  - modify: money
    value: money + 22.5 * eff
```

If you scale the cost too, a tired agent pays less to work:

```yaml
  - modify: energy
    value: energy - 0.3 * eff     # at mood 0.2, WORK costs 0.255 energy instead of 0.3
```

That form shipped in the survival worlds until it was found. Correcting it changed WORK's and
SOCIALIZE's effect summaries in every level that deploys them. In recorded runs of L0_5 to L3
that drive agents into low-meter states, each WORK or SOCIALIZE taken below 0.4 mood now
leaves energy lower, by up to 0.061, and mood lower, by up to 0.020; reward and observations
diverge from that step on. A short training run on L1 never worked or socialised below 0.4
mood, and it did not move.

When several affordances share one scale, declare it once as an agent expression variable
and bind each `let` from it. The survival worlds do this for `mood_factor`, which WORK and
SOCIALIZE read:

```yaml
# In the agent group's members
- id: mood_factor
  type: scalar
  lifetime: episode
  initial_value: 1.0
  expression: "where(mood < 0.4, 0.7 + 0.3 * (mood / 0.4), 1.0)"
  bounds: null
  readable_by: [engine]
  writable_by: [engine]
  exposed_to: []
```

Replace the first command in WORK's `on_start` with the following entry.

```yaml
- let: eff
  value: mood_factor
```

A command pipeline evaluates the expression on the state at that moment, as if the formula
were written in place, so this matches a `let` of the full formula. Keep the `let` first
anyway. WORK writes mood before money, and the wage must read mood before that write.

A `let` is not visible in another stage's list, so a `multi_tick` affordance that scales both
`per_tick` and `on_completion` binds it in each. The `on_completion` binding is read after that
tick's `per_tick` commands have run.

### Opening hours

Use `time_in_window` in `available_when` to set opening hours. For a clock named
`day_phase` with `level.day_length: {period_of: day_phase}`, the following condition
opens the affordance at 9 and closes it at 17.

```yaml
available_when: "time_in_window(day_phase, 9, 17)"
```

`time_in_window(time, start, end)` reads the active level's resolved `day_length`.
It takes the time and both endpoints modulo that period. The start is inclusive and
the end is exclusive. On a ten-tick day, `time_in_window(tick, 8, 2)` opens at ticks
8, 9, 0 and 1 of each day. Equal endpoints modulo the day length cover the whole day.
Join several windows with `or`. Every level using the condition needs an active clock.

To publish the open state, declare a world expression variable over the
same condition with `exposed_to: [agent]`, a semantic type and normalization.
For a scalar value use `where(time_in_window(day_phase, 9, 17), 1.0, 0.0)`.

### Costs of moving and of INTERACT

A cost of acting is a rule in the `after_movement` phase, keyed on what the world did:

```yaml
rules:
  version: "1.0"
  rules:
  - id: move_cost
    priority: null
    phase: after_movement
    condition: "acted_movement()"
    writes:
    - {variable_id: energy, expression: "-0.005", composition: additive_delta, condition: null, clamp: null, phase: null, priority: null, telemetry_label: null}
  - id: interact_cost
    priority: null
    phase: after_movement
    condition: 'acted("INTERACT")'
    writes:
    - {variable_id: energy, expression: "-0.001", composition: additive_delta, condition: null, clamp: null, phase: null, priority: null, telemetry_label: null}
```

`acted_movement()` is true where the world acted with any of the substrate's movement actions,
so enabling `diagonals` charges a diagonal move too. Like `acted`, it counts only an action legal
at entry: an illegal action writes nothing, a cost included, while a legal move that changes
nothing still pays. Both rules run before interactions resolve, so `requires` reads the state
after the INTERACT cost.

## Declaration scope

Each level needs an effective `affordances` declaration. Supply it in the
pack or in `levels/<level>/affordances.yaml`. Filenames are conventional.
Fragments retain list order. Duplicate names fail with both source locations.
Use `level.enabled_affordances` to choose which declared places to deploy.
Their positions belong in the level's [arena](declarations.md#level-arenas).
See [declaration discovery](declarations.md).

To migrate a schema 4 pack, replace the old `environment` roster with one
group per affordance. Move shared state into each group's `members`.
Keep the existing behaviours and their interaction order.

## See Also

- [Groups and capacities](groups.md)
- [Effects commands](effects.md), including `let`
- [Expressions](expressions.md), including `time_in_window` and `acted_movement`
- [Variables](variables.md), for exposing derived state to the agent
- [The Universe Compiler](../architecture/COMPILER.md)
