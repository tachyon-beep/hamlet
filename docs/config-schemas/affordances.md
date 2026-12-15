# Affordances Configuration

An affordance is a place an agent can INTERACT with. The DTO is `AffordanceParamConfig`
(`src/townlet/config/affordances_v2_config.py`), and its complete field set is:

`name` · `interaction_type` · `duration_ticks` · `available_when` · `requires` · `interactions`

The DTO forbids extra fields, so any other key refuses at parse time. Each level declares
`affordances:` with `version: "1.0"`, `traits` and the `affordances` list; nothing else.
`traits` maps a role name to the affordance names that play it, for example
`traits: {repairs: [REPAIR]}`, and is `{}` when the pack names none. It follows the
[variables traits rules](variables.md#traits); a level that replaces the pack's affordances
replaces its traits with them.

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

An affordance has no cost, scaling or schedule field. Each of these is written with the fields
above (see [Recipes](#recipes)), so it reads like any other expression or command and shows up
wherever expressions and commands are checked.

## Fields

- **`name`**: the affordance's identity. It must be one of the names in the pack's
  `environment` declaration, and every level declares the same set.
- **`interaction_type`**: `instant` (resolves in one INTERACT) or `multi_tick` (accumulates
  over `duration_ticks` INTERACTs).
- **`duration_ticks`**: required for `multi_tick`, refused for `instant`.
- **`available_when`**: a quoted boolean expression. Where it is false, INTERACT at this
  affordance is masked. It is read in the pre-action state, against the same namespace as the
  affordance's commands: agent and global variables (meters included, by bare id) and this
  affordance's own affordance-scope variables, but not bound item state. Use `"true"` for always available.
- **`requires`**: a quoted boolean expression, checked when the interaction resolves (see
  [Interaction selection](#interaction-selection)). It never masks INTERACT. Use `"true"` for
  no requirement.
- **`interactions`**: a mapping from stage to command list. An `instant` affordance runs
  `on_start`. A `multi_tick` affordance runs `per_tick` on each tick of progress and
  `on_completion` when it completes. Unknown stage keys refuse, even with empty lists, and a
  non-empty list for a stage the interaction type cannot reach refuses. The commands are the
  [effects commands](effects.md), `let` included. A `delay` block runs at its due tick, or is
  dropped if the episode ends or the agent dies first
  ([delayed work](effects.md#delayed-work)).

Unknown names and non-boolean results refuse at compile time, at the line that wrote them.

## Interaction selection

Each world uses one affordance per INTERACT. Among the affordances at the agent's position
whose `available_when` held before the action, the first in the level's declaration order
whose `requires` holds receives it. `requires` is read when the interaction resolves: after
the step's movement and every rule scheduled before `resolve_affordance_access_and_occupancy`
(an `after_movement` INTERACT cost rule, for instance), against the state at that moment.
Where it is false the interaction does not happen at that affordance: the world's interaction
slot stays unset and the next co-located affordance resolves. The commands, progress and the
reported interaction all belong to the affordance that resolved.

## Recipes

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
affordance. A `multi_tick` affordance charges in `per_tick`, and its `requires` is read on each
tick of progress.

### A shared price

Written twice as a literal, the gate and the charge can drift apart: edit one and an agent can
interact without paying in full, or be refused while it can pay. Declare the price once, as a
variable, and read it in both places:

```yaml
# variables
- id: eat_price
  readable_by: [engine, agent]
  writable_by: [engine]
  scope: global
  type: scalar
  lifetime: episode
  semantic_type: custom
  exposed_to: [agent]
  expression: null
  initial_value: 5.0
  bounds: [0.0, 100.0]
  normalization: {kind: minmax, clip: true, min: 0.0, max: 100.0}

# affordances
requires: "energy >= 0.05 and money >= eat_price"
interactions:
  on_start:
  - modify: money
    value: money - eat_price
```

`exposed_to: [agent]` lets the agent see the price, and leaving it out keeps the price hidden. A
rule or command that writes `eat_price` then changes the gate and the charge together.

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
# variables.yaml
- id: mood_factor
  scope: agent
  expression: where(mood < 0.4, 0.7 + 0.3 * (mood / 0.4), 1.0)
  exposed_to: []
  # ...the other required fields
# affordances.yaml, WORK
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

The agent sees the hours only through what it observes. To give it an affordance's open state,
declare an expression variable over the same condition, `exposed_to: [agent]`, and it reaches
the observation as a `variable_element` token.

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

Each level requires an `affordances:` declaration, conventionally in
`levels/<level>/affordances.yaml`; a pack-scope declaration serves every level that declares
none. Filenames and additional subfolders are transport; fragments keep authored list order, and
duplicate affordance names fail with both source locations. Spatial placement belongs to the
level's [arena declaration](declarations.md#level-arenas). See
[declaration discovery](declarations.md).

## See Also

- [Effects commands](effects.md), including `let`
- [Expressions](expressions.md), including `time_in_window` and `acted_movement`
- [Variables](variables.md), for exposing derived state to the agent
- [The Universe Compiler](../architecture/COMPILER.md)
