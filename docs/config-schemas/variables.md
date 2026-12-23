# Variables and group members

Every pack supplies `variables` for world state and
[`groups`](groups.md) for the state of agents, items and affordances.
Both families use declaration version `"1.0"`. The compiler derives a
variable's scope from its container. Omit the old `scope` and
`item_profile` fields. See [declaration discovery](declarations.md)
for how the compiler finds these declarations.

A world clock belongs in `variables.declarations`. If the world has no
variables, keep the declaration with `declarations: []` and `traits: {}`.

```yaml
variables:
  version: "1.0"
  traits: {}
  declarations:
    - id: day_phase
      type: int
      lifetime: episode
      semantic_type: temporal
      initial_value: 0
      bounds: null
      expression: tick
      readable_by: [engine, agent]
      writable_by: [engine]
      exposed_to: [agent]
      normalization: {kind: cyclical_sin_cos, period: 24}
```

An agent's energy meter belongs in the agent group's `members`.
An item or affordance gets its own group.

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
          semantic_type: custom
          initial_value: 1.0
          expression: null
          bounds: [0.0, 1.0]
          readable_by: [engine, agent]
          writable_by: [engine]
          exposed_to: [agent]
          normalization: {kind: minmax, clip: true, min: 0.0, max: 1.0}
```

Declare the clock once. A level can use `day_length: {period_of: day_phase}` to
refer to this period. Redeclaring the same period as a numeric day length is an error.
`time_in_window(day_phase, 9, 17)` takes its period from the active level's resolved
`day_length`. Each level that uses the expression needs an active clock.

## Required variable meaning

Every variable declares `id`, `type`, `lifetime`, `expression`, `bounds`,
`readable_by`, `writable_by` and `exposed_to`. Supply exactly one
`initial_value` or `initial_value_mode`. Some kinds of state require the
literal form.

World, agent and affordance variables share one registry namespace.
An affordance variable has one row for each affordance in the world.
Each item group has its own namespace, so `apple` and `medkit` can each
declare `condition`. An [item group](groups.md#declaring-item-members)
may have no members. Any group may also declare
[collections](groups.md#declare-a-collection). These contain references
to live items and use the fields `id`, `type`, `capacity` and `holds`.

With `exposed_to: [agent]`, supply a `normalization` and a `semantic_type`. Use
`temporal` for time-derived state and `custom` for other variables. The type selects
a feature in the observation token and contributes to checkpoint identity. An
exposed global integer with `expression: tick`, `semantic_type: temporal` and
`cyclical_sin_cos` normalization can supply a level's `day_length.period_of`.

With `exposed_to: []`, omit `semantic_type` entirely. Even an explicit `null` is an
error. A hidden variable can still be readable by agents, carry state between
episodes or contribute to a reward. It has no observation token or clock period.

- The four storage scopes are `global`, `agent`, `item` and `affordance`.
  The compiler derives row counts from the groups and item arena.
  An authored `extents` block is invalid. To hide an agent member, set
  `readable_by: [engine]` and `exposed_to: []`.
- Use `type: scalar` for float32 storage and [`type: int`](#integer-indices) for exact
  signed 64-bit integers. Other types include `bool`, fixed and dynamic vectors,
  references and tensors. Tensor shapes and dynamic vector dimensions are explicit.
- **Lifetime:** `tick` resets before each step; `episode` resets with the environment;
  `persistent` retains state across episode resets, and the demo checkpoint saves it:
  checkpoint resume and live serving restore the saved value (tick and episode state is
  not saved; a resume starts a fresh episode). Authors choose this independently
  of filename or scope, subject to item-arena restrictions below. An `item_ref` may not be
  `persistent`: item rows are episode state (`reset()` clears the arena and respawns into the
  same rows), so a carried reference would name whatever the next episode puts there; it is
  refused at the declaration line. A persistent `agent_ref` is admitted: a world's agent row
  never changes.
- **Initialization:** an explicit `initial_value`, or a supported tensor
  `initial_value_mode`. Reference null is an explicitly unbound value. Omitting a
  reference initial value is not the same as declaring null. A lifetime reset re-runs
  the declared initializer: a literal and the deterministic modes (`zeros`, `ones`,
  `eye`) restore the same value; `random_normal` and `random_uniform` draw afresh on
  every reset of the variable's lifetime. Each world's draw is a function of the run
  seed, its world ID, its episode sequence, the tick and the variable — never of
  torch's global stream or of another world — so a run is reproducible per seed
  rather than frozen to its first draw. `shape`, `initial_value`, `initial_value_mode` and `initial_value_params` all
  enter `variable_schema_hash`.
- **Bounds:** required on every declaration, with no default: `bounds: [low, high]` or
  `bounds: null` (unbounded). Any scope may be bounded: `global`, `agent`, `affordance` and
  `item` state alike. A bounded variable is held to `[low, high]` inclusive: an action
  write or a transition rule clamps the rows it wrote when it commits, an affordance
  interaction clamps its interacting worlds' bounded state when its pipeline ends, and
  `clamp_and_validate` re-asserts every bounded
  variable's bounds each step (item state included), before expressions and terminals read
  it ([transition phases](#transition-phases-and-evaluation-order)).
  `fraction(x)` reads a bounded variable as `(x - low) / (high - low)`; `fraction()` of an
  unbounded one is refused (`EXPRESSION-FRACTION-UNBOUNDED`). `fraction(item.<name>)` scales
  by the bound item's own group bounds, so every group the item can belong to must bound
  `<name>`. Bounds are refused at parse on anything but a stored numeric `scalar`: on another
  type, on an expression variable (an expression is recomputed, never clamped; clamp inside
  it), and on a variable with `initial_value_mode` (a random draw could land outside them). The pair must be finite, ordered (`low < high`) and still distinct in
  float32 storage, and the literal `initial_value` must lie inside it. `bounds` clamp the stored value;
  `normalization` shapes what the agent observes. They are declared separately: an exposed
  variable's token carries both, and a clipping normalization narrower than the bounds saturates
  the observation inside the declared range.
- **Meters:** a meter is an ordinary variable: a stored `agent`-scope `scalar` with `bounds`,
  `exposed_to: [agent]` and a bounded normalization. Its per-tick rates and cascades are
  [rules](rules.md) and its lethal bounds are [terminals](terminals.md); there is no `bars`
  declaration. It publishes as a `variable_element` token in variable declaration order and is
  read and written by its bare id, like any other variable.
- **Declare `expression` on every variable.** Use `expression: null` for stored state,
  including every item and affordance variable. A global or agent `scalar`, `int` or `bool` can
  instead supply a formula. The formula needs a literal `initial_value`, which is also
  the history seed a `lag` of it reads before the episode has history
  ([history operators](#history-operators)). Dependencies are resolved and ordered before
  execution; a cycle refuses unless a `lag` read closes it. Scalar expressions can produce integers or floats.
  A read of that scalar has type float32, including when the compiler substitutes its
  formula into a rule or command.
  The compiler checks that a global expression produces one value per world
  and an agent expression produces one value per agent. An agent expression may read
  any global variable by bare name; the global profile evaluates before the agent profile
  each tick, so an agent expression sees this tick's global value. A global expression may
  not read agent state (scope widening); it refuses at compile, except inside an
  [agent reduction](#agent-reductions) (`sum_over(energy, where: true, empty: 0.0)`).
  A variable id follows `[A-Za-z_][A-Za-z0-9_]*`. Expression keywords such
  as `true`, `false` and `and` are unavailable. For bare ids, also check the
  [reserved names](#one-spelling-per-reference). The compiler rejects a vector or tensor
  as the result of an expression variable. Read a declared vector through a function
  that consumes it (`distance`, `within_radius`, `gather`). The compiler proves every
  call's row axis from the function registry (`expressions.md`, Function Reference): a
  position function (`distance_to_affordance`, `in_range`) is one row per agent and so
  belongs to an `agent` variable or inside a global variable's reduction. Positions
  are live from the first observation because `reset()` lays out affordances and
  positions before the instant-0 evaluation. A draw (`uniform`, `normal_dist`) is one
  per row ([random draws](#random-draws)). An agent reduction (`sum_over`) returns
  one row per world from a per-agent argument. Every other function joins its arguments' axes. A constant belongs in initialization.
- **Exposure:** an empty list means hidden. Exposed variables require a supported bounded
  `normalization`; normalization on a hidden variable is refused. An exposed vector or tensor
  publishes one token row per element, with the element's coordinates in the row. A 9 × 27 grid of
  flags adds 243 rows to every observation. An exposed tensor can have at most eight axes. Exposure does not confer
  new privacy guarantees. **Exposure composes through expressions, and that is the author's
  responsibility:** `readable_by` gates who reads a variable by name, not what its
  information reaches. An exposed expression over `readable_by: [engine]` inputs
  (`hidden_score * immutable_scale`) compiles and publishes their combination in the agent's
  observation; the engine-only variables themselves never get a token row. If an input must
  stay hidden, do not expose an expression that reads it. An expression variable's value must be
  finite: one that divides by zero (or otherwise produces NaN/inf, or leaves a function's
  domain) compiles and, in a live world, raises an expression domain error at its profile
  evaluation (`Expression at profile <id> is outside its domain in worlds (...)`), loudly and
  data-dependently, whether or not it is exposed; guard the divisor
  (`where(d != 0.0, n / d, 0.0)`, or `d != 0.0 and n / d > 0.5` in either order for a
  condition). A done
  world's frozen state does not raise: a marked row there keeps its current value. See
  [expressions.md](expressions.md#world-axis).
- **Semantic type:** `temporal` or `custom`. An exposed variable's token descriptor carries
  it as a one-hot; a global `temporal` variable with `expression: tick` and a cyclical
  normalization is the pack's clock. The former members `bars`, `spatial`, `affordance` and
  `effects` named groups of the deleted grouped observation vector and fail validation.

Tensor modes `zeros`, `ones` and `eye` can lower to exact declared literals for token
identity. Exposed random initializers are refused because token identity needs an exact
literal initial value and a random draw has none. Irrelevant, conflicting or malformed
initialization parameters fail validation.

**A batch contains independent single-agent worlds.** Each agent has its
own world. A variable declared in `variables.declarations` holds one
value or declared payload per world. A global expression reads agent
state only inside an [agent reduction](#agent-reductions). An action
write cannot target a global. Each world reads and writes its own rows.

- An affordance interaction, item program or effect writes only within
  its own world. Once the agent is done, rules and effects stop writing
  in that world.
- a transition rule advances each world's global while that world's agent is active;
- global and agent profile expressions read their own world's globals;
- each world's observation publishes its own row, and the reward reads its own row;
- persistent-lifetime save and restore carry every world's row.

The engine `tick` is a global like any other: all worlds step in lockstep, so the engine
writes the same instant into every row. Episode resets are batch-wide for the same reason:
every world's episode- and tick-lifetime state is re-initialized together. Items are per world
too (their own spawns, state and arena rows; see [items](items.md)), so an item spawn predicate
is evaluated per world: each world spawns when it holds for that world's values.

`affordance` state is per world too: one row per affordance in each world (storage
`[worlds, affordances, ...]`, the world axis engine-internal as for `global`). An action
with a declared `source_affordance` can read and write that row of its world's affordance
state in `writes`. A transition rule on affordance state advances a world's rows while that world's agent is
active, and may read a global, which is its own world's value spread along that world's
affordance rows. An affordance rule still may not read agent state. An effect cannot read
an affordance variable. It can address a declared collection such as
`Workshop.inbox`. Persistent save and restore carry every
world's rows.

### Per-affordance initial values

Give every [affordance group](affordances.md) the same variable ids in the
same order, with the same types, access, exposure, lifetimes, expressions,
normalization and bounds. Each affordance group has `capacity: 1` and
`identity: observed`. Collections may differ between groups. Use
`members: []` for a group with neither variables nor collections.

Each group can give a scalar its own initial value. These two entries in
`groups.groups` give WORK and SLEEP different yields.

```yaml
- name: SLEEP
  kind: affordance
  capacity: 1
  identity: observed
  members:
    - id: yield_amount
      type: scalar
      lifetime: episode
      readable_by: [engine]
      writable_by: [engine]
      exposed_to: []
      bounds: null
      expression: null
      initial_value: 1.0
- name: WORK
  kind: affordance
  capacity: 1
  identity: observed
  members:
    - id: yield_amount
      type: scalar
      lifetime: episode
      readable_by: [engine]
      writable_by: [engine]
      exposed_to: []
      bounds: null
      expression: null
      initial_value: 22.5
```

The compiler maps each value to its level's affordance rows by name.
An `initial_value` mapping keyed by affordance name is invalid in a group.
For a nonscalar member the initial values must agree across all groups.

**Reading an affordance row.** Inside an affordance's own pipeline, its interaction
commands, its `available_when` and its `requires`, a bare affordance-scope id reads the row of the
affordance being evaluated: one value per world, combinable with any other scalar
(`energy + yield_amount`). Delayed commands keep the row of the pipeline that scheduled
them. That pipeline cannot write the row. Use a transition rule or an
[action write bound to that row](enabled_actions.md#selecting-a-place-once).
Item programs, effects, drive terms, terminals and global or
agent expressions refuse a scalar read of it, and the refusal says where it can be read.

**Exposure.** An affordance-scope `scalar` may declare `exposed_to: [agent]`. It publishes
one `variable_element` row per affordance slot of the level, bound to the affordance token's
own slot (`<id>[<affordance slot>]`). Each row reads its affordance's row of this world's
storage, and is present exactly when its affordance token is: an undeployed affordance's row
is absent, and under partial vision a row is hidden (presence and payload zeroed) whenever its
affordance is. A row's static descriptor is the variable's, with that row's own declared
initial value; the owner lanes carry no slot index. Vectors and tensors in affordance scope
cannot be exposed.

<a id="references"></a>

**References stay in their world.** An `agent_ref` in world w holds world w's agent or null
(-1), and an `item_ref` an item row of world w or null: every write is checked, in every
scope, in the item arena and on restore, and a violation is an engine defect. A constant
reference is every world's value, so it is refused at compile: a reference `initial_value`
other than null/-1 (at the declaration's `file:line`) and a constant write expression other
than -1 (`VTC-WRITE-TYPE`). A transition write into a reference must be provably world-local,
by a syntactic rule: -1, `agent_id` (into an `agent_ref` only), a read of a reference of the
target's type, or `where(...)` / if-then-else choosing between those. Any other integer can
name another world's row and refuses at compile (`VTC-WRITE-TYPE`).
The agent source of a [`for_each` loop](effects.md#for_each-command) follows the same rule.
Use [`is_null(owner)`](expressions.md#logic-and-masks) to test for a cleared reference and
`not is_null(owner)` for an assigned one. This works for all four reference types, including
`affordance_ref` and `effect_ref`. Comparing a reference directly to an integer is a type error.

`agent_id` is an `agent_ref`: the acting agent. It is not a number, because the row it holds
depends on the order of the worlds in the batch. Arithmetic on it, a comparison with a number
and a write into a numeric member are refused. To make worlds differ, use a
[random draw](#random-draws), which follows the world and not its place.

With one agent per world, an `agent_ref` is a nullable self-pointer (bind it with `agent_id`); there is no
traversal spelling (`x.vfs.y`, `x.bar.y`): the referenced agent is the world's own, read by bare
id.

`gather(values, index)` and `scatter(base, index, update)` index the element axis of a
vector or `tensor1d` inside one world's value; a scalar argument (a meter, a scalar
variable) has no element axis and is refused at type check, since its only row axis is
the batch of independent worlds.

**Non-goal: cross-world quantities.** There is no spelling for a value that reduces over
worlds (a batch-wide total, mean or maximum of a global or agent variable). Each world is independent, so such a
value would leak one world's events into another world's observation or reward, so its
absence is the contract, not a gap. A multi-agent world will be a new declared parameter
(agents per world), not a reinterpretation of `global`.

**Token identity and the brain.** A `token_set` brain reads an exposed variable as a token
carrying its declared parameters (scope, semantic type, normalization kind and bounds, dtype,
lifetime, declared initial value, element count, tensor shape) and its [traits](#traits), never its
name, so two variables declared alike are one token twice unless the brain gives each its own
learned embedding. Which brains refuse such a pair, which compile it with a stamp, and how learned
identity and traits carry to another pack is in
[brain: does my brain know which variable is which?](brain.md#does-my-brain-know-which-variable-is-which).
Every other token-spec refusal —
exposure rules (`[TOKEN-EXPOSURE]`), item or effect capacity (`[TOKEN-CAPACITY]`), and
declared parameters that cannot enter a token (`[TOKEN-SPEC]`) — is a stage-7
`CompilationError` located at the subject declaration, never a bare `ValueError`.

## Integer indices

Declare a changing vector index with `type: int`. These two agent group members
keep the index exact and publish a separate observation.

```yaml
- id: cursor
  type: int
  lifetime: episode
  initial_value: 0
  expression: null
  bounds: null
  readable_by: [engine, agent]
  writable_by: [engine]
  exposed_to: []
- id: visible_cursor
  type: scalar
  lifetime: episode
  semantic_type: custom
  initial_value: 0.0
  expression: cursor
  bounds: null
  readable_by: [engine, agent]
  writable_by: [engine]
  exposed_to: [agent]
  normalization: {kind: minmax, min: 0.0, max: 2.0, clip: true}
```

For a three-element `vecNi` named `cells`, `gather(cells, cursor)` reads the selected
integer. A `modify` command targeting `cells` can store `scatter(cells, cursor, 7)`.
An `overwrite` action write targeting `cursor` with expression `(cursor + 1) % 3`
then advances that world's index. The valid indices are 0, 1 and 2. A selected
out-of-range index raises an [expression domain error](expressions.md#world-axis).

- The registry stores one signed 64-bit integer per `agent`, `global` or `affordance`
  row. Use an integer literal from −2⁶³ through 2⁶³ − 1 for `initial_value`. The
  compiler rejects `1.0`, `true`, `null` and quoted numbers. The item arena uses
  float32 and cannot store an `int` variable.
- Agent and global formulas, `modify`, action writes and transition rules must
  produce `int` values for an `int` destination. Integer overflow raises before
  any clamp. A categorical sample can store its index in an `int` variable.
- Declare `bounds: null`. Variable bounds use float32. A write can still use an
  inclusive `clamp`, such as `[0, 2]`. Both endpoints must be whole numbers between
  −(2⁵³ − 1) and 2⁵³ − 1 so that the write schema can represent them exactly.
  Prefer integer literals. Validation checks the numbers decoded from YAML.
  A decimal literal may have rounded during decoding before validation runs.
  Use `clamp: null` for the full signed 64-bit range.
- To expose an integer directly, use `cyclical_sin_cos` and a positive
  signed 64-bit integer period. The publisher takes the remainder in
  integer storage before converting the phase to float32 features.
  To show a bounded scalar instead, hide the integer with
  `exposed_to: []`. The separate `visible_cursor` expression above publishes
  0, 0.5 or 1. Use `cursor` for indexing. A scalar projection may round
  large integers.

## Item state and supported consumers

Declare an [item variable](items.md#declaring-item-members) under the matching
item group with `lifetime: episode`, `expression: null` and a scalar,
boolean or reference literal. Only exposed members declare `semantic_type`.
The arena stores item state in a shared float32 tensor. A pipeline reads
each value in its declared type, so `not item.flag` reads a boolean and
`item.owner` can hold a reference. Item members cannot use expression
evaluation, vectors, tensors or alternate lifetimes.

Global/agent registry observation supports float32-backed scalar, floating vector and tensor
state, and an `int` scalar with [`cyclical_sin_cos`](#integer-indices). Registry booleans,
integer vectors and references cannot be
exposed by the current publisher and fail compilation. Item booleans/references use its
float-backed arena and remain supported. An observed reference is its number within its own
world, or -1 for none: 0 for the world's agent, the arena slot for an item. It reads the same
wherever the world sits in the batch. Ordinary named reward inputs require scalar or
boolean global/agent state; other scopes/shapes need a separately implemented reduction.

Expressions are evaluated mark-and-sweep: each tick the compiler-derived marks and their
in-profile dependencies are evaluated in dependency order, and a static input is read at its
current runtime value, never its declared literal. There is no evaluation-mode or
debug-logging setting; a `variables` declaration carrying `evaluation_mode` or
`debug_logging` fails validation as an extra field.

Exposed item members follow their item's visibility. A placed or attached
item with a position can publish. A detached item without a position
stays hidden even if a collection lists it. The
[item token](items.md#item-observations) and the member rows share an
arena slot coordinate. An affordance can expose scalars, one row per
affordance.

Use [`count(bag)` or `count(bag, apple)`](expressions.md#named-collections)
if the agent declares a collection named `bag` that accepts apples.
The result is an integer. An agent expression can store it. To expose
it, convert the count to a normalized scalar as in
[integer indices](#integer-indices). The collection itself publishes no
variable row.

A custom action's `when`, an item action's `where`, an affordance's
`available_when` and `requires`, and command lists can read a collection
directly. A command sees earlier membership changes in its list. A
stored expression variable holds its last committed value until the
next evaluation.

The following consumers accept different inputs.

| Consumer | Accepted variable input |
| --- | --- |
| Registry observation | Global/agent float32-backed state with bounded normalization, or an `int` with `cyclical_sin_cos` |
| Item observation | Item group member with scalar, boolean or reference state |
| Action write values and conditions | Agent and global variables, `agent_id` and members of the declared `source_affordance` by bare id. |
| Commands in effects, actions and interactions | Global and agent variables by bare id, the bound item's state as `item.<x>` and an affordance's own row in its interaction. |
| Item spawn predicates and terminal predicates | Global/agent variables (meters included) by bare id |
| Drive terms and the intrinsic weight | Global/agent variables (meters included) by bare id, `fraction(x)` of a bounded one; see [drive](drive.md) |

Symbol registration alone does not supply affordance-state reductions or arbitrary tensor
operations to a consumer. Command expressions must satisfy that consumer's type contract.

## Transition phases and evaluation order

Action writes (`actions.custom_actions[].writes`) and transition rules
(`rules[]`) name a `phase`. The phase graph is closed and is
exactly the schedule `step()` executes, in this order:

1. In the action phases, the engine performs the following operations.
   - `before_movement` reads the previous commit.
   - Movement follows. Each action's [`move` function](movement.md#order-in-a-tick) decides a vector, the space
     resolves it, and the `after_move` function reacts. Each function commits before the next step.
   - `after_movement` runs after movement, velocity updates, item
     actions and custom action commands.
   - Before `resolve_affordance_access_and_occupancy` the engine resolves
     the attempt once. In declaration order it chooses the first reachable,
     available offer that meets `requires`. An author can charge for an
     attempt or for a successful interaction. See [interaction selection](affordances.md#interaction-selection).
   - `resolve_affordance_access_and_occupancy`, `after_access`,
     `advance_interaction_progress`, `after_interactions` and
     `after_completions` are successive snapshots after resolution.
     Each sees the previous phase’s commit.

   A rule at `after_movement` therefore runs after movement and before interactions
   resolve. A rule at `before_movement` runs before movement.
   `interacted()`, `completed()`, `interrupted()` and `interaction_progress()` require the interaction
   result, so a rule that calls them at
   `before_movement` or `after_movement` refuses at compile.
2. `tick`, then `after_tick`; then scheduled effects tick.
3. `after_effects`, `clamp_and_validate`.
4. The clock advances. Item expiry clears the slots of expired instances,
   then surviving items age.
5. Global and then agent expressions run once. A stored collection count
   sees this step's insertions, discards, removals and expirations.
6. [Terminal checks](terminals.md) use the committed values. Scheduled
   respawns then check their predicates against the new instant.

Every rule and action write in a step reads the `tick` the step began on: the clock advances
after `after_effects`.

An action write is admitted only in group 1, the phases that run with the tick's actions.
A write scheduled at any later phase is refused at compile with its `actions.yaml`
`file:line`; an unknown phase name is refused the same way for action writes and
transition rules.

An action can write its acting agent's variables. With `source_affordance`
it can also write members of the named affordance in that world, using ordinary
compositions at any action phase. Each condition and value reads the bound
row at phase entry. Select an outcome in one phase and use it in the next
to [update typed holders](enabled_actions.md#selecting-a-place-once).
The binding applies only to `writes`. A custom action's `when` and `commands`
retain their own read contexts. Targets of scope `global`, `item` or an
unbound `affordance` fail at the write's `actions.yaml` location.

The special compositions `claim_if_free` and `capacity_claim` require that
bound affordance and the phase `resolve_affordance_access_and_occupancy`.
Whether a pack compiles never
depends on `num_agents`. A transition rule applies at any phase of the graph. After the
transition the brain’s [bound drive](drive.md) determines payment,
including the declared treatment of novelty from the learner.

A write's expression and condition are shape-proved as well as type-checked. A read has
its scope's shape: `agent` variables, meters and `agent_id` are one per agent,
`affordance` is one per affordance in a rule and one per world in a source-bound
action write. A `global` is scalar. Values of two different shapes do
not combine. The result must fit the target: an action write and its condition take
scalar or agent-shaped values; a transition-rule write to a `global` target takes scalars
only, to `agent` scalar or agent-shaped values, and to `affordance` scalar or
affordance-shaped ones. A misfit refuses at compile (`VTC-WRITE-TYPE`) with the write's `file:line`.

Two further write rules hold for action writes and transition rules alike, refused at compile
(`VTC-WRITE-TYPE`, at the write's `file:line`):

- **A vector or tensor target takes a constant.** A write expression is one number per row;
  on a `vec*`/`tensor*` target it fills every element. A constant (a literal, or an expression
  variable that is itself constant) fills them identically everywhere. A value that reads
  state — a variable, a meter, a global — would be spread over the elements
  implicitly, so it is refused; declare a scalar variable for a per-row quantity. (An
  occupancy claim can use a varying value for a single element. Filling a
  multi-element row or slot still requires a constant.)
- **`clamp` bounds a number.** Supply two finite numbers in ascending order. Equal
  endpoints are allowed. Action and rule writes store clamp endpoints as binary64
  numbers. The compiler rejects an integer endpoint if conversion would round it
  or overflow. For example, 2⁵³ + 2 is exactly representable while 2⁵³ + 1 and
  2⁶³ − 1 would round. A decimal literal may already have rounded when YAML
  decoded it. An integer vector write truncates fractional endpoints
  toward zero and preserves in-range elements exactly. A clamp entirely outside
  the signed 64-bit range is invalid for those vectors. [Integer scalars](#integer-indices)
  require whole-number endpoints. A `clamp` on a `bool` target (a truth value) or on an
  `agent_ref`, `item_ref`, `affordance_ref` or `effect_ref` target (a row index, which a clamp
  would rewrite into another row) is refused; write `clamp: null`. A `claim_if_free` stores its value as written and also
  requires `clamp: null`. A `capacity_claim`'s clamp
  declares its slot count. The compiler requires a target with a slot axis and
  an integral high endpoint from zero through the width of that axis. A zero
  count selects nothing. A numeric vector stores numbers without the
  locality checks and remapping of an `agent_ref`.

A transition rule may target a bounded variable, such as a meter (`variable_id: satiation`).
It commits as an action write does — masked by its world's activity, composed, clamped by the
write's `clamp` — and when its phase commits, each row the write fired in is held to the
variable's declared `bounds`. A world whose
write did not fire is not clamped, whatever another world wrote: the batch is independent
worlds. So no later reader — a rule in a later phase, a cascade, an effect, a terminal
condition — ever sees a written row of a bounded variable outside its bounds:
`satiation += -5.0` at `tick` leaves satiation at its lower bound, and
the starvation cascades that tick read that bound, not `-4.x`. The writes of one phase compose
first and each written row of the committed variable is clamped once, so two `additive_delta`
writes of `+0.8` and `-0.8` in one phase cancel. An action write to a bounded variable is held
to its bounds the same way, in the rows it fired in.
`clamp_and_validate` then re-asserts every bounded variable's bounds as the end-of-transition
invariant. An unbounded (`bounds: null`) target has only the clamps declared on individual writes.
Schedule any write the terminal must see at `clamp_and_validate` or earlier.
`evaluate_terminal_conditions` is not a phase and refuses as an unknown name.

Expressions are evaluated once per instant, after every transition phase that writes VFS
state (action writes, scheduled effects, transition rules) and after
`clamp_and_validate`, so an expression always reads this tick's writes, with bounded variables
already clamped.
The observation describes the state the next action is taken in: within a step the
action, its transitions and effects run at instant k (engine `tick` = k); the clock then
advances to k+1, and expressions, terminal conditions, item respawn predicates and the
observation all see k+1, as does every `available_when` that gates the next action.
`reset()` runs the same tail at instant 0, evaluating expressions before the initial item
spawn and the first observation, so no expression ever shows its declared literal or a
previous episode's value. An expression derived from `tick` is therefore `episode`
lifetime, like `tick` itself.

**Action writes and transition rules share one phase-entry snapshot.** They
evaluate their conditions and expressions before any of those writes commit.
[Composition](rules.md#writes-that-share-a-target) determines the result.

Suppose `satiation` starts at 0.8. In one phase an action at priority 0
overwrites it with 0.5 and a rule at priority 1 overwrites it with
`satiation * 0.5`. The rule reads 0.8, so its overwrite wins with **0.4**.
Reversing the priorities gives **0.5**. Moving the rule to a later phase
lets it read the action's committed 0.5 and gives **0.25**. The same
answers hold when the rule uses a named pure expression for the calculation.

A write, rule, command or spawn predicate reads a pure expression variable
against the state visible at that point. This holds for both `episode` and
`tick` lifetimes. The compiler resolves static information such as bounds
and day length. The formula still reads changing state when used.

For example, let `stock` start at 2 with bounds `[0, 10]`. Define
`portion` as `fraction(stock)` and `enough` as `portion >= 0.5`.
An `after_effects` rule that tests `enough` behaves exactly like one
that tests `fraction(stock) >= 0.5` directly.

| When another rule sets stock to 8 | Reading in the test | Does it fire? |
| --- | ---: | --- |
| Earlier in `after_interactions` | 0.8 | Yes |
| In the same `after_effects` phase | 0.2 | No |
| On the previous turn, with stock still at 8 | 0.8 | Yes |

A command pipeline is sequential. Reading `portion` before and after
setting stock to 8 gives 0.2 then 0.8. To keep an earlier answer,
write `enough` to a Boolean state variable before changing the stock.
That assignment keeps the answer until the variable changes or resets.

Within one expression or combined guard, repeated reads of the same
pure formula share its calculation. For example, `portion + portion`
computes the fraction once for the current rows. A new write, command
or item binding evaluates it again. Give a reusable calculation a name
to share it. Two separate calls to `uniform` still make two draws,
including a call in a discarded branch.

Each use checks its own selected rows. Guarding one read of a quotient
leaves any other read responsible for handling a zero divisor. The
profile also evaluates its formula independently on live rows. Put
the guard in the definition to protect every use.

History operators, agent reductions, collection reads, position functions, interaction reads and random draws
depend on the evaluation context. The compiler keeps these expressions in
the profile. A write reads their stored result from the previous step or
`reset()`. For example, a rule that reads the episode variable `sleep_progress`
sees the last observation. Calling `interaction_progress("SLEEP")` directly
in the rule reads the current step once interactions resolve.

If `rate` is an episode variable defined as `uniform(0.0, 1.0)`, two
readers of `portion * rate` use the current portion and the same saved
rate. If the formula itself contains `portion * uniform(0.0, 1.0)`,
the profile stores the whole product, including the portion at sampling time.

A `tick`-lifetime expression of this kind has no stored value
while the transition phases run, so a write or rule reading it refuses at compile
(`VTC-WRITE-TYPE`). A write may call a draw itself (the transition phases carry the world
streams) but not a history operator or a position function: name that quantity as an
expression variable and read it. Hashes: the write keeps its authored text as identity,
and the expression enters `vfs_hash` through the expression schema hash.
A variable that carries an `expression` is owned by it: an action write, transition-rule
write or command-pipeline write (effect, affordance interaction, item hook) that targets it
would be overwritten by evaluation, so it refuses at compile (`UAC-STATIC-WRITE`) at the
write's `file:line`, naming the expression variable's declaration `file:line`.

## Observe an unfinished interaction

`interaction_progress("SLEEP")` reads the fraction of a multi-tick
interaction that is still in progress. The engine divides ticks already
spent by the declared duration in ticks. This is the same value the viewer
and recordings show. A different, instant or undeployed affordance reads
zero. The pack must declare the name.

For a three-tick sleep the first two successful steps read `1/3` and
`2/3`. The third completes the interaction and clears the counter.
On that step `completed("SLEEP")` is true and progress is zero. Waiting,
moving away or failing a requirement interrupts the interaction. Progress
returns to zero with no completion. On that step `interrupted("SLEEP")`
is true, even if another offer succeeds. The next success starts at `1/3`.
A reset clears both the counter and completion.

Add this entry to the agent group's `members` to give the agent a normalized
scalar in the next observation.

```yaml
- id: sleep_fraction
  type: scalar
  lifetime: episode
  readable_by: [engine, agent]
  writable_by: [engine]
  exposed_to: [agent]
  semantic_type: custom
  bounds: null
  initial_value: 0.0
  normalization: {kind: minmax, clip: true, min: 0.0, max: 1.0}
  expression: 'interaction_progress("SLEEP")'
```

A transition rule can call the function directly from
`resolve_affordance_access_and_occupancy` onwards. An agent expression and
a drive term see the result after interactions resolve. A potential cannot
read this step's interactions.

## Random draws

`uniform` and `normal_dist` run in global and agent variable expressions, action writes and
transition rules (and in effect and interaction pipelines; an item spawn predicate carries
no randomness and refuses, naming the expression-variable route). **One independent draw per
element of the expression's context**: a global expression draws once per world, an agent
expression or an action write once per agent row (one agent per world), a rule once per
row of its target (per world, or per `[world, affordance]` row on an affordance target); the
arguments are numbers, and an argument that carries those axes shapes the draw. A
literal-only call, `uniform(0.0, 1.0)`, still draws once per element, never once for the
whole batch, so an agent expression over it is per-agent state and compiles as `agent` scope.
A draw is never a compile-time constant: `where(uniform() < 0.5, -1, 0)` into a reference is
refused as not provably the writing world's, whatever the global seed.

VFS draws are **counter-based** (`townlet.vfs.random_draws`): every value is a pure function
of the run seed, the episode, the engine tick, the **draw site** and its world and element,
mixed with splitmix64 into a uniform float (normals by Box-Muller). A draw site is the owner
— the expression variable's id, the transition rule's id and write index, the custom
action's name and write index — plus the call's position among the owner's draws. So:

- world w's draws are the same whatever the batch size and whatever any other world does;
- moving a declaration to another file, reordering declarations, or adding an unrelated
  random mechanic re-rolls nothing else (renaming the owner does re-roll its own draws);
- each write sees the same rule-level condition draws for the same tick,
  world and element. Each write's own `condition` and `expression` have
  independent sites and can give the writes different outcomes.
- the environment binds its simulation seed when it starts. Training uses
  the effective run seed and held-out evaluation uses its evaluation seed.
  Seeding the process later leaves both unchanged.

Use `inspect --level` to see which values readers share. The JSON field
`sampled_variables` names each sampling variable, its site and its scope.
For instance, two references to `rate` read one result from `var:rate`.
In `rule_writes`, `rule_condition_draws` identifies the common site, number
of sampling calls and target scope. It is null when the rule condition
draws nothing. A repeated expression in a write's own condition has its
own draw even if the text matches the rule condition. Inspection consumes
no draws.

The checkpoint's `vfs_random_state` records the draw scheme, seed and ordered
world IDs with their accepted episode sequences. These reconstruct each
world's VFS draws on resume. [Command draws](effects.md#command-draws) have
their own scheme and count repeat executions per site and subject within a
tick. An effect's `sample` never shifts a VFS expression draw.

A random expression variable is stored, never inlined into a write: a rule reading
`coin: uniform(0.0, 1.0)` sees the draw the observation showed, and `lag(coin, 1)` reads
its history like any other value. Both lifetimes are declarable; a `tick`-lifetime one has
no stored value while the transition phases run, so a write reading it refuses at compile
with `lifetime: episode` named. To redraw weather every four ticks, add this entry to `variables.declarations`.

```yaml
- id: weather
  type: scalar
  lifetime: episode
  semantic_type: custom
  initial_value: 0.0
  bounds: null
  expression: "where(tick % 4 == 0, uniform(0.0, 3.0), lag(weather, 1))"
  readable_by: [engine, agent]
  writable_by: [engine]
  exposed_to: [agent]
  normalization: { kind: minmax, min: 0.0, max: 3.0, clip: true }
```

## History operators

`lag`, `delta`, `moving_average`, `ema`, `rate_of_change`, `rising_edge` and
`falling_edge` read the past of a value. They run in global and agent variable expressions
only: an action write, a transition rule, an effect or a spawn predicate keeps no history,
so name the quantity as an expression variable and read that. Writes, rules, effects,
interactions and spawn predicates refuse a history operator at compile, by one predicate on
the function registry (every function whose `requires` names temporal history).

- **What they read.** The first argument names a value: a variable (`lag(public_state, 1)`),
  the clock `tick`, or a meter (`delta(energy)`). A computed argument
  (`rising_edge(tick > 1.0)`) has no history and refuses at compile; declare the predicate
  as its own (bool) variable and apply the operator to it. Depths and windows are positive integer
  literals. Supply `ema`'s alpha as a literal in `(0, 1]`. Invalid arguments fail at
  compile (`VFS-PROFILE-COMPILE`). The result has the argument's shape and type rules, so a
  global expression still cannot read an agent variable through `lag` outside an
  [agent reduction](#agent-reductions) (`sum_over(lag(energy, 1), where: true, empty: 0.0)` is admitted).
- **Storage and work.** All reads of a key share its deepest required
  history. A 300-tick lag across two worlds reserves 600 samples and two
  cursors. A moving average of 300 reads the current value and 299 past
  samples. The [resource estimate](declarations.md#resource-estimates) counts
  the rings, and a launch checks them against the memory its device has free.
- **One sample per instant.** After every expression of an instant has evaluated (reset's
  instant 0, then once per step), the engine records the committed value of each value
  some operator reads. `lag(x, n)` at instant t is x at instant t − n. Every other operator
  is defined through it: `delta(x) = x − lag(x, 1)`,
  `rate_of_change(x, w) = (x − lag(x, w)) / w`, `moving_average(x, w)` the mean of
  `x, lag(x, 1), …, lag(x, w − 1)`, `rising_edge(f) = f and not lag(f, 1)`,
  `falling_edge(f) = not f and lag(f, 1)`, and `ema(x, a) = a·x + (1 − a)·ema` of the
  previous instant.
- **Before the history exists.** History starts at each episode with every slot holding the
  value the argument had when the episode began, before instant 0 evaluated: a meter's
  initial value, a static variable's initial value, an expression variable's declared
  `initial_value` (not its first evaluation), and the clock's 0. So `lag(x, n)` before n
  instants exist is that value, `delta(energy)` is 0 at instant 0, and the running
  `ema` starts from it. Never an undocumented zero.
- **Self-reference.** A `lag` read is not a dependency edge: it reads the recorded past,
  which no evaluation order of this instant can change. So a variable may read itself, or
  close a cycle, through `lag` and through nothing else; a self-reference or cycle through
  any other read (including `delta`, `ema`, `moving_average`, `rate_of_change` and the
  edges, which also read the current value) refuses as a circular dependency. A
  counter in the agent group's `members` can therefore read its own previous
  value. The example's `initial_value` seeds the count. It tracks ticks since
  the last increase in energy, so eating can also reset it. To track only
  sleep, use `completed("SLEEP")` as the condition in a pack that declares
  the SLEEP affordance.

  ```yaml
  - id: time_since_last_sleep
    type: scalar
    lifetime: episode
    readable_by: [engine]
    writable_by: [engine]
    exposed_to: []
    initial_value: -1.0                # lag at instant 0 is -1.0, so the first tick reads 0
    bounds: null
    expression: where(delta(energy) > 0.0, 0.0, lag(time_since_last_sleep, 1) + 1.0)
  ```
- **Lifetime and reset.** History is episode-scoped for every lifetime: `reset()` discards it
  and instant 0 starts it again from the episode-start values. A `persistent` variable's
  episode-start value is the value it carried across the reset, so `lag(p, 1)` at an
  episode's instant 0 is exactly the previous episode's last value (an accumulator
  `p: lag(p, 1) + 1.0` continues), while every deeper lag of `p` reads that same carried
  value until the episode has that much history; the previous episode is not history.
- **Resume.** Checkpoints are written between episodes and resume starts with `reset()`, so
  the persistent snapshot alone reproduces history exactly; history is not checkpointed.
- **Done worlds.** A world whose agent is done is frozen: its history does not advance (its
  expressions keep evaluating, over that frozen history).
- **Identity.** The compiled artifact carries `vfs_history_spec`, the history depth of every
  value read; it is derived from the expressions, whose canonical form (operator, literal
  depths, windows and alphas) is part of `vfs_hash`, so changing a `lag` depth refuses resume.

## Agent reductions

A reduction selects agents in the current world and returns one scalar for that world.
For example, `mean_over(health, where: health > 0.0, empty: 0.0)` returns the mean
health of agents with positive health. A world currently has one agent. When that
agent passes the filter, the result is its health. When the filter is false, the
result is `0.0`. Other worlds never contribute. There is no group argument.

Write the per-agent value first, followed by the two required clauses in order.

- The **value** must produce a number or boolean per agent. You can use an agent
  variable, arithmetic, a position function or a history operator over stored agent
  state, where the context serves it. A constant, a global or a reduction alone
  gives one value per world. Combine a world value with agent state if needed,
  as in `max_over(energy - mean_over(energy, where: true, empty: 0.0), where: true, empty: 0.0)`.
- **`where:`** takes a boolean expression per agent or per world. Use `where: true`
  to select every agent.
- **`empty:`** takes a world scalar of the exact result type. This expression
  supplies the result whenever no agent passes the filter. A domain error from
  an excluded value or an unused fallback does not affect the result. A domain
  error in the filter itself still fails the active world.

| Functions | Per-agent value | Result | Example `empty:` |
|---|---|---|---|
| `sum_over`, `min_over`, `max_over` | int or float | same type as the value | `0` for int, `0.0` for float |
| `mean_over` | int or float | float | `0.0` |
| `any_over`, `all_over` | bool | bool | `false` or `true` |

To count true values, write `sum_over(where(flag, 1, 0), where: true, empty: 0)`.
The result has no declared bounds. For scaled inputs, use
`mean_over(fraction(energy), where: true, empty: 0.0)`.
See the [function reference](expressions.md#agent-reductions).

A reduction can appear in a global expression variable or a transition rule with
a `global` or `affordance` target. For any other consumer, including a drive term,
terminal condition, spawn predicate or action, declare a global expression variable
and read it by name. A rule with an `affordance` target cannot call `completed()`,
`interacted()`, `interaction_progress()` or `acted()`, even inside a reduction. Use a global-target rule to
store a count of interactions for a drive.

Reduction expressions cannot read item or affordance state, use `agent_id`, draw
random numbers, or read an agent expression variable, even under `lag`. Global
expressions run before agent expressions, so such a read would see an older value.
Write the calculation directly in the reduction. For example, the following
entry in `variables.declarations` uses each agent's stored energy.

```yaml
- id: lowest_energy
  type: scalar
  lifetime: episode
  readable_by: [engine, agent]
  writable_by: [engine]
  exposed_to: []
  initial_value: 0.0
  bounds: null
  expression: "min_over(fraction(energy), where: true, empty: 0.0)"
```

The profile stores the result of a global expression variable that contains a
reduction. A rule, command pipeline or spawn predicate reading this variable
receives the stored value. Use `lifetime: episode` for these reads because
tick-lifetime state resets before the consumer runs. A rule that needs the
value at its own instant can evaluate the reduction directly.

## Traits

A trait names a role shared by one or more entities. Declare each mapping
even when empty, using `{}`. A group's own traits and those of its members
describe different things.

| Mapping | How to name a participant |
| --- | --- |
| `variables.traits` | A world variable id, such as `day_phase`. |
| `groups.member_traits` | A group name and variable id, such as `agent:energy` or `cell:charge`. Collections cannot carry a variable trait. |
| `groups.traits` | An item group with `identity: observed`. |
| `effects.traits` | An effect id. |
| `affordances.traits` | An affordance name in the effective behaviour declaration for the level. |

In this example the `cell` group plays the `power_source` role. Its
`charge` member and the agent's `fuel` member share the `consumable`
role. The pack also needs an [item behaviour](items.md#catalog-configuration)
with `id: cell` and room for at least one instance.

```yaml
groups:
  version: "1.0"
  traits:
    power_source: [cell]
  member_traits:
    consumable: ["agent:fuel", "cell:charge"]
  groups:
    - name: agent
      kind: agent
      capacity: 1
      identity: observed
      members:
        - id: fuel
          type: scalar
          lifetime: episode
          expression: null
          initial_value: 1.0
          bounds: [0.0, 1.0]
          readable_by: [engine, agent]
          writable_by: [engine]
          exposed_to: [agent]
          semantic_type: custom
          normalization: {kind: minmax, clip: true, min: 0.0, max: 1.0}
    - name: cell
      kind: item
      capacity: 1
      identity: observed
      members:
        - id: charge
          type: scalar
          lifetime: episode
          expression: null
          initial_value: 1.0
          bounds: [0.0, 1.0]
          readable_by: [engine, agent]
          writable_by: [engine]
          exposed_to: [agent]
          semantic_type: custom
          normalization: {kind: minmax, clip: true, min: 0.0, max: 1.0}
```

Use identifier names for roles. Each list must be nonempty and contain
distinct names. Membership order does not affect the hash. One entity can
have several traits. A trait can include a hidden member, but hiding a
member also hides its token.

Write the required mappings in every declaration fragment. For a given
mapping, declare each role in one fragment. It may list participants
declared in another fragment of the same family. A level that replaces
the pack's affordance behaviour also replaces its traits.

A `token_set` brain reads traits under `slot_identity: none` and `learned` alike. Each trait a
published token carries is one learned vector, shared by every token of its type that carries it
(`encoder.trait_embeddings.<type>.trait_<name>`), and a token's traits are part of what it
carries: two things with equal declared parameters and different traits are not twins. Two with
equal parameters and equal traits still are. A `flat_mlp` brain reads slots by position and
never reads traits. A trait's vector carries to another pack by its name
([brain](brain.md#slot-identity)). `uv run python -m townlet.universe check` reports a trait carried by one thing, a
trait no published token carries, traits a linear row encoder under aggregator mean cannot use,
and traits on a level whose brain is `flat_mlp`.

## One spelling per reference

Every consumer resolves a reference through one resolver (`townlet.vfs.namespace`), so a
variable is written the same way in a variable expression, an action write,
a transition rule, an effect, an affordance interaction, an item program
and an item spawn predicate.

| reference | spelling | where |
| --- | --- | --- |
| a registry variable, meters included | `x` (its bare id) | everywhere, including an action write's or rule's `variable_id`; read in this world by its declared scope |
| the bound item's state | `item.<name>` | item action predicates and programs, item-scoped effects, collection loops and `spawn_item` bodies |
| the engine clock | `tick` | everywhere |
| the acting agent's row | `agent_id` | action writes and transition rules |
| an active effect's locals | `intensity`, `elapsed_ticks`, `duration_remaining` | effects |

Use `item.` for the current item. A program reads its own item's
group. A [collection loop](effects.md#for_each-command) can read a
member that every group in its collection's `holds` list declares with
a compatible type. A [spawn body](effects.md#spawn_item-command) reads
the new instance. An item-scoped effect outside those lists must support
every group it could target. See [bindings](items.md#declaring-item-members).

Bare variable ids cannot take the engine and pipeline names `tick`,
`agent_id`, `stride`, `self`, `target`, `intensity`, `elapsed_ticks` or
`duration_remaining`, or the functions `count`, `capacity`, `contains`,
`occupied`, `placed` and `located`. A bare variable cannot share an
agent collection's name. The engine's `tick` and `agent_id` are
read-only.

A write into an `agent_ref`/`item_ref` composes
only as `overwrite` (or an occupancy `claim_if_free`): arithmetic on a row can name any row. Every other spelling
(`bar.m`, `vfs.x`, `self.vfs.x`, `target.vfs.x`, `global.vfs.x`, `agent.vfs.x`, `self.bar.m`,
`target.bar.m`, `temporal.*`, `env.*`) refuses at compile with the one spelling to write, at the
author's `file:line`: `bar.energy` names `energy`. `temporal.*` names nothing; the engine's one
clock is `tick`. A variable id contains no `.`: a dotted name is a qualified reference. A typed
role field that is not an expression names a variable by its id (a rule write's
`variable_id: energy`). A refusal in a variable's own expression is located at that variable's declaration.

## Resolution, access and artifacts

Every variable enters the compiler's symbol inventory. The owning item
group qualifies each item symbol. Duplicate identities name both
declarations. Unknown references name the consumer's source location.

Static epistemic access requires explicit role lists on every declaration.
Readers are `engine` and optionally `agent`; engine read is required. Writers are
`[engine]` or `[]`. Exposure is `[]` or `[agent]`, and agent exposure requires agent
read permission. Unknown/duplicate roles and missing fields fail with source provenance.
Agent-readable unexposed state and engine-only hidden state are valid.

`writable_by: []` makes a literal runtime-immutable. Private allocation and the declared
reset lifecycle still initialize it. Expressions and known action/social/effect/item-hook
write targets require engine write permission during compilation, including conditional
writes. A write to `item.<name>` needs it in [every group the item can be
from](effects.md#modify-command). Runtime APIs also check attempted writes, even if the value is unchanged.
Item `initial_state` is not an authored command/appearance field; constructed runtime
spawn overrides are checked as writes before allocation.

The runtime snapshots validated roles once. `get`, `set`, `read_item` and `write_item`
require explicit actors; `set_engine_value` has a fixed,
checked engine actor. Item access requires a live row of the matching group. Returned values do not expose a mutable storage view. Publisher binding plans
check the same immutable policy authority before batched gathers.

Hidden state can affect a reward without appearing in direct policy observations.
This is static role access, not item ownership, spatial privacy or confidentiality
against Python code holding internal tensors. Deliberately public outputs or rewards
can reveal hidden inputs. There is no information-theoretic noninterference claim.

Registry and qualified item policies, including hidden ones, contribute to variable/VFS
semantic identity. Permission order is irrelevant. Artifacts require the current
`COMPILED_SCHEMA_VERSION` and matching declarations, profiles and hashes. Exact checkpoint resume and serving reject
a changed policy before applying weights; deliberate transfer remains separate.

Compiled variable token bindings carry required typed scope. Publisher dispatch uses that
scope; the reference string identifies the variable/element and does not select its storage.
Serialization preserves scope and checks the canonical binding against the declaration.
Old compiled artifacts fail the exact artifact schema check.

The compiler rejects `environment.variables`, old profile catalogs and
bare overlays. Move world state to `variables.declarations` and each
other variable to its owning group's `members`. See the [migration
notes](items.md#migration-from-legacy) for converting an older pack.

## Acceptance boundary

A validated declaration establishes how the engine stores and resolves a
value. It makes no claim about how well a policy will learn from it.
