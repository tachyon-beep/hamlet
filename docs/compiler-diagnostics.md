# Compiler diagnostics

Run `uv run python -m townlet.universe validate configs/test/model_config` to check a pack without writing an artifact.
Replace the example path with your pack root. Start with the file and line on each error.
For a missing field, the compiler points to the nearest enclosing declaration.
A missing declaration has no source line, so its location names the affected directory.

In Python, `CompilationError.stage` names the failed [pipeline stage](../src/townlet/universe/stages.py).
Its `diagnostics` tuple includes errors, hints and warnings. Use the
[diagnostic code](../src/townlet/universe/error_codes.py) and `severity` for program decisions.
The [message](../src/townlet/universe/errors.py) also carries a location when available.
For a field error, read `location` as the file and line, `column` as the one-based
column, and `field_path` as the declaration and member. Two mistakes on one YAML
line can have different columns and fields. A missing field uses the nearest mark.
An `error` prevents compilation. A `warning` flags a consequence to review.
A `hint` explains a refusal or estimates a cost.

A `help_ref` names a repository-relative document and section. A `suggested_edit` is a YAML fragment
to review and merge into the affected mapping. Keep the other fields and the surrounding indentation.
Either value can be absent. The compiler leaves the source unchanged.

## Inspect a successful compilation

Run these commands from the repository root. The example pack intentionally
gives two different types of item the same identifying observations.

```bash
uv run python -m townlet.universe validate configs/test/items_smoke
uv run python -m townlet.universe compile configs/test/items_smoke
uv run python -m townlet.universe inspect configs/test/items_smoke --level L0_smoke
uv run python -m townlet.universe inspect configs/test/items_smoke --level L0_smoke --format json
uv run python -m townlet.universe check configs/test/items_smoke --level L0_smoke --ticks 2 --seed 7
```

`validate` leaves the cache alone. `compile` writes or reuses a checked artifact.
Both report static warnings and costs for each level. `inspect` reads that artifact.
Select a level to see its pack and selected brains, active action slots, interaction
order, rule phases, write priorities, limits and source marks. The JSON `diagnostics`
array agrees with the [authoring API](config-schemas/authoring.md). Check
`origin_status` before editing files. Only a fresh source match gives `verified`.
With `recorded`, the marks refer to the snapshot that produced the artifact.

`check` also samples play. Read its level, seed and actual tick count together.
Two actions may agree through the entire sample and differ on the very next tick.
See [sampled findings and exit status](config-schemas/declarations.md#checking-pack-behavior).

## Training feasibility

`FLAT_REPLAY_UNTRAINABLE` and `RECURRENT_REPLAY_UNTRAINABLE` identify
objectives that cannot make a learner update. Read the time limit,
world count, episode count and replay settings together. With one world,
one episode, a replay minimum of 500 and an update every four ticks, a
499-tick cap offers at most 496 rows at an update. At 500 ticks flat replay
can reach the minimum. If a selected stop condition must hold on the first
tick within the declared bounds, the maximum falls to one transition.
The diagnostic names the condition and its location. Recording an event
without selecting it as a stop leaves the bound unchanged.

An early ending observed by `check` describes that sample. Other trajectories
may last longer. The compiler uses optimistic bounds and the runner checks
actual updates at the declared horizon. Shorter
[launch limits](config-schemas/run.md#launch-overrides) can prevent an
update even for a valid objective. Check the remaining opportunity in the
launch log and the actual counters in its receipt.

## Declarations

The [declaration wrapper](config-schemas/declarations.md) determines what a document contains.
Check the wrapper spelling, indentation and scope. A duplicate key points to its second occurrence.
Compare both values before keeping one.

For `DECLARATION_READ_ERROR`, check that the file is readable and saved as UTF-8.
An encoding error points to the line with the invalid byte. If the compiler cannot open
the file, the location names the file at line 1.

For a missing shared declaration, check the list of levels that need it. A pack declaration can supply
a shared value to the listed levels when the family allows it. If an unreadable document could contain
the declaration, repair that document and run validation again before adding another copy.

## Spatial disclosure

`SPATIAL_DISCLOSURE` identifies another way to learn about the world.
A whole-region report can identify two visible ends as parts of one
wall joined out of sight. Choose `structure_disclosure: local` to
group visible fragments independently.

An exposed reading or an action mask can use a target's distance or
direction even when the ordinary target row is absent. Conversely, a
filter on a derived reading leaves that ordinary row visible wherever
the level permits it. Continuous interaction reach can also exceed sight.
The warning names possible sources. Check the actual conditions, including
any restrictions in the expression. Intentional readings stay enabled.

## Grid travel

`GRID_TRAVEL` warns that enabled movement may prevent reaching a destination
or returning from it. Check the axis numbers against the order of
`arena.axes`. A clamped course with only RIGHT can be deliberate. A wall
separating a required destination from spawn even with every substrate
direction available is still an arena error. The check reads the actions
alone. When an attached [function](config-schemas/movement.md) can change a
move, the warning names it, because agents may then travel another way.

`NO_LEGAL_ACTION` means no enabled choice can be legal at spawn. Check
disabled directions, walls, predicates and whether any deployed target is
in reach. A stationary worker needs a usable choice. See
[enabled actions](config-schemas/enabled_actions.md).

## Vision

An aspatial level has no distances for partial vision to filter. Set both fields under `level` together.

```yaml
active_vision: global
vision_range: null
```

## Clock

`CLOCK_INCOMPATIBLE` means that a level sets `active_temporal: true` on a stratum with
`temporal_support: disabled`, so it would have no clock. Set `temporal_support: enabled` under
`stratum`, or set both fields under `level` together.

```yaml
active_temporal: false
day_length: null
```

## Affordances

Check spelling and case against the [groups](config-schemas/groups.md) of kind `affordance`. A custom action’s
`source_affordance` must name one of them. The level’s [affordance catalog](config-schemas/affordances.md)
must declare the same affordance names. For spatial levels, `arena.placement.affordances`
must contain exactly the names in `level.enabled_affordances`. Correct a misspelled entry before
adding a missing one.

## Occupancy claims

`CLAIM_NEVER_EMPTY` warns that an action claims a numeric slot that can never be empty, so the
claim always fails. A numeric slot is empty only below zero. Start an empty slot at -1 and write
-1 to release it. If the member has bounds, they must include -1. The compiler stays silent
when a write might take the slot below zero. See
[occupancy writes](config-schemas/enabled_actions.md#occupancy-writes-affordance-contention).

## Items

Each `items_appearance.items` entry names the `id` of an [item type](config-schemas/items.md) in
`items.item_types`. Each type needs an item group with the same name.
Check that its capacity fits `items.arena_capacity` and that a collection's `holds`
lists only declared item groups. An object action selects candidates from its
`source` and runs the named program only on a candidate that supplies it. Check
the selection predicate against the members available on those groups.

`ITEM_TYPES_ALIASED` names two types with different behaviour and matching
identifying observations. In `items_smoke`, compare `apple` and `coin`.
The available actions may still give a clue. Keep the ambiguity deliberately,
or expose a distinguishing member or trait supported by the selected encoder.

## Practice and candidates

`PRACTICE` points to a fault in a [practice plan](config-schemas/practice.md) or to the
declaration the plan depends on. A rule that reads a name outside its own list is refused
at that rule. A null `level.progress_measure` leaves the plan without evidence. For
`replay.priority` and `replay.keep_reward_scale`, the message names the learner setting that
needs a decision or makes one useless.

`PRACTICE-SETTING-WRITE` points to a command, rule or action that writes a setting. A stage
holds its settings for the whole episode. Write another variable.

`CANDIDATE` points to a fault in a [training candidate](config-schemas/candidate.md).

A field such as `vision_range` takes a literal value. When it holds a name or a formula, the
schema refusal shows the path from a practice setting to that field. Change what the world
offers instead, for example an `available_when` condition.

## Practice changes

`PRACTICE_CHANGES_OUTCOME` warns that a change of [practice stage](config-schemas/practice.md) can change what a
reward term pays, the curiosity weight or what a movement function does. The message shows the path from the
setting. Examples already in replay keep their original payments and results. The message also says whether the
replay rule can put both in one batch. See
[pay, curiosity and movement](config-schemas/practice.md#pay-curiosity-and-movement-after-a-change).

`PRACTICE_CONDITION_NEVER_HOLDS` warns that a transition can never happen. Its condition is false for every count
that the window size, the worlds and the episodes allow, or the run is too short to reach the stage it leaves.
The message gives the largest value of each count that the condition reads. Change the condition,
`window.size` or `run.identity.episodes`. The compiler stays silent when there are too many
combinations to check or when a count leaves the condition without a value.

## Functions

These codes concern a pack's own [functions](config-schemas/functions.md). A fault inside a body is
reported once at its own line, whoever calls it.

| Code | Meaning | What to change |
| --- | --- | --- |
| `FUNCTION-DECLARATION` | A name is taken, a `vector` has no axes, or the `return` does not agree with `returns` | The declaration. The message shows what already has the name. |
| `FUNCTION-BODY` | A statement reads an unknown name, has the wrong type, or uses something no function can | That statement |
| `FUNCTION-CALL` | A call has the wrong arguments, or puts a function that writes inside an expression | The call. The message names the parameter or the write. |
| `FUNCTION-WRITES` | `writes` differs from what a call can change, or a target cannot take the value | The list or the `modify`. The message shows the path to the write. |
| `FUNCTION-RECURSION` | A function reaches itself | Any call in the cycle shown |

When a calling expression is refused for something inside a function, the refusal points to the call and ends
with the function's name and line.

## Movement

These codes concern the [`movement`](config-schemas/movement.md) declaration.

| Code | Meaning | What to change |
| --- | --- | --- |
| `MOVEMENT-MISSING` | A pack with space has no `movement`, or some of its levels have none | Add the declaration that the message prints, and the function if you need it |
| `MOVEMENT-COVERAGE` | An action has no attachment or more than one, or the name is unknown | The `commands` list. The message names the action and shows the entry to add. |
| `MOVEMENT-FUNCTION` | An attached function is not declared or has the wrong parameters or result, or this level cannot run it | The attachment or the function at the line shown |
| `MOVEMENT-ASPATIAL` | An aspatial pack declares `movement` | Remove it |

Leaving out `after_move` is a schema error. Write `after_move: null` if nothing runs after the move.

## Step-over target

`STEP_OVER_TARGET` says that an agent in continuous space can pass over a target without stopping
in reach. There are two causes, and each level has at most one report.

- `interaction_radius` is shorter than `movement_delta`, or shorter than half of it on a single axis.
  The report points to `interaction_radius`. Widen the reach or shorten the step.
- A function can lengthen a move. The report points to `movement`. A move longer than twice
  `interaction_radius` can pass over a target. Run `uv run python -m townlet.universe check` to see the longest
  moves that it samples.

A short reach or a deliberate dash remains valid. A level is silent if it deploys no target or leaves out `INTERACT`.

## Observation clipping

`OBSERVATION_CLIPPED` points to the clipped endpoint. A balance bounded from
0 to 100 and clipped at 50 publishes the same maximum for 50 and 90.
The stored balance still distinguishes them. Widen the observation range if the
brain needs that distinction. Intentional clipping remains valid. A formula with no
declared bounds gives no warning, because its range is unknown.

## Resource estimates

`RESOURCE_ESTIMATE` counts the largest token roster, compact float32 values per
world, bytes in one batch and bytes at full replay capacity for the current
and next observations. For example, four worlds at 487 values use
`4 × 487 × 4 = 7,792` bytes per batch. Ten thousand transitions use
`10,000 × 2 × 487 × 4 = 38,960,000` bytes for those observations.
Allow extra memory for other replay fields, activations, weights and optimizer
state. A collection estimate includes its actual element limit. Exceeding an
enforced limit is an error. A large estimate alone leaves the choice to the author.

`RESOURCE_WARNING` calls out costly supported sizes both during compilation
and before training. Inspect the actual number of actions and axes,
movement bytes, live and saved legal masks, history window reads, effect
capacity, collection owner rows and [reward evidence](config-schemas/learner.md#replay).
Large catalogues also show the number of types and pooled rows. Compare
the number of named collections with the slots reserved for their owners.
See [the worked examples](config-schemas/declarations.md#resource-estimates)
for the scope of each allocation guard.

## Token encoding

The [brain encoder](config-schemas/brain.md) determines what distinctions survive pooling.
A token census warning means a large group dilutes each member’s contribution to a mean.
A binding warning identifies tokens whose values a linear encoder can combine only as sums,
or whose identities a recurrent encoder can distinguish only from history. Review the named
level and token type before choosing an encoder. See the [token identity design](design/token-identity-v3.md).
