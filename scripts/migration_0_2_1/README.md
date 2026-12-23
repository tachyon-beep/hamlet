# Migrate 0.2.0, 0.2.1 and 0.3.0 packs

This tool copies a pack written for 0.2.0, 0.2.1 or 0.3.0 and edits the copy for the current loader.
Its output does not load in the released 0.2.1 or 0.3.0. To move a 0.2.0 pack to 0.2.1 itself, run
the tool from the `v0.2.1` tag.

Run these commands from the repository root. The source can be a pack or a
directory containing packs. Choose a new destination outside that tree. Its parent
directory must exist.

```sh
uv run python -m scripts.migration_0_2_1 path/to/old-pack path/to/new-pack
# Settle the fields that the command lists, then
uv run python -m townlet.universe validate path/to/new-pack
uv run python -m townlet.universe compile path/to/new-pack
```

The command ends with a list of what you still have to settle in each pack, by file,
line and field. A pack does not compile until you have done so. A 0.3.0 pack usually
needs [one or two edits](#what-changes-in-a-030-pack), which the tool makes. A 0.2.1 pack keeps its files, and one with
space gains a `movement.yaml`. A 0.2.0 pack also gains files such as `groups.yaml`.

The migration edits a private copy and publishes it only after all stages
succeed, so a failed run leaves no destination. The source stays intact and can be
read-only. Copied directories and YAML files are writable by their owner. The tool
checks YAML syntax and duplicate keys, and skips `.compiled` and `.git`. Before you run
it, materialize symlinks, expand null aliases in `enabled_actions` and expand aliases
shared across declarations that must move to separate files. Keep the original
files until you have validated each converted pack. A pack that was meant to fail still does.

The tool converts configuration files only. It cannot convert a checkpoint, a recording or
a compiled artifact, and renaming a checkpoint does not convert its saved state. Recompile
the packs and start new training runs in empty directories.

A second pass keeps the choices you have made.

### Packs on schema 4

Configuration schema 4 was used in the repository between 0.2.0 and 0.2.1. The command above converts
those packs too. Add `--from-schema 4` to run only the schema 4 to 5 stage:

```sh
uv run python -m scripts.migration_0_2_1 --from-schema 4 old-packs new-packs
```

Do not use this option for a 0.2.1 or 0.3.0 pack. It writes none of the values in the table below
and lists every missing field instead.

The corresponding Python functions are `migrate(source, destination)` and
`migrate_4_to_5(source, destination)` from `scripts.migration_0_2_1`. Both
arguments are `pathlib.Path` objects.

## What the full conversion writes and what it leaves to you

Some fields are new since 0.2.1, but only one value does what 0.2.0 and 0.2.1 did.
The full conversion writes that value where you can see it and change it.
A value you have already written stays. In a 0.2.1 pack these and the
[two removals](#what-changes-in-a-030-pack) are the only edits.

| Field | Written value | What 0.2.0 and 0.2.1 did |
| --- | --- | --- |
| `terminals.stops` | Every condition, in list order | Every terminal ended the episode. The first in the list won. |
| `drive.delivery` | `combined` | Paid the plain sum |
| `drive.novelty` | `continuing` | Paid no novelty on a step that a terminal ended |
| `eligibility` of a step term | `continuing` | Paid no step term on that step |
| `weight` of a step or terminal term | `"1.0"` | Paid the value as written |
| `arena.structure_disclosure` of a grid | `whole_region` | Gave each whole wall one row |
| `movement` and `functions`, in a new `movement.yaml` | `standard_move` for every action | Gave the agent the move it asked for |
| `type` of a clock named by `day_length.period_of` | `int`, with `initial_value: 0` in place of `0.0` | Counted ticks in a scalar |
| `subject_disclosure` of an agent, global or unobservable effect | `null` | Had no subject to show |

The rest needs a decision. The command lists each place it applies.

- Name the reward. Give each `drive` an `id` and set `brain.reward` to the
  one the brain learns from.
- Remove the retired `outcome` from each terminal. To keep counting success
  or failure, declare a [measure](../../docs/config-schemas/measures.md)
  over the terminals you mean.
- Add [`execution_limits`](../../docs/config-schemas/effects.md#execution-limits)
  to `effects` if the pack runs any command. Add an `effects` declaration if it has none.
- Choose [`subject_disclosure`](../../docs/config-schemas/effects.md#subject_disclosure-required)
  for each observable effect on an item or affordance.
- Add `select` and `perspective` to each [measure](../../docs/config-schemas/measures.md#choose-what-to-count).
  `select: "true"` counts every world, as before. Replace an `outcome` rate with a terminal rate or an expression.
- Add `color` to each affordance under [`presentation`](../../docs/config-schemas/presentation.md#schema). It can be `null`.
- Add [`fragment_order`](../../docs/config-schemas/declarations.md#identity-fragments-and-order) to each file of a list
  that is split across files.
- Rename a variable called `stride`. The name is now reserved.

The list also shows any other field that the current schemas refuse, such as a quoted number.
It does not cover expressions. After you have settled it, run `validate`, which checks the
expressions and how the declarations fit together. The [changelog](../../CHANGELOG.md) lists
the expression rules that changed. Then review the
[declarations](../../docs/config-schemas/declarations.md#closed-declaration-families)
and report selections for your experiment.

## What changes in a 0.3.0 pack

The tool makes two edits.

- It removes `experiment_name` from `experiment`. Nothing read it, and `metadata.name` names the pack.
- It removes `activation`, `layer_norm` and `dropout` from a `q` head or `flat_mlp` encoder with
  [`hidden: []`](../../docs/config-schemas/brain.md#head). No layer used them, so the network stays the same.
  Brains with hidden layers and `dueling_q` heads keep their settings.

It changes nothing else. The settings and commands below had no effect, a wrong one or failed during play, and are now refused. The tool
leaves them to you. `validate` names the file and line of each one.

- A `sample` command with a parameter that its distribution does not read, or with an impossible value.
- A `clamp` on `claim_if_free`.
- `active_temporal: true` on a stratum with `temporal_support: disabled`.
- A write to `item.<member>` in a loop or an item effect, when a group it can reach has `writable_by: []`.

The [changelog](../../CHANGELOG.md) says what to write instead. It also explains the new
[order of effects](../../docs/config-schemas/effects.md#tick-order), which needs no edit. Start a new training run,
because checkpoints from 0.3.0 are refused.

## What changes in a 0.2.0 pack

A 0.2.1 pack already has everything in this section, so the tool leaves it alone. In a 0.2.0 pack
the tool also makes these changes. Check them before training.

### Levels, brains and walls

The tool materializes inherited level settings in each `level.yaml`,
replaces null action lists with `{custom: []}`, declares the former settings of a Q head with hidden layers
and sets each grid's structure limit to its existing connected region count.
Review that limit if you plan to add walls.

### Actions, items and rules

For actions and items, the tool spells out empty lists and nullable fields.
A stored variable gains `expression: null`. A rule or write gets `priority: null`
where it used declaration order. For rules and action writes, the tool emits
the integer the old parser assigned to a quoted number, integral float or
boolean priority. A priority, including
one derived from a rule, must fit a nonnegative signed 64-bit integer.
A null write phase inherits the rule phase.
A null write label uses the rule and variable IDs. The migration preserves a
custom `telemetry_label` or, for a legacy `effect`, writes the old diagnostic
label. It drops item `tags` and converts the former `clamp` and `last_write_wins`
compositions to `overwrite`, preserving any independent `clamp` bounds.
Give each custom item command at least one effect. Expand shared YAML aliases
if a change would alter an unrelated field. Remove any non-null `when_ast`
and supply the predicate as `when` before migration. An empty `when_ast`
is discarded.

The migration reconciles the old profile spellings before producing
[groups](../../docs/config-schemas/groups.md). If both old and new names occur
on one row, choose one before migration. Read the generated `items.actions`
and per-type programs. A shared pickup keeps a ground object's physical
position. [Item actions and collections](#item-actions-and-collections) covers changes to selection and spawn origins.
The tool drops `semantic_type` where `exposed_to: []`. It preserves the
labels used by exposed variables and clocks.

### Runs and recordings

The tool removes `recording.enabled: true` and replaces a disabled recording
block with `recording: null`. Each run envelope needs either that explicit
null or a [recording block](../../docs/config-schemas/run.md#checkpoints-and-recordings).

Remove `--world-roster` from scripts that launch training. The [run](../../docs/config-schemas/run.md)
supplies the ordered IDs from its world count. Write `run.identity.worlds` as a
positive YAML integer. Existing files with custom IDs cannot choose the new
training streams.

### Curiosity and progress measures

For each effective drive and learner pair the migrator moves `intrinsic` to
the learner and sets `reward_transform: {type: none}`. It creates a local
learner when inherited settings differ. With `adaptive_rnd` it adds an
`episode_length` measure with `select: "true"` and `perspective: actor`, so that
every eligible completion counts as before. It selects the measure in `level.progress_measure`, moves
`survival_window` to `measure_window` and writes `target` as the old fraction
times the level's time limit, rounded down. The target remains fixed if you
edit the time limit later. Other levels get `progress_measure: null`.
Use [a goal or variable measure](../../docs/config-schemas/measures.md#measure-progress)
if a longer episode would be a poor sign of progress. Review the new target
and variance threshold in the chosen measure's units.

The L2 benchmark's standalone learner template takes its new fields from
the converted default curriculum's L2 learner. When all levels replace an
unused pack learner and supply different local policies with no pack drive,
remove that unused learner first. The converter refuses the ambiguity.
Expand aliases on moved keys before converting. The tool checks that removal
of `intrinsic` preserves every extrinsic and shaping term.

### Expressions

The expression pass converts `sum_agents`, `min_agents`, `max_agents`,
`mean_agents`, `any_agents` and `all_agents` to `*_over` calls. It selects the
world's one agent with `where: true` and writes a typed fallback in the
unreachable `empty:` branch (numeric zero, `false` for any, `true` for all).
Choose the empty value deliberately when you add a filter. For example, a
count of live agents can use `"sum_over(where(alive, 1, 0), where: true, empty: 0)"`.
The old `simplex_noise` alias becomes `perlin_noise`.

The tool removes the fourth argument of `time_in_window` only when its literal
period agrees with the `day_length` of every level using that declaration.
Resolve a different or computed period before migrating. If a pack declaration
needs different expressions per level, override the family on those levels.
The compiler requires an active clock for every window, including
`stratum.temporal_support: enabled` and `level.active_temporal: true`.

### Evaluation

Migration adds [held-out worlds](../../docs/config-schemas/evaluation.md) `eval0`
and `eval1` at pack scope. Size this list for your experiment before comparing
runs. Each evaluation protocol gains `random` for uniform legal decisions and
`wait` where all levels using that protocol enable WAIT. Existing explicit
rosters and baseline declarations are preserved. For per-world curiosity
snapshots, select one training source ID per held-out world when evaluating.

## What changes in schema 5

This section and the next one describe 0.2.0 and schema 4 packs. A 0.2.1 pack is already on schema 5.

- The new `groups.yaml` declares one observed agent and each affordance.
  Scoped variables move to the owning groups. World variables stay under
  `variables.declarations`. Traits follow the variables they name.
- Each item type gets its own interchangeable group and takes its former
  profile's members. Capacity equals the previous ground limit plus bag
  size. A positive bag size becomes a collection on the agent. The item
  behaviour and ground limit stay under `items`. The order of used profiles
  determines the new item groups and their observation rows. The original
  item type order determines behaviour and `bag.holds`.
- A per-affordance initial value moves to the named group's member. Where
  no level deploys a group, an omitted value becomes the old compiler's
  padding value, clipped to the member's bounds.
- Every `token_set` encoder explicitly declares `item_join: coordinates`,
  including level-specific encoders and standalone brain templates in a collection.

Review warnings about discarded unused profiles. Only trait carriers on the
discarded profiles are removed. A trait with no remaining carrier disappears.
Dropping exposed members on an unused profile reduces the observation width,
even if those rows were always empty. The converter names each affected member.
If two item types share a profile, give each type an independent roster
first. Resolve colliding group names, names outside the expression identifier
grammar and affordances named `item` or `self` before retrying. The functions
`count`, `capacity`, `contains`, `occupied`, `located` and `placed` reserve
those group names and bare variable names. An item member such as `item.count` remains valid.
A pack receiving an agent collection must make the bare name `bag`
available. This applies to variables and command-local `let` bindings.
The six function names above are also reserved for every command list.
If the migrator reports a conflicting `let`, rename it and its uses
in the source pack and retry. A group named `bag`, a qualified
`item.bag` member and a bare variable or local in a pack without this
collection are all valid.

The compiler publishes exposed registry variables in agent, affordance,
then world order. If the old pack interleaves those scopes, the tool names
the first pair whose columns would move and stops before publishing. Reorder
the exposed declarations in a copy of the source, then verify that layout
change before migrating it. Hidden declarations do not affect this check.
A failed migration publishes no destination.

## Item actions and collections

The item catalog declares `arena_capacity` as the sum of the former ground
limit and slot count. `max_items_in_world` keeps the ground limit.
`projection` names the agent's `bag` when it has slots and is null otherwise.
The generated names are ordinary pack declarations. A different pack can
choose its own collection, programs and actions.

An authored `unplace` command removes spatial presence without attaching the
object. A subsequent migration preserves this choice.

Packs with ground space and slots keep the exact former action order.

1. `GET` selects a local ground item if `count(bag) < capacity(bag) and not
   contains(bag, item)`. Its `take` program inserts the item into the first
   free slot. A formerly exclusive item then follows the actor through
   `{attach: item, to: target}`. The former pickup commands follow those
   operations. A nonexclusive item stays at its physical ground coordinates.
   The projected member only publishes a slot. It cannot move the object.
2. Each slot has `USE_SLOT_n` and `DROP_SLOT_n`, in that order. The `use`
   program runs the former use commands. The `release` program discards the
   item from the bag, places a formerly exclusive item at the actor's
   position and runs the former drop commands.
3. Each item contributes its local and held verbs in catalog order, with
   the original public names and descriptions. Each has its own program.
   A null collection slot selects the first eligible slot.

Only the program identifier needs the expression alphabet. For example,
the public action `ITEM_INVENTORY_LUNCHBOX_DÉJEUNER` keeps its name and
runs the program `ITEM_INVENTORY_LUNCHBOX_D_u00C9_JEUNER`. Leave the
original action name in `enabled_actions`.

**Check shared pickup.** The converter warns for each item type that
`GET` can select with `exclusive: false`. Schema 4 kept these items on
the ground for local actions, yet displayed them at the actor's position
and used that position for spawns while held. A migrated reference now
keeps the ground position for all three. `GET` skips existing references
and can select another eligible object in the same cell.

- In a direct use or held verb, choose `spawn_item` with `position: target`
  to spawn at the actor. `position: self` and the origin of `random` use
  the referenced object's location. Nested loops can bind a different target.
- To make the object travel instead, put `{attach: item, to: target}` after
  `insert` in `take` and `{place: item, position: target}` after `discard` in
  `release`. It leaves the ground while attached.

A catalog with no slots keeps the authored commands in dormant programs.
It receives no collection operations or selectable actions. An empty item
catalog declares the arena, projection and action list explicitly too.
The migration rewrites `for_each: inventory_items` to `for_each: bag` and
refuses this loop if the pack has no such collection.

An old `spawn_item` receives `do: []` to preserve its behaviour after creation.
This includes nested commands and each file of a split declaration. An existing
success block is kept, including its own nested spawns.

Both commands can finish a partly migrated pack with groups and legacy
interactions. The only supported legacy collection is a single agent bag.
An item type outside its `holds` list keeps a dormant `pickup` program and
cannot provide `take`. The converter refuses unreachable custom held verbs,
ambiguous projections, mixed old and new catalog fields, and colliding
action names. Fully migrated catalogs pass through unchanged.

## Recheck the shipped migration

This comparison covers the packs as they were shipped with schema 5. It reports
a difference for each pack added or changed since then. Run it in a source
checkout with the test dependencies installed.

```sh
uv run python -m scripts.migration_0_2_1.verify
```

This cold-compiles the shipped packs, reloads each valid artifact and compares
the results with [the schema 4 baseline](schema4-rollouts.json). Each level
runs in three CPU worlds for up to 24 ticks, ending early when all three finish.
The digest includes the initial observation, arena size and each step's action
mask, chosen actions, observations, rewards and done flags. Tensors include
their dtype, shape and exact bytes. The action sampler uses seed 187 and
PyTorch uses seed 233. Invalid fixtures must still fail with the same ordered
diagnostic codes.

A second trace on each item level checks the complete ordered action names
and the frequency of actions played. It prefers legal pickup, held custom
verbs or use, then drop. It falls back to the seeded sampler and stops at
the episode limit or 24 steps, whichever comes first. These checks sample
behaviour and cannot establish equivalence for every state or training seed.

To also exercise the migration itself, pass `--before /path/to/schema-4-checkout`.
Only use a trusted checkout. The verifier executes its compiler, environment and
test helpers in a separate interpreter using the same dependencies. It checks
the old rollouts against the baseline, runs both migration paths on private
copies, then compares all YAML paths and bytes with the shipped declarations.

The pre-migration run used schema 4 after the group-table refactor. Both routes
reproduced 1,233 YAML files. The 58 valid packs covered 83 levels and 1,848
steps. Six extra item traces covered 130 steps. Three negative fixtures
preserved their codes. The schema change
intentionally changes compiled and resume identities even for these matching
rollouts. See [the pinned schema 5 identities](../../tests/test_townlet/unit/universe/test_shipped_pack_identities.py).
