# Compiler diagnostics

Run `python -m townlet.universe validate configs/test/model_config` to check a pack without writing an artifact.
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

## Vision

An aspatial level has no distances for partial vision to filter. Set both fields under `level` together.

```yaml
active_vision: global
vision_range: null
```

## Affordances

Check spelling and case against the [groups](config-schemas/groups.md) of kind `affordance`. A custom action’s
`source_affordance` must name one of them. The level’s [affordance catalog](config-schemas/affordances.md)
must declare the same affordance names. For spatial levels, `arena.placement.affordances`
must contain exactly the names in `level.enabled_affordances`. Correct a misspelled entry before
adding a missing one.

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

## Observation clipping

`OBSERVATION_CLIPPED` points to the clipped endpoint. A balance bounded from
0 to 100 and clipped at 50 publishes the same maximum for 50 and 90.
The stored balance still distinguishes them. Widen the observation range if the
brain needs that distinction. Intentional clipping remains valid.

## Resource estimates

`RESOURCE_ESTIMATE` counts the largest token roster, compact float32 values per
world, bytes in one batch and bytes at full replay capacity for the current
and next observations. For example, four worlds at 487 values use
`4 × 487 × 4 = 7,792` bytes per batch. Ten thousand transitions use
`10,000 × 2 × 487 × 4 = 38,960,000` bytes for those observations.
Allow extra memory for other replay fields, activations, weights and optimizer
state. A collection estimate includes its actual element limit. Exceeding an
enforced limit is an error. A large estimate alone leaves the choice to the author.

## Token encoding

The [brain encoder](config-schemas/brain.md) determines what distinctions survive pooling.
A token census warning means a large group dilutes each member’s contribution to a mean.
A binding warning identifies tokens whose values a linear encoder can combine only as sums,
or whose identities a recurrent encoder can distinguish only from history. Review the named
level and token type before choosing an encoder. See the [token identity design](design/token-identity-v3.md).
