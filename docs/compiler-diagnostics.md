# Compiler diagnostics

Run `python -m townlet.universe validate configs/test/model_config` to check a pack without writing an artifact.
Replace the example path with your pack root. Start with the file and line on each error.
For a missing field, the compiler points to the nearest enclosing declaration.
A missing declaration has no source line, so its location names the affected directory.

In Python, `CompilationError.stage` names the failed [pipeline stage](../src/townlet/universe/stages.py).
Its `diagnostics` tuple includes errors, hints and warnings. Use the
[diagnostic code](../src/townlet/universe/error_codes.py) and `severity` for program decisions.
The [message](../src/townlet/universe/errors.py) also carries a location when available.
An `error` prevents compilation. A `warning` flags a consequence to review.
A `hint` helps explain a refusal.

A `help_ref` names a repository-relative document and section. A `suggested_edit` is a YAML fragment
to review and merge into the affected mapping. Keep the other fields and the surrounding indentation.
Either value can be absent. The compiler leaves the source unchanged.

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

## Token encoding

The [brain encoder](config-schemas/brain.md) determines what distinctions survive pooling.
A token census warning means a large group dilutes each member’s contribution to a mean.
A binding warning identifies tokens whose values a linear encoder can combine only as sums,
or whose identities a recurrent encoder can distinguish only from history. Review the named
level and token type before choosing an encoder. See the [token identity design](design/token-identity-v3.md).
