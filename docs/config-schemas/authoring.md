# Query the compiler from Python

Use `townlet.universe.authoring` from an editor or a pack builder. Run this
example from the repository root.

```python
from dataclasses import asdict
import json
from pathlib import Path

from townlet.universe.authoring import compile_result, expression_symbols, family_schema

pack = Path("configs/test/items_smoke")
items = family_schema("items")
assert items["wrapper"] == "items"
assert items["catalog"]["lists"] == ["actions", "item_types"]
assert items["catalog"]["ordered"] == ["actions", "item_types"]
groups = family_schema("groups")
assert groups["catalog"]["lists"] == ["groups"]
assert groups["catalog"]["mappings"] == ["member_traits", "traits"]

reads = expression_symbols(pack, level="L0_smoke", context="item_hook", owner="apple")
assert reads["item.freshness"] == "float"
assert "item.durability" not in reads

result = compile_result(pack, cache="off")
print(json.dumps([asdict(d) for d in result.diagnostics], indent=2))
if result.universe is not None:
    table = result.universe.group_table("L0_smoke")
    assert table.arena_rows == 13
    assert table.catalog("item") == ()
    print(table.group("item", "medkit").members)
```

## Check a whole pack

`compile_result` returns a `CompileResult` with the compiled universe on success
or `None` on a source refusal. Its ordered `diagnostics` tuple can contain
warnings and resource hints on success. Each diagnostic has a stage, severity,
message and, where available, code, location, column, field path, suggested edit
and help reference. For example, `levels/L0_smoke/run:identity.seed` and
`levels/L0_smoke/run:identity.worlds` identify separate fields even on one line.
Use the reported file and column to find the original source after a merge.
Success diagnostics include observation clipping and item ambiguity on both
fresh and cached builds.
See [compiler diagnostics](../compiler-diagnostics.md) for interpretation.
Unexpected errors in the compiler and invalid API arguments still raise.
Use the separate `check` command to sample behaviour.

| `cache` | Read a current artifact | Write after compiling |
| --- | --- | --- |
| `"off"` | No | No |
| `"read"` | Yes | No |
| `"read_write"` | Yes | Yes |

Read-only mode compiles in memory on a cache miss and leaves stale entries
untouched. Neither of the other two queries uses the artifact cache.

## Inspect an authored declaration

Pass a [declaration family](declarations.md) such as `"experiment"`, `"arena"`
or `"items"` to `family_schema`. It returns a fresh JSON-compatible mapping.
`wrapper` is the YAML key. `payload` is a JSON Schema for the value **under**
that key, with local references resolved relative to `payload`. Wrap the
value once. `scope` gives placement and `required` records the family
registration. For catalogs, `catalog` lists the headers, lists and mappings
involved in merging. `catalog["ordered"]` identifies the lists that need
[`fragment_order`](declarations.md#identity-fragments-and-order) when split
across contributors. For a singleton, `catalog` is `None`. Run a full compile
to check positions across documents, references and level-specific constraints.

For the actual instance limits, inspect the compiled level's
[groups](groups.md). The item selector catalog is empty when every item group
is interchangeable. `table.of_kind("item")` still lists those groups.

## Complete an expression

`expression_symbols` maps legal direct reads to type names at the start of
the requested site. It loads and validates declarations for the pack and
selected level. You can query a site while editing its expression. For
commands, rules, writes, spawns and effect durations, the variable profiles must compile.
These consumers inline computed reads and cannot use a tick value that has
already reset. Affordance predicates run at a different time from commands,
so choose the context for the specific field.
It excludes local names introduced later in the expression, nested reduction
contexts and write permissions.

| Context | `owner` |
| --- | --- |
| `global_expression`, `agent_expression`, `rule` | `None` |
| `action_write`, `action_predicate`, `action_command` | `None` |
| `affordance_predicate` (available_when or requires), `affordance_command` | `None` |
| `spawn_predicate`, `terminal` | `None` |
| `reward_term`, `reward_potential` | `None` |
| `practice_transition`, `replay_eligible`, `replay_priority`, `replay_keep_reward_scale` | `None` |
| `candidate_replace` | `None` |
| `item_hook` | Declared item type ID |
| `effect_hook`, `effect_duration` | Declared effect ID |

Choose `effect_duration` for the incoming `intensity` at spawn or renewal.
Only a running hook can read `elapsed_ticks` and `duration_remaining`.
The [practice](practice.md) and [candidate](candidate.md) contexts list only the facts of
a training record.

Any of these contexts can call a pack's own pure [functions](functions.md).

Pass `owner=None` for sites without a bound owner. Use `EXPRESSION_CONTEXTS` to enumerate the context names. Unknown families,
levels, contexts and missing or extraneous owners raise `ValueError`.
Declaration errors raise `CompilationError`. For structured refusals use
`compile_result` first.
