# No-defaults lint

Every setting that affects simulation behavior must be explicit. The compiler
checks each declaration. The linter scans common Python expressions that can
supply hidden values. It cannot determine intent or see every plain assignment.
Keep omission tests at the declaration boundary.

## Run the check

From the repository root, run the same check as CI.

```bash
uv run python scripts/no_defaults_lint.py src/townlet/ --whitelist .defaults-whitelist.txt --ratchet .defaults-ratchet
```

For a single file use `--show-context`. Add `--show-whitelisted` to inspect
the occurrences covered by existing exceptions.

```bash
uv run python scripts/no_defaults_lint.py src/townlet/config/items_config.py --show-context
```

## Review an exception

1. Trace the setting from authored YAML to the code that consumes it. Require
   each behavioral choice in the schema and test that omitting it fails.
2. For internal state, presentation metadata or an inactive field of a
   validated command kind, record the reason in `.defaults-whitelist.txt`.
   Use the most specific context printed by the tool plus the rule ID.
3. Run the package check. The ratchet counts matched occurrences. One
   function exception can cover several calls. Update `.defaults-ratchet`
   to the reviewed count when removing defaults. Check every increase
   against the actual diff before changing the count.

The structural format is `path::class::function::variable:RULE`. Leave an
intermediate slot empty if there is no such owner. For a class field, the
function slot is empty. For a top-level function, the class slot is empty.

```text
src/townlet/config/items_config.py::ItemTypeConfig::::description:CALL003
src/townlet/effects/collections.py::::resolve_collection:DEF001
src/townlet/universe/compiler.py::UniverseCompiler::compile:DEF001
```

For a direct assignment such as `description: str | None = Field(default=None)`,
the first entry covers that field alone. It cannot authorize a new lifetime,
price or quantity in the same class. The parser also understands legacy line
numbers and wildcard patterns. The maintained list names fields and functions
so future code is checked.

## Detected Violations

| Rule ID | Description | Example |
|---------|-------------|---------|
| DEF001 | Function parameter defaults | `def foo(x=10)` |
| DEF002 | Lambda parameter defaults | `lambda x=10: x` |
| ASG001 | Logical OR as default | `x = a or b` |
| ASG002 | Ternary as default | `x = a if cond else b` |
| CALL001 | dict.get/setdefault with default | `config.get("key", default)` |
| CALL002 | os.getenv with default | `os.getenv("VAR", "default")` |
| CALL003 | Call with default= or default_factory= | `Field(default="x")` |
| ARGP001 | argparse add_argument(default=...) | `parser.add_argument("--x", default=10)` |
| CLICK001 | click.option(default=...) | `@click.option("--x", default=10)` |

## Related documentation

- [Universe as code](../docs/architecture/UAC.md)
- [Compiler checks](../docs/architecture/COMPILER.md#111-how-no-hidden-defaults-is-enforced-today)
