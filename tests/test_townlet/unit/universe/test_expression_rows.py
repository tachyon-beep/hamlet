"""The authored and serialized row proofs agree across the shipped corpus."""

import hashlib
import json

import townlet.universe.compiler as compiler
from scripts.validate_compiler_cli import CONFIGS_ROOT, EXPECTED_FAIL_DIRS, iter_config_dirs, resolve_primary_level
from townlet.universe.ast_codec import decode_expr, encode_expr
from townlet.universe.compiler import UniverseCompiler


def test_shipped_row_proofs_and_codec(monkeypatch):
    table = {}
    resolve = compiler.resolve_expressions

    def capture(raw, source_map, primary_level):
        checked = resolve(raw, source_map, primary_level)
        rows = {}
        for level, expressions in (("pack", checked.sites), *checked.levels.items()):
            for key, expr in expressions.items():
                encoded = encode_expr(expr, root=raw.experiment_dir)
                decoded = decode_expr(encoded, root=raw.experiment_dir, field_name=key)
                assert decoded == expr
                # Legality predicates are new operands, outside the pinned row corpus.
                if (key.startswith("actions:") and key.endswith(":when")) or key.endswith(".available_when"):
                    assert expr.type == "bool"
                    if raw.experiment_dir.name != "legality_trade":
                        assert expr.rows == "scalar"
                    continue
                rows[f"{level}:{key}"] = expr.rows
        table[str(raw.experiment_dir.relative_to(CONFIGS_ROOT))] = rows
        return checked

    monkeypatch.setattr(compiler, "resolve_expressions", capture)
    for pack in [*iter_config_dirs(CONFIGS_ROOT), CONFIGS_ROOT / "aspatial_test"]:
        if pack.name not in EXPECTED_FAIL_DIRS:
            UniverseCompiler().compile(pack, primary_level=resolve_primary_level(pack), use_cache=False)
    # The checker fixture still exercises the codec above, outside the pinned corpus.
    del table["test/check_wait"]
    del table["test/legality_trade"]
    assert (
        hashlib.sha256(json.dumps(table, sort_keys=True).encode()).hexdigest()
        == "196f2c2c6d9bdaf2445f0e5dccc0befd61db130e3bc7dd864783f2cb4607d79a"
    )
