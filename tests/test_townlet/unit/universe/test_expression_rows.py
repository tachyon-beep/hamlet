"""The authored and serialized row proofs agree across the shipped corpus."""

import hashlib
import json

import townlet.universe.compiler as compiler
from scripts.validate_compiler_cli import CONFIGS_ROOT, EXPECTED_FAIL_DIRS, iter_config_dirs
from townlet.universe.ast_codec import decode_expr, encode_expr
from townlet.universe.compiler import UniverseCompiler
from townlet.vfs.schema import VariableScope


def test_shipped_row_proofs_and_codec(monkeypatch):
    table = {}
    resolve = compiler.resolve_expressions

    def capture(raw, source_map):
        checked = resolve(raw, source_map)
        rows = {}
        for level, expressions in (("pack", checked.sites), *checked.levels.items()):
            for key, expr in expressions.items():
                encoded = encode_expr(expr, root=raw.experiment_dir)
                decoded = decode_expr(encoded, root=raw.experiment_dir, field_name=key)
                assert decoded == expr
                if key.startswith("items:actions[") and key.endswith(".where"):
                    assert expr.type == "bool" and expr.rows in {"agent", "scalar"}, f"{raw.experiment_dir.name}:{key}"
                # Legality predicates are new operands, outside the pinned row corpus.
                if (key.startswith("actions:") and key.endswith(":when")) or key.endswith((".available_when", ".requires")):
                    assert expr.type == "bool"
                    # One value per world: an agent row where the predicate reads agent state (a
                    # price reads the meter it charges), else a world scalar.
                    reads_agent = any(symbol.scope == VariableScope.AGENT for symbol in expr.reads)
                    assert expr.rows == ("agent" if reads_agent else "scalar"), f"{raw.experiment_dir.name}:{key}"
                    continue
                rows[f"{level}:{key}"] = expr.rows
        table[str(raw.experiment_dir.relative_to(CONFIGS_ROOT))] = rows
        return checked

    monkeypatch.setattr(compiler, "resolve_expressions", capture)
    for pack in [*iter_config_dirs(CONFIGS_ROOT), CONFIGS_ROOT / "aspatial_test"]:
        if pack.name not in EXPECTED_FAIL_DIRS:
            UniverseCompiler().compile(pack, use_cache=False)
    # The new reference examples exercise the same codec above and postdate the row digest.
    for name in ("dispatch_a", "dispatch_b", "lunchbox", "orbital_foundry", "workshop", "zyjkl"):
        del table[f"reference/{name}"]
    # The checker fixture still exercises the codec above, outside the pinned corpus.
    del table["test/check_wait"]
    del table["test/legality_trade"]
    # The drive recipe pack is a worked example outside the pinned corpus. Rewards R2b moved the
    # drive's terminal reward sites out of this table: they are checked where the drive is lowered.
    del table["test/drive_recipes"]
    # The affordance-row fixture is a worked example outside the pinned corpus.
    del table["test/affordance_yield"]
    # The token-identity fixtures are worked examples outside the pinned corpus.
    del table["test/token_sums_only"]
    del table["test/token_none_distinct"]
    del table["test/item_profile_rows"]
    del table["test/effect_twins"]
    del table["test/trait_roles_a"]
    del table["test/trait_roles_b"]
    del table["test/practice_counters"]
    # The meters fixtures (test/meters_fixtures) are reference packs for meters as variables, outside the pinned corpus.
    for name in [name for name in table if name.startswith("test/meters_fixtures/")]:
        del table[name]
    # The meters are prepended to each pack's variables, which renumbers the declaration keys
    # (variables:declarations[i]); every row value is unchanged. A meter's dynamics are authored
    # rules and terminals: each level's tick and cascade rules and lethal terminals add their own
    # sites (agent rows); no existing site's row moved. Prices are a leading interaction command
    # (agent rows), and acting costs are the move_cost and interact_cost rules (agent-row
    # conditions, scalar literal writes): each adds sites and renumbers the ones after it; no
    # existing site's row moved. A meter's tick rule is literal additive_delta writes (-p, +r), not
    # an overwrite reading the meter: each tick write's row is scalar where it was agent (269
    # sites), and a rule with both rates adds its second write (33 sites); no other site moved.
    # default_curriculum's hand-written rules give health's recovery its own rule, which renumbers
    # the rules after it in L0_5 to L3 (each site keeps its row), and the shared mood_factor
    # variable adds one agent-row declaration site before day_phase; no existing site's row moved.
    # Schema 5 moves agent definitions into their groups and numbers the world roster
    # separately. Nineteen expression paths move. Resolving each by owner and id leaves
    # all 2,529 entries with the same row proofs.
    # Named item programs move seven of these entries to take, use and release.
    # Each retains its command and row. Eighteen item action predicates join
    # the pinned corpus, four agent-row membership tests and fourteen scalar literals.
    # The explicit selection on each duration measure adds 46 scalar expressions.
    # Omitting these sites reproduces the previous digest over the other 2,547 rows.
    filters = [row for sites in table.values() for key, row in sites.items() if key.endswith("measures:episode_length.select")]
    assert filters == ["scalar"] * 46
    assert (
        hashlib.sha256(json.dumps(table, sort_keys=True).encode()).hexdigest()
        == "db0867bc6ee09b2a1bb99990ad9fb07293e86d5a3af4d015eef188bc5a987e66"
    )
