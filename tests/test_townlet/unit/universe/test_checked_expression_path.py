"""Authored expression checking is shared by all declaration families."""

import ast
import re
import shutil
import sys
from collections import Counter
from importlib.util import resolve_name
from pathlib import Path

import pytest
import yaml

from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError
from townlet.world.expression.parser import ExpressionParser

PACK = Path(__file__).resolve().parents[4] / "configs" / "reference" / "model_pack"
LEVEL = "L0_demo"
CHECK_EXPR = ("checked.py", "check_expr")
SITES = {
    "spawn": f"levels/{LEVEL}/items.yaml",
    "effect": "effects.yaml",
    "affordance": f"levels/{LEVEL}/affordances.yaml",
    "item": "items.yaml",
    "variable": "variables.yaml",
    "action": "actions.yaml",
    # The level declares its own rules (its meters' tick rules), which replace the pack's whole.
    "rule": f"levels/{LEVEL}/rules.yaml",
    "rule_write": f"levels/{LEVEL}/rules.yaml",
}
INVALID_LITERAL = "one_hot(0, 1) == one_hot(0, 2)"


def _with_expression(pack, site, expression):
    path = pack / SITES[site]
    document = yaml.safe_load(path.read_text()) if path.exists() else {}
    command = {"if": expression, "then": [{"modify": "energy", "value": "0.0"}], "else": []}
    write = {"variable_id": "inventory_weight", "expression": "1.0", "condition": None, "clamp": None, "composition": "overwrite"}
    if site == "spawn":
        document["items_appearance"]["items"][0]["when"] = expression
    elif site == "effect":
        document["effects"]["effect_definitions"][0]["on_spawn"].append(command)
    elif site == "affordance":
        document["affordances"]["affordances"][0]["interactions"]["on_start"].append(command)
    elif site == "item":
        document["items"]["item_types"][0]["interactions"]["on_use"].append(command)
    elif site == "action":
        document["actions"]["custom_actions"][0]["writes"] = [
            {**write, "condition": expression, "phase": "after_interactions", "priority": 0, "telemetry_label": "witness"}
        ]
    elif site in {"rule", "rule_write"}:
        document["rules"]["rules"].append(
            {
                "id": "witness",
                "priority": None,
                "phase": "after_effects",
                "condition": expression if site == "rule" else None,
                "writes": [
                    {
                        **write,
                        "phase": None,
                        "priority": None,
                        "telemetry_label": None,
                        "condition": expression if site == "rule_write" else None,
                    }
                ],
            }
        )
    else:
        document["variables"]["declarations"].append(
            dict(
                id="expression_witness",
                scope="agent",
                type="bool",
                lifetime="episode",
                semantic_type="custom",
                readable_by=["engine"],
                writable_by=["engine"],
                exposed_to=[],
                bounds=None,
                initial_value=False,
                expression=expression,
            )
        )
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    return path


@pytest.mark.parametrize("site", SITES)
@pytest.mark.parametrize(
    ("expression", "diagnostic"),
    [
        ("1 +", "does not parse"),
        (INVALID_LITERAL, "classes must be an integer literal >= 2"),
        ("gather(one_hot(0, 3), 3) > 0.0", "index 3 into width 3"),
        ("is_null(-1)", "requires a reference"),
    ],
)
def test_expression_refusal_is_located(tmp_path, site, expression, diagnostic):
    pack = tmp_path / "pack"
    shutil.copytree(PACK, pack, ignore=shutil.ignore_patterns(".compiled"))
    path = _with_expression(pack, site, expression)
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    witness = next(
        (
            issue
            for issue in caught.value.issues
            if issue.location and issue.location.startswith(f"{path}:") and expression in issue.message and diagnostic in issue.message
        ),
        None,
    )
    assert witness is not None and witness.location is not None, str(caught.value)
    line = int(witness.location.rsplit(":", 1)[1])
    assert expression in path.read_text().splitlines()[line - 1]


def test_separate_bad_reads_calls_and_sites_are_reported_together(tmp_path):
    pack = tmp_path / "pack"
    shutil.copytree(PACK, pack, ignore=shutil.ignore_patterns(".compiled"))
    _with_expression(pack, "spawn", "no_such_function(no_such_name) > uniform(3.0, 2.0) and normal_dist(0.0, -1.0) > 0.0")
    _with_expression(pack, "action", "1 +")
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    diagnostics = "\n".join(issue.format() for issue in caught.value.issues)
    assert "names no variable" in diagnostics
    assert "Unknown function 'no_such_function'" in diagnostics
    assert "range is empty" in diagnostics
    assert "standard deviation is not negative" in diagnostics
    assert "actions.yaml:" in diagnostics and "does not parse" in diagnostics


def test_compiler_and_artifact_load_parse_only_through_check_expr(tmp_path, monkeypatch):
    pack = tmp_path / "pack"
    shutil.copytree(PACK, pack, ignore=shutil.ignore_patterns(".compiled"))
    _with_expression(pack, "spawn", "energy > 0.0")
    _with_expression(pack, "action", "energy > 0.0")
    _with_expression(pack, "rule", "energy > 0.0")

    # Identity verification must use the same nested item binding as fresh lowering. The loop
    # lives in an agent-scoped effect the affordance spawns: `inventory_items` is resolved from
    # `self` as an agent, which an affordance interaction does not bind (refused there at compile).
    effects_path = pack / "effects.yaml"
    effects = yaml.safe_load(effects_path.read_text())
    effects["effects"]["effect_definitions"][0]["on_spawn"].append(
        {"for_each": "inventory_items", "do": [{"modify": "energy", "value": "energy + item.freshness"}]}
    )
    effects_path.write_text(yaml.safe_dump(effects, sort_keys=False))
    path = pack / SITES["affordance"]
    affordances = yaml.safe_load(path.read_text())
    affordances["affordances"]["affordances"][0]["interactions"]["on_start"].append(
        {"spawn_effect": "ate_food", "target": "target", "intensity": 1.0}
    )
    path.write_text(yaml.safe_dump(affordances, sort_keys=False))

    calls: Counter = Counter()
    parse = ExpressionParser.parse

    def count(self, text):
        caller = sys._getframe(1).f_code
        calls[Path(caller.co_filename).name, caller.co_qualname] += 1
        return parse(self, text)

    monkeypatch.setattr(ExpressionParser, "parse", count)
    compiler = UniverseCompiler()
    universe = compiler.compile(pack, use_cache=True)
    assert set(calls) == {CHECK_EXPR}, calls

    calls.clear()
    restored = CompiledUniverse.from_dict(universe.to_dict())
    assert set(calls) == {CHECK_EXPR}, calls
    assert restored.to_dict() == universe.to_dict()


def test_runtime_does_not_import_command_frontend():
    src = PACK.parents[2] / "src" / "townlet"
    files = [
        *(src / "environment").rglob("*.py"),
        *(src / "items").rglob("*.py"),
        *(src / "population").rglob("*.py"),
        *(src / "effects").glob("executor*.py"),
        src / "effects" / "catalog.py",
        src / "effects" / "__init__.py",
    ]
    banned = {"townlet.effects.parser", "townlet.effects.compiler"}
    offenders = []
    for file in files:
        for node in ast.walk(ast.parse(file.read_text())):
            if isinstance(node, ast.Import):
                imports = {name.name for name in node.names}
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if node.level:
                    package = ".".join(("townlet", *file.parent.relative_to(src).parts))
                    module = resolve_name(f"{'.' * node.level}{module}", package)
                imports = {module, *(f"{module}.{name.name}" for name in node.names)}
            else:
                continue
            if imports & banned:
                offenders.append(f"{file.relative_to(src)}:{node.lineno}")
    assert files and not offenders, offenders


@pytest.mark.parametrize("formula", ["2", "2.0"])
def test_typed_delay_preserves_scalar_storage_when_inlining(tmp_path, formula):
    pack = tmp_path / "pack"
    shutil.copytree(PACK, pack, ignore=shutil.ignore_patterns(".compiled"))
    variables = pack / "variables.yaml"
    payload = yaml.safe_load(variables.read_text())
    payload["variables"]["declarations"].append(
        dict(
            id="delay_count",
            scope="global",
            type="scalar",
            lifetime="episode",
            semantic_type="custom",
            readable_by=["engine"],
            writable_by=["engine"],
            exposed_to=[],
            bounds=None,
            initial_value=2.0,
            expression=formula,
        )
    )
    variables.write_text(yaml.safe_dump(payload, sort_keys=False))
    effects = pack / "effects.yaml"
    payload = yaml.safe_load(effects.read_text())["effects"]
    payload["effect_definitions"][0]["on_spawn"].append({"delay": "delay_count", "do": [{"modify": "energy", "value": "0.0"}]})
    effects.write_text(yaml.safe_dump({"effects": payload}, sort_keys=False))
    # A scalar has float32 storage even when its formula consists of integer literals.
    with pytest.raises(CompilationError, match="delay ticks expression must be int"):
        UniverseCompiler().compile(pack, use_cache=False)

    # Substitution inside an expression with an integer result still works.
    payload["effect_definitions"][0]["on_spawn"][-1]["delay"] = "where(delay_count > 0.0, 2, 0)"
    effects.write_text(yaml.safe_dump({"effects": payload}, sort_keys=False))
    UniverseCompiler().compile(pack, use_cache=False)


def test_sample_parameter_hashes_use_checked_trees(tmp_path):
    pack = tmp_path / "pack"
    shutil.copytree(PACK, pack, ignore=shutil.ignore_patterns(".compiled"))
    effects = pack / "effects.yaml"
    payload = yaml.safe_load(effects.read_text())["effects"]
    command = {"sample": "uniform", "store_in": "energy", "params": {"min": "0.0", "max": "1.0"}}
    payload["effect_definitions"][0]["on_spawn"].append(command)
    effects.write_text(yaml.safe_dump({"effects": payload}, sort_keys=False))
    compiler = UniverseCompiler()
    base = compiler.compile(pack, use_cache=False)
    command["params"]["max"] = "( 1.0 )"
    effects.write_text(yaml.safe_dump({"effects": payload}, sort_keys=False))
    respelled = compiler.compile(pack, use_cache=False)
    assert base.effects_hash == respelled.effects_hash


def test_artifact_keeps_transition_rule_grouping_and_draw_sites(tmp_path):
    pack = tmp_path / "pack"
    shutil.copytree(PACK, pack, ignore=shutil.ignore_patterns(".compiled"))
    write = {
        "variable_id": "inventory_weight",
        "expression": "uniform(0.0, 1.0)",
        "phase": None,
        "priority": None,
        "telemetry_label": None,
        "clamp": None,
        "composition": "overwrite",
    }
    added = [
        {
            "id": "second_in_schedule",
            "phase": "after_effects",
            "priority": 2,
            "condition": "energy > 0.0",
            "writes": [
                {**write, "condition": "health < 1.0"},
                {**write, "expression": "uniform(1.0, 2.0)", "condition": None},
            ],
        },
        {
            "id": "first_in_schedule",
            "phase": "after_effects",
            "priority": 1,
            "condition": None,
            "writes": [{**write, "expression": "0.0", "condition": "energy < 0.5"}],
        },
    ]
    path = pack / SITES["rule"]
    rules = yaml.safe_load(path.read_text())
    rules["rules"]["rules"].extend(added)
    path.write_text(yaml.safe_dump(rules, sort_keys=False))

    cold = UniverseCompiler().compile(pack, use_cache=False)
    warm = CompiledUniverse.from_dict(cold.to_dict())
    cold_program = cold.get_level(LEVEL).transition_schedule.transition_rule_program
    warm_program = warm.get_level(LEVEL).transition_schedule.transition_rule_program
    assert cold_program.rules == warm_program.rules
    draw_sites = [rule.draw_site for rule in warm_program.rules if rule.draw_site is not None]
    assert len(draw_sites) == len(set(draw_sites)) == 2


def test_artifact_rejects_spawn_tree_drift_under_an_unchanged_declaration_hash(tmp_path):
    pack = tmp_path / "pack"
    shutil.copytree(PACK, pack, ignore=shutil.ignore_patterns(".compiled"))
    _with_expression(pack, "spawn", "energy > 0.0")
    payload = UniverseCompiler().compile(pack, use_cache=False).to_dict()
    expressions = payload["all_levels"][LEVEL]["level_expressions"]
    key = f"levels/{LEVEL}/items_appearance:items[0].when"
    expressions[key][0] = ["Constant", None, None, None, False]

    with pytest.raises(ValueError, match=re.escape(key) + ".*AST disagrees"):
        CompiledUniverse.from_dict(payload)
