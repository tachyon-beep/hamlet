"""Compiler refusals and declaration purity at the pack boundary."""

from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from tests.test_townlet._fixtures.command_namespace import command_symbols
from townlet.effects.compiler import CommandCompiler
from townlet.effects.schema import CommandNode, CommandType
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.declarations import DeclarationStore
from townlet.universe.errors import CompilationError
from townlet.vfs.namespace import INTERACTION_PIPELINE

DEFAULT = Path("configs/default_curriculum")
REFERENCE = Path("configs/reference/model_pack")
L1 = "L1_full_observability"
TEMPORAL = "L3_temporal_mechanics"


def _copy(source: Path, tmp_path: Path) -> Path:
    return shutil.copytree(source, tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))


def test_unknown_item_spawn_effect_names_declared_ids_and_source(tmp_path: Path) -> None:
    pack = _copy(REFERENCE, tmp_path)
    path = pack / "renamed-catalog.yml"
    (pack / "items.yaml").rename(path)
    text = path.read_text().replace("spawn_effect: ate_food", "spawn_effect: ate_foood")
    path.write_text(text)
    line = next(i for i, value in enumerate(text.splitlines(), 1) if "spawn_effect: ate_foood" in value)

    with pytest.raises(CompilationError) as raised:
        UniverseCompiler().compile(pack, use_cache=False)

    (issue,) = raised.value.issues
    assert issue.location == f"{path}:{line}"
    assert "ate_foood" in issue.message
    assert "Declared effect ids: ['ate_food']" in issue.message


def test_cli_reports_action_parse_error_at_expression_line(tmp_path: Path) -> None:
    pack = _copy(Path("configs/test/episode_lanes"), tmp_path)
    path = pack / "actions.yaml"
    text = path.read_text().replace("expression: '0.0'", 'expression: "1 +"')
    path.write_text(text)
    line = next(i for i, value in enumerate(text.splitlines(), 1) if 'expression: "1 +"' in value)
    result = subprocess.run(
        [sys.executable, "-m", "townlet.universe", "validate", str(pack)],
        capture_output=True,
        text=True,
        check=False,
    )

    output = result.stdout + result.stderr
    assert result.returncode == 1
    assert "Traceback" not in output
    assert f"{path}:{line}" in output
    assert "custom_actions[2].writes[0].expression" in output
    assert "1 +" in output


def test_recompiling_from_one_store_preserves_authored_clock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pack = _copy(DEFAULT, tmp_path)
    store = DeclarationStore.discover(pack)
    declaration = store.declarations[TEMPORAL, "level"]
    monkeypatch.setattr(DeclarationStore, "discover", lambda _path: store)
    compiler = UniverseCompiler()

    first = compiler.compile(pack, use_cache=False).to_dict()
    second = compiler.compile(pack, use_cache=False).to_dict()
    first.pop("metadata")
    second.pop("metadata")

    assert first == second
    assert declaration.value["day_length"] == {"period_of": "day_phase"}


def test_clock_is_recognized_from_parenthesized_ambient_tick(tmp_path: Path) -> None:
    pack = _copy(DEFAULT, tmp_path)
    path = pack / "variables.yaml"
    path.write_text(path.read_text().replace("expression: tick", 'expression: "(tick)"'))

    compiled = UniverseCompiler().compile(pack, use_cache=False)

    assert compiled.get_level(TEMPORAL).settings.day_length == 24


def test_command_checking_returns_new_nodes_and_keeps_authored_nodes_frozen() -> None:
    symbols = command_symbols({"energy": "float"})
    compiler = CommandCompiler(
        symbols.namespace, context=INTERACTION_PIPELINE, time_enabled=symbols.time_enabled, expressions=symbols.expressions
    )
    child = CommandNode(type=CommandType.MODIFY, path="energy", value_expr="0.5")
    source = CommandNode(type=CommandType.IF, condition_expr="true", then_commands=[child])

    checked = compiler.compile_command(source)

    assert checked.condition_ast is not None
    assert checked.then_commands is not None and checked.then_commands[0].value_ast is not None
    assert source.condition_ast is None
    assert child.value_ast is None
    with pytest.raises(FrozenInstanceError):
        setattr(child, "value_expr", "0.2")


def test_unknown_nested_effect_spawn_names_catalog_and_source(tmp_path: Path) -> None:
    pack = _copy(REFERENCE, tmp_path)
    path = pack / "effects.yaml"
    text = path.read_text().replace(
        '        - modify: is_digesting\n          value: "true"',
        '        - if: "false"\n          then: []\n          else:\n'
        "            - spawn_effect: unavailable\n              target: target\n              intensity: 1.0",
    )
    path.write_text(text)
    line = next(i for i, value in enumerate(text.splitlines(), 1) if "spawn_effect: unavailable" in value)

    with pytest.raises(CompilationError) as raised:
        UniverseCompiler().compile(pack, use_cache=False)

    (issue,) = raised.value.issues
    assert issue.location == f"{path}:{line}"
    assert "on_spawn[0].else[0]" in issue.message
    assert "unavailable" in issue.message
    assert "Declared effect ids: ['ate_food']" in issue.message


@pytest.mark.parametrize(
    ("path_name", "original", "replacement", "site"),
    [
        (
            "effects.yaml",
            '        - modify: is_digesting\n          value: "true"',
            '        - sample: categorical\n          store_in: energy\n          params:\n            probs:\n            - "1 +"',
            "effect_definitions[0].on_spawn[0].params.probs[0]",
        ),
        (
            "levels/L0_demo/items.yaml",
            "when: null",
            'when: "1 +"',
            "items[0].when",
        ),
    ],
)
def test_nested_expression_syntax_diagnostics_have_field_lines(
    tmp_path: Path, path_name: str, original: str, replacement: str, site: str
) -> None:
    pack = _copy(REFERENCE, tmp_path)
    path = pack / path_name
    text = path.read_text().replace(original, replacement)
    path.write_text(text)
    line = next(i for i, value in enumerate(text.splitlines(), 1) if '"1 +"' in value)

    with pytest.raises(CompilationError) as raised:
        UniverseCompiler().compile(pack, use_cache=False)

    (issue,) = raised.value.issues
    assert issue.location == f"{path}:{line}"
    assert site in issue.message
    assert "1 +" in issue.message


@pytest.mark.parametrize("when", ["energy > 0.0", None])
def test_compiling_item_predicate_does_not_write_onto_declaration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, when: str | None
) -> None:
    from townlet.universe.raw_configs_v21 import RawConfigsV21

    pack = _copy(REFERENCE, tmp_path)
    path = pack / "levels/L0_demo/items.yaml"
    text = path.read_text()
    if when is not None:
        path.write_text(text.replace("when: null", f'when: "{when}"'))
    raw = RawConfigsV21.from_experiment_dir(pack)
    authored = raw.levels["L0_demo"].items_appearance
    assert authored is not None
    (rule,) = authored.items
    monkeypatch.setattr(RawConfigsV21, "from_declarations", lambda store: raw)

    compiled = UniverseCompiler().compile(pack, use_cache=False)
    appearance = compiled.get_level("L0_demo").spawn_program
    assert appearance is not None
    (compiled_rule,) = appearance.items

    assert (compiled_rule.when_ast is not None) == (when is not None)
    assert rule.when_ast is None
    assert "when_ast" not in rule.model_fields_set


@pytest.mark.parametrize("value", ["null", "false", "'not a compiled tree'"])
def test_item_predicate_ast_is_compiler_owned(tmp_path: Path, value: str) -> None:
    pack = _copy(REFERENCE, tmp_path)
    path = pack / "levels/L0_demo/items.yaml"
    text = path.read_text()
    assert "when: null" in text
    path.write_text(text.replace("when: null", f"when: null\n      when_ast: {value}"))
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    assert "when_ast" in str(caught.value)
    assert "when" in caught.value.issues[0].message
