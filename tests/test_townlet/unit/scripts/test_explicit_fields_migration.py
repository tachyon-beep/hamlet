"""Preserve established behavior when making authored choices explicit."""

from pathlib import Path

import pytest
import yaml

from scripts.migration_0_2_1 import migrate


def _pack(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "source" / "levels" / "A" / "combined.yml"
    path.parent.mkdir(parents=True)
    path.write_bytes(content.replace("\n", "\r\n").encode())
    return path


def test_materialize_choices_only_in_their_own_declarations(tmp_path: Path) -> None:
    file = _pack(
        tmp_path,
        """\
# Preserve layout and unrelated keys
actions:
  custom_actions:
  - name: WAIT
    commands: [{effect: glow, tags: [a], composition: clamp}]
  - {name: HIT, source_affordance: tile, writes: [{composition: clamp, clamp: [0, 1]}],}
items:
  item_types:
  - tags: [a]
    id: apple
    interactions: {}
  - id: pear
    tags:
    - fruit
    duration: 25  # existing
    interactions:
      on_use: [{modify: mood, value: '2'}]
  - {id: tea, interactions: {}, tags: [warm, drink], cooldown: 4}
items_appearance: {items: [{item_type: apple}, {item_type: pear, max_total: 3, when: 'true'}]}
variables: {declarations: [{id: energy}, {id: full, expression: 'energy > 1'}]}
---
items_appearance: {version: '1.0'}
""",
    )
    original = file.read_bytes()
    dest = tmp_path / "dest"
    migrate(tmp_path / "source", dest)
    result = (dest / file.relative_to(tmp_path / "source")).read_bytes()
    assert file.read_bytes() == original
    assert b"  - name: WAIT\r\n" in result
    assert b"  - id: pear\r\n" in result
    assert b"duration: 25  # existing\r\n" in result
    assert b"\n" not in result.replace(b"\r\n", b"")
    data, empty = yaml.safe_load_all(result)
    wait, hit = data["actions"]["custom_actions"]
    assert wait == {
        "name": "WAIT",
        "commands": [{"effect": "glow", "tags": ["a"], "composition": "clamp"}],
        "source_affordance": None,
        "writes": [],
    }
    assert hit["source_affordance"] == "tile"
    assert hit["writes"] == [{"composition": "overwrite", "clamp": [0, 1]}]
    interactions = dict(on_pickup=[], on_drop=[], on_use=[], local_commands=[], inventory_commands=[])
    apple, pear, tea = data["items"]["item_types"]
    assert apple == {"id": "apple", "duration": None, "cooldown": None, "interactions": interactions}
    assert pear == {
        "id": "pear",
        "duration": 25,
        "cooldown": None,
        "interactions": {**interactions, "on_use": [{"modify": "mood", "value": "2"}]},
    }
    assert tea == {"id": "tea", "duration": None, "cooldown": 4, "interactions": interactions}
    assert data["variables"]["declarations"] == [{"id": "energy", "expression": None}, {"id": "full", "expression": "energy > 1"}]
    assert data["items_appearance"]["items"] == [
        {"item_type": "apple", "max_total": None, "when": None},
        {"item_type": "pear", "max_total": 3, "when": "true"},
    ]
    assert empty == {"items_appearance": {"version": "1.0", "items": []}}
    migrate(dest, tmp_path / "again")
    assert (tmp_path / "again" / file.relative_to(tmp_path / "source")).read_bytes() == result


def test_preserve_label_precedence_phase_bounds_and_write_order(tmp_path: Path) -> None:
    file = _pack(
        tmp_path,
        """\
rules:
  rules:
  - id: ' heat '
    writes:
    - {variable_id: a, effect: null, composition: last_write_wins}
    - {variable_id: b, effect: 'gain: #1', composition: clamp, clamp: [1, 3]}
    - {effect: revive🍎, telemetry_label: null, variable_id: c}
    - variable_id: d
      telemetry_label: explicit
      effect: redundant
      priority: 7
      phase: late
  - {id: cool, priority: 8, writes: [{variable_id: x, effect: null, telemetry_label: null}]}
""",
    )
    dest = tmp_path / "converted"
    migrate(tmp_path / "source", dest)
    result = (dest / file.relative_to(tmp_path / "source")).read_bytes()
    heat, cool = yaml.safe_load(result)["rules"]["rules"]
    assert heat["priority"] is None and cool["priority"] == 8
    inherited = {"phase": None, "priority": None, "telemetry_label": None}
    assert heat["writes"] == [
        {**inherited, "variable_id": "a", "composition": "overwrite"},
        {**inherited, "variable_id": "b", "composition": "overwrite", "clamp": [1, 3], "telemetry_label": "heat:gain: #1"},
        {**inherited, "variable_id": "c", "telemetry_label": "heat:revive🍎"},
        {"variable_id": "d", "telemetry_label": "explicit", "priority": 7, "phase": "late"},
    ]
    assert cool["writes"] == [{**inherited, "variable_id": "x"}]
    migrate(dest, tmp_path / "again")
    assert (tmp_path / "again" / file.relative_to(tmp_path / "source")).read_bytes() == result


def test_migration_cannot_edit_an_unrelated_alias(tmp_path: Path) -> None:
    file = _pack(tmp_path, "variables: {declarations: [&row {id: x}]}\nother: *row\n")
    dest = tmp_path / "out"
    with pytest.raises(ValueError, match=r"combined\.yml.*alias"):
        migrate(tmp_path / "source", dest)
    assert not dest.exists()
    assert file.exists()


@pytest.mark.parametrize("style", ["|", ">-", "|+"])
def test_block_scalars_do_not_consume_following_fields(tmp_path: Path, style: str) -> None:
    file = _pack(
        tmp_path,
        f"""\
rules:
  rules:
  - id: heat
    writes:
    - variable_id: x
      composition: |-
        clamp
      effect: {style}
        heat change
      expression: '1'
items:
  item_types:
  - id: thermal
    tags:
    - {style}
      hot
    interactions: {{}}
""",
    )
    dest = tmp_path / "out"
    migrate(tmp_path / "source", dest)
    output = (dest / file.relative_to(tmp_path / "source")).read_bytes()
    data = yaml.safe_load(output)
    write = data["rules"]["rules"][0]["writes"][0]
    assert write["composition"] == "overwrite"
    assert write["telemetry_label"] == "heat:heat change"
    assert write["expression"] == "1"
    assert data["items"]["item_types"][0]["interactions"]["on_use"] == []
    assert b"\n" not in output.replace(b"\r\n", b"")


def test_missing_custom_verb_effects_cannot_be_guessed(tmp_path: Path) -> None:
    file = _pack(tmp_path, "items: {item_types: [{id: coin, interactions: {local_commands: [{name: FLIP}]}}]}\n")
    with pytest.raises(ValueError, match="combined.yml.*FLIP"):
        migrate(tmp_path / "source", tmp_path / "out")
    assert file.exists() and not (tmp_path / "out").exists()


@pytest.mark.parametrize(("raw", "number"), [('"7"', 7), ("2.0", 2), ("true", 1), ("false", 0)])
def test_migrate_old_priority_coercion_even_when_it_is_the_only_change(tmp_path: Path, raw: str, number: int) -> None:
    file = _pack(
        tmp_path,
        f"""\
rules:
  rules:
  - id: heat
    priority: {raw}  # authored order
    writes: [{{priority: {raw}, telemetry_label: null, phase: null}}]
actions:
  custom_actions:
  - name: REST
    source_affordance: null
    writes: [{{priority: {raw}}}]
other: {{priority: {raw}}}
""",
    )
    output = tmp_path / "out"
    migrate(tmp_path / "source", output)
    converted = output / file.relative_to(tmp_path / "source")
    data = yaml.safe_load(converted.read_bytes())
    rule = data["rules"]["rules"][0]
    action = data["actions"]["custom_actions"][0]
    for row in (rule, rule["writes"][0], action["writes"][0]):
        assert type(row["priority"]) is int
        assert row["priority"] == number
    assert type(data["other"]["priority"]) is type(yaml.safe_load(raw))
    assert b"# authored order" in converted.read_bytes()
    migrate(output, tmp_path / "again")
    assert converted.read_bytes() == (tmp_path / "again" / converted.relative_to(output)).read_bytes()


@pytest.mark.parametrize("raw", ["-1", "1.25", "unknown"])
def test_invalid_priority_is_not_rounded_or_replaced(tmp_path: Path, raw: str) -> None:
    _pack(tmp_path, f"rules: {{rules: [{{id: heat, priority: {raw}}}]}}\n")
    with pytest.raises(ValueError, match=r"combined\.yml.*priority"):
        migrate(tmp_path / "source", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_converting_a_priority_alias_cannot_retype_an_unrelated_field(tmp_path: Path) -> None:
    _pack(tmp_path, "rules: {rules: [{id: heat, priority: &value false}]}\nother: *value\n")
    with pytest.raises(ValueError, match=r"combined\.yml.*alias"):
        migrate(tmp_path / "source", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_drop_empty_compiler_products_but_never_guess_an_authored_predicate(tmp_path: Path) -> None:
    path = _pack(tmp_path, "items_appearance: {items: [{when_ast: null, when: 'true'}]}\n")
    source = tmp_path / "source"
    migrate(source, tmp_path / "one")
    actual = yaml.safe_load((tmp_path / "one" / path.relative_to(source)).read_text())
    assert actual == {"items_appearance": {"items": [{"max_total": None, "when": "true"}]}}
    path.write_text("items_appearance: {items: [{when_ast: [true]}]}\n")
    with pytest.raises(ValueError, match=r"combined\.yml.*when_ast"):
        migrate(source, tmp_path / "two")
    assert not (tmp_path / "two").exists()


@pytest.mark.parametrize("escape", [r"\N", r"\L", r"\P", r"\x90"])
def test_flow_replacement_keeps_escaped_unicode_in_labels(tmp_path: Path, escape: str) -> None:
    effect = f'"before{escape}after🍎"'
    source = f"rules: {{rules: [{{id: heat, writes: [{{effect: {effect}, telemetry_label: null}}]}}]}}\n"
    file = _pack(tmp_path, source)
    migrate(tmp_path / "source", tmp_path / "out")
    output = (tmp_path / "out" / file.relative_to(tmp_path / "source")).read_bytes()
    row = yaml.safe_load(output)["rules"]["rules"][0]
    assert row["writes"][0]["telemetry_label"] == "heat:" + yaml.safe_load(effect)
    assert b"\n" not in output.replace(b"\r\n", b"")
