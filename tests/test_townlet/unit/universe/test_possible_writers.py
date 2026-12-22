"""Dependency hints name what the declarations could change, never what a tick did change."""

from __future__ import annotations

import shutil
from pathlib import Path

import msgpack  # type: ignore[import-untyped]
import pytest
import yaml

from tests.test_townlet.helpers.command_pack import LEVEL, member, modify, write_command_pack
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.inspection import possible_writers

ROOT = Path(__file__).resolve().parents[4]
SCHOOLYARD = ROOT / "openspec/recovery/examples/schoolyard"


def _compile(pack: Path) -> CompiledUniverse:
    return UniverseCompiler().compile(pack, use_cache=False, write_cache=False)


def _rows(universe: CompiledUniverse, level: str) -> set[tuple[str, str, str]]:
    rows = possible_writers(universe, level)
    assert all(set(row) == {"variable", "writer", "kind", "reads"} for row in rows)
    found = [(row["variable"], row["writer"], row["kind"]) for row in rows]
    assert len(found) == len(set(found)), "each variable and writer appears once"
    return set(found)


def _reads(universe: CompiledUniverse, level: str) -> dict[tuple[str, str], list[str]]:
    return {(row["variable"], row["writer"]): row["reads"] for row in possible_writers(universe, level)}


@pytest.fixture(scope="module")
def schoolyard() -> CompiledUniverse:
    return _compile(SCHOOLYARD)


def test_affordance_commands_and_rules_are_listed_for_the_variables_they_write(schoolyard: CompiledUniverse) -> None:
    assert _rows(schoolyard, "L0") == {
        ("money", "Job", "affordance"),
        ("tiredness", "Job", "affordance"),
        ("tiredness", "Bed", "affordance"),
        ("tiredness", "fatigue", "rule"),
        ("health", "exhaustion", "rule"),
    }


def test_the_same_hints_come_from_a_reloaded_artifact(schoolyard: CompiledUniverse) -> None:
    payload = msgpack.packb(schoolyard.to_dict(), use_bin_type=True)
    loaded = CompiledUniverse.from_dict(msgpack.unpackb(payload, raw=False, strict_map_key=False))
    assert possible_writers(loaded, "L0") == possible_writers(schoolyard, "L0")


def test_actions_effects_and_item_programs_are_listed_with_their_kind() -> None:
    assert ("coins", "BUY_BLANK", "action") in _rows(_compile(ROOT / "configs/reference/workshop"), "L0")
    lunchbox = _rows(_compile(ROOT / "configs/reference/lunchbox"), "L0")
    assert {("energy", "nourished", "effect"), ("item.servings", "lunchbox", "item")} <= lunchbox


def test_a_target_the_level_does_not_deploy_is_not_a_possible_writer() -> None:
    universe = _compile(ROOT / "configs/default_curriculum")
    for name in universe.available_levels:
        level = universe.get_level(name)
        writers = {writer for _, writer, kind in _rows(universe, name) if kind == "affordance"}
        assert writers and writers <= set(level.settings.enabled_affordances), name
    minimal = {writer for _, writer, kind in _rows(universe, "L0_0_minimal") if kind == "affordance"}
    assert minimal == {"SLEEP"}


def test_a_formula_lists_what_it_reads_and_a_drawn_variable_its_own_draw(tmp_path: Path) -> None:
    pack = tmp_path / "pack"
    shutil.copytree(SCHOOLYARD, pack, ignore=shutil.ignore_patterns(".compiled"))
    (path,) = [file for file in pack.rglob("*.yaml") if "groups" in yaml.safe_load(file.read_text())]
    body = yaml.safe_load(path.read_text())
    agent = next(group for group in body["groups"]["groups"] if any(member["id"] == "money" for member in group["members"]))
    for name, expression in (("rate", "uniform(0.0, 1.0)"), ("price", "money * rate")):
        agent["members"].append(
            {
                "id": name,
                "type": "scalar",
                "lifetime": "episode",
                "expression": expression,
                "initial_value": 0.0,
                "bounds": None,
                "readable_by": ["engine", "agent"],
                "writable_by": ["engine"],
                "exposed_to": [],
            }
        )
    path.write_text(yaml.safe_dump(body, sort_keys=False))
    rows = _rows(_compile(pack), "L0")
    assert {row for row in rows if row[0] in {"rate", "price"}} == {
        ("rate", "var:rate", "sample"),
        ("price", "money", "formula"),
        ("price", "rate", "formula"),
    }
    reads = _reads(_compile(pack), "L0")
    # `price` is worked out from both, and `rate` from its draw alone.
    assert reads["price", "money"] == ["money"] and reads["rate", "var:rate"] == []


def test_each_kind_of_writer_names_the_variables_it_reads(schoolyard: CompiledUniverse) -> None:
    curriculum = _reads(_compile(ROOT / "configs/default_curriculum"), "L3_temporal_mechanics")
    assert curriculum["health", "hunger_hurts_health"] == ["satiation"]
    # Another write of the same offer reads other variables. `mood_factor` is worked out from mood.
    assert "mood" in curriculum["money", "WORK"] and "satiation" not in curriculum["money", "WORK"]
    assert _reads(schoolyard, "L0")["health", "exhaustion"] == ["tiredness"]
    workshop = _reads(_compile(ROOT / "configs/reference/workshop"), "L0")
    assert workshop["key", "OPEN_DOOR"] == ["key"] and workshop["blank", "BUY_BLANK"] == ["blank", "coins"]
    lunchbox = _reads(_compile(ROOT / "configs/reference/lunchbox"), "L0")
    assert lunchbox["energy", "nourished"] == ["boost", "energy"] and lunchbox["item.servings", "lunchbox"] == ["item.servings"]


def test_a_command_reads_through_its_let_names_and_the_conditions_around_it(tmp_path: Path) -> None:
    pack = write_command_pack(
        tmp_path / "pack",
        {
            "MIX": [
                {"let": "share", "value": "a * 2.0"},
                {
                    "if": "b > 0.0",
                    "then": [modify("out", "share")],
                    "else": [{"sample": "uniform", "params": {"min": 0.0, "max": "c"}, "store_in": "drawn"}],
                },
                modify("other", "d"),
            ]
        },
        members=[member(name) for name in ("a", "b", "c", "d", "out", "drawn", "other")],
    )
    reads = _reads(_compile(pack), LEVEL)
    assert (reads["out", "MIX"], reads["drawn", "MIX"], reads["other", "MIX"]) == (["a", "b"], ["b", "c"], ["d"])
