"""``inspect --level`` names what draws from the random sequence that a world's items share."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from tests.test_townlet.helpers.relay_pack import edit_yaml, line_of
from townlet.universe import __main__ as cli

LEVEL = "L0_smoke"
SHARED = "Item placement and timing share one random sequence in each world"


@pytest.fixture
def pack(tmp_path: Path) -> Path:
    target = tmp_path / "pack"
    shutil.copytree("configs/test/items_smoke", target, ignore=shutil.ignore_patterns(".compiled"))
    return target


def _keep_one_rule(pack: Path, **changes: Any) -> Path:
    rules = pack / "levels" / LEVEL / "items.yaml"

    def one(document: Any) -> None:
        items = document["items_appearance"]["items"]
        items[:] = [{**items[0], **changes}]

    edit_yaml(rules, one)
    return rules


def _inspect(pack: Path, capsys: pytest.CaptureFixture[str]) -> tuple[dict[str, Any] | None, list[str]]:
    """The JSON field, and the lines about it in the text."""
    assert cli.main(["compile", str(pack)]) == 0
    capsys.readouterr()
    assert cli.main(["inspect", str(pack), "--level", LEVEL, "--format", "json"]) == 0
    field = json.loads(capsys.readouterr().out)["item_sequence"]
    assert cli.main(["inspect", str(pack), "--level", LEVEL]) == 0
    lines = capsys.readouterr().out.splitlines()
    starts = [number for number, line in enumerate(lines) if line.startswith(SHARED)]
    if not starts:
        return field, []
    (start,) = starts
    drawers = 0 if field is None else len(field["draws"])
    return field, lines[start : start + 1 + drawers]


@pytest.mark.parametrize(
    ("placement", "schedule", "spawn_count", "draws"),
    [
        ({"mode": "random"}, {"type": "periodic", "period": 5}, 0, ["places"]),
        ({"mode": "random"}, None, 2, ["places"]),
        ({"mode": "random"}, {"type": "normal", "mean": 9.0, "std_dev": 2.0}, 1, ["places", "replacement delays"]),
        ({"mode": "grid", "grid_spacing": 1}, {"type": "normal", "mean": 9.0, "std_dev": 2.0}, 1, ["replacement delays"]),
        ({"mode": "grid", "grid_spacing": 1}, {"type": "poisson", "rate": 0.1}, 1, ["replacement chances"]),
        ({"mode": "grid", "grid_spacing": 1}, {"type": "periodic", "period": 5}, 1, []),
        ({"mode": "random"}, None, 0, []),
    ],
)
def test_one_rule_is_listed_with_what_it_draws(
    pack: Path,
    capsys: pytest.CaptureFixture[str],
    placement: dict[str, Any],
    schedule: dict[str, Any] | None,
    spawn_count: int,
    draws: list[str],
) -> None:
    rules = _keep_one_rule(pack, placement=placement, schedule=schedule, spawn_count=spawn_count)
    field, lines = _inspect(pack, capsys)
    assert field is not None and field["scope"] == "world"
    if not draws:
        assert field["draws"] == [] and lines == [f"{SHARED}. Nothing in this level draws from it."]
        return
    (row,) = field["draws"]
    assert (row["kind"], row["name"], row["draws"]) == ("rule", "apple", draws)
    where = line_of(rules, "item_type: apple")
    assert row["origin"]["location"].endswith(where)
    assert lines[0] == f"{SHARED}, so one more draw changes the later ones"
    assert lines[1].startswith(f"  rule apple draws {' and '.join(draws)} at ") and f"{where}:" in lines[1]


def test_every_rule_of_the_shipped_level_is_listed_in_order(pack: Path, capsys: pytest.CaptureFixture[str]) -> None:
    field, lines = _inspect(pack, capsys)
    assert field is not None
    assert [row["name"] for row in field["draws"]] == ["apple", "medkit", "coin"] and len(lines) == 4


def test_a_command_that_places_at_random_is_listed_with_its_owner(pack: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _keep_one_rule(pack, placement={"mode": "grid", "grid_spacing": 1}, schedule=None, spawn_count=1)
    scatter = {"spawn_item": "coin", "position": "random", "quantity": 1, "do": []}
    items, effects = pack / "items.yaml", pack / "effects.yaml"
    edit_yaml(items, lambda doc: doc["items"]["item_types"][0]["programs"]["release"][-1].update(position="random"))
    nested = {"if": "item.condition > 0.5", "then": [scatter], "else": []}
    edit_yaml(effects, lambda doc: doc["effects"]["effect_definitions"][1]["on_spawn"].append(nested))
    field, lines = _inspect(pack, capsys)
    assert field is not None
    assert [(row["kind"], row["name"], row["draws"]) for row in field["draws"]] == [
        ("item", "apple", ["places"]),
        ("effect", "item_degradation", ["places"]),
    ]
    assert f"{line_of(items, 'id: apple')}:" in lines[1] and f"{line_of(effects, 'id: item_degradation')}:" in lines[2]


def test_a_level_without_items_has_no_such_sequence(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pack = tmp_path / "pack"
    shutil.copytree("configs/test/effects_smoke", pack, ignore=shutil.ignore_patterns(".compiled"))
    (level,) = (path.name for path in (pack / "levels").iterdir())
    assert cli.main(["compile", str(pack)]) == 0
    capsys.readouterr()
    assert cli.main(["inspect", str(pack), "--level", level, "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["item_sequence"] is None
    assert cli.main(["inspect", str(pack), "--level", level]) == 0
    assert SHARED not in capsys.readouterr().out
