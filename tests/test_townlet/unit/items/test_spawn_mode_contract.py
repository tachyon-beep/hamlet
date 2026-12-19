"""Each spawn schedule and placement mode carries exactly its own required fields (#94).

Every mode's fields used to be optional on one model, so a mode without its parameter
compiled and spawned nothing (or never respawned), and another mode's fields were accepted
and ignored. A second appearance rule for one item type compiled too, though respawn is
keyed by item type and only the first rule ever governed it.

The payloads are plain dicts, as an author writes them.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from townlet.config.items_config import ItemAppearanceRuleConfig
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

ITEMS_SMOKE = Path("configs/test/items_smoke")
LEVEL = "L0_smoke"

RANDOM: dict[str, Any] = {"mode": "random"}

VALID_SCHEDULES: dict[str, dict[str, Any]] = {
    "periodic": {"type": "periodic", "period": 5},
    "time_window": {"type": "time_window", "start_tick": 2, "end_tick": 9},
    "poisson": {"type": "poisson", "rate": 0.5},
    "normal": {"type": "normal", "mean": 10.0, "std_dev": 2.0},
}

VALID_PLACEMENTS: dict[str, dict[str, Any]] = {
    "random": {"mode": "random"},
    "fixed": {"mode": "fixed", "fixed_positions": [[0, 0]]},
    "grid": {"mode": "grid", "grid_spacing": 2},
    "scripted": {"mode": "scripted", "script": [{"tick": 0, "position": [0, 0]}]},
}


def _rule(*, placement: Any = RANDOM, schedule: Any = None, **extra: Any) -> dict[str, Any]:
    return {"item_type": "apple", "spawn_count": 1, "placement": placement, "max_total": None, "when": None, "schedule": schedule, **extra}


def _without(payload: dict[str, Any], field: str) -> dict[str, Any]:
    return {key: value for key, value in payload.items() if key != field}


@pytest.mark.parametrize("mode", sorted(VALID_SCHEDULES))
def test_each_schedule_mode_validates_with_exactly_its_fields(mode: str) -> None:
    rule = ItemAppearanceRuleConfig.model_validate(_rule(schedule=VALID_SCHEDULES[mode]))
    assert rule.schedule is not None and rule.schedule.type == mode


@pytest.mark.parametrize("mode", sorted(VALID_PLACEMENTS))
def test_each_placement_mode_validates_with_exactly_its_fields(mode: str) -> None:
    # A scripted rule's script places its items, so it declares spawn_count 0.
    rule = ItemAppearanceRuleConfig.model_validate(_rule(placement=VALID_PLACEMENTS[mode], spawn_count=0 if mode == "scripted" else 1))
    assert rule.placement.mode == mode


@pytest.mark.parametrize(
    ("mode", "missing"),
    [
        ("periodic", "period"),
        ("time_window", "start_tick"),
        ("time_window", "end_tick"),
        ("poisson", "rate"),
        ("normal", "mean"),
        ("normal", "std_dev"),
    ],
)
def test_a_schedule_without_its_parameter_refuses(mode: str, missing: str) -> None:
    with pytest.raises(ValidationError, match=missing):
        ItemAppearanceRuleConfig.model_validate(_rule(schedule=_without(VALID_SCHEDULES[mode], missing)))


@pytest.mark.parametrize(
    ("mode", "missing"),
    [("fixed", "fixed_positions"), ("grid", "grid_spacing"), ("scripted", "script")],
)
def test_a_placement_without_its_parameter_refuses(mode: str, missing: str) -> None:
    with pytest.raises(ValidationError, match=missing):
        ItemAppearanceRuleConfig.model_validate(_rule(placement=_without(VALID_PLACEMENTS[mode], missing)))


@pytest.mark.parametrize(
    ("mode", "foreign"),
    [
        ("periodic", {"rate": 0.5}),
        ("time_window", {"period": 3}),
        ("poisson", {"mean": 4.0}),
        ("normal", {"end_tick": 7}),
    ],
)
def test_a_schedule_with_another_modes_field_refuses(mode: str, foreign: dict[str, Any]) -> None:
    (field,) = foreign
    with pytest.raises(ValidationError, match=field):
        ItemAppearanceRuleConfig.model_validate(_rule(schedule={**VALID_SCHEDULES[mode], **foreign}))


@pytest.mark.parametrize(
    ("mode", "foreign"),
    [
        ("random", {"fixed_positions": [[1, 1]]}),
        ("fixed", {"grid_spacing": 2}),
        ("grid", {"script": [{"tick": 3, "position": [1, 1]}]}),
        ("scripted", {"fixed_positions": [[1, 1]]}),
    ],
)
def test_a_placement_with_another_modes_field_refuses(mode: str, foreign: dict[str, Any]) -> None:
    (field,) = foreign
    with pytest.raises(ValidationError, match=field):
        ItemAppearanceRuleConfig.model_validate(_rule(placement={**VALID_PLACEMENTS[mode], **foreign}))


@pytest.mark.parametrize(
    ("schedule", "placement", "reason"),
    [
        ({}, RANDOM, "type"),  # an empty schedule names no mode
        ({"type": "time_window", "start_tick": 9, "end_tick": 2}, RANDOM, "end_tick"),  # an inverted window holds no tick
        ({"type": "poisson", "rate": 0.0}, RANDOM, "rate"),  # rate 0 never spawns
        (None, {"mode": "fixed", "fixed_positions": []}, "fixed_positions"),
        (None, {"mode": "scripted", "script": []}, "script"),
        (None, {"mode": "scripted", "script": [{"tick": 3}]}, "position"),
        (None, {"mode": "scripted", "script": [{"position": [0, 0]}]}, "tick"),
        (None, {"mode": "scripted", "script": [{"tick": 3, "position": [0, 0], "count": 2}]}, "count"),
        (None, {"mode": "scripted", "script": [{"tick": 3, "position": [True, 0]}]}, "position"),  # cells are strict ints
        (None, {"mode": "scripted", "script": [{"tick": 2.0, "position": [0, 0]}]}, "tick"),
    ],
)
def test_a_mode_that_could_never_spawn_refuses(schedule: Any, placement: Any, reason: str) -> None:
    with pytest.raises(ValidationError, match=reason):
        ItemAppearanceRuleConfig.model_validate(_rule(schedule=schedule, placement=placement))


@pytest.mark.parametrize("field", ["placement", "schedule"])
def test_placement_and_schedule_have_no_hidden_default(field: str) -> None:
    with pytest.raises(ValidationError, match=field):
        ItemAppearanceRuleConfig.model_validate(_without(_rule(), field))


def test_a_second_rule_for_one_item_type_refuses_naming_both_locations(tmp_path: Path) -> None:
    pack = Path(shutil.copytree(ITEMS_SMOKE, tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled")))
    path = pack / "levels" / LEVEL / "items.yaml"
    document = yaml.safe_load(path.read_text())
    rules = document["items_appearance"]["items"]
    rules.append({**rules[0], "spawn_count": 1, "schedule": {"type": "poisson", "rate": 0.5}})  # apple again, last
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    lines = path.read_text().splitlines()
    apple_lines = [number for number, line in enumerate(lines, start=1) if re.match(r"^\s*- item_type: apple$", line)]
    assert len(apple_lines) == 2

    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)

    message = str(caught.value)
    assert "DECLARATION_COLLISION" in message and "'apple'" in message, message
    for line in apple_lines:
        assert f"{path}:{line}" in message, message


# ----------------------------------------------------------------------------- rulings (2026-12-10)


@pytest.mark.parametrize("mode", sorted(VALID_SCHEDULES))
def test_a_scripted_rule_refuses_a_schedule(mode: str) -> None:
    """The script is the only authority for a scripted rule's timing."""
    with pytest.raises(ValidationError, match="schedule: null"):
        ItemAppearanceRuleConfig.model_validate(
            _rule(placement=VALID_PLACEMENTS["scripted"], schedule=VALID_SCHEDULES[mode], spawn_count=0)
        )


@pytest.mark.parametrize("count", [1, 3])
def test_a_scripted_rule_refuses_a_nonzero_spawn_count(count: int) -> None:
    """Every due event places one item; a spawn_count would be a silent per-tick cap."""
    with pytest.raises(ValidationError, match="spawn_count: 0"):
        ItemAppearanceRuleConfig.model_validate(_rule(placement=VALID_PLACEMENTS["scripted"], spawn_count=count))


def test_an_open_ended_time_window_is_declared_with_a_null_end_tick() -> None:
    rule = ItemAppearanceRuleConfig.model_validate(_rule(schedule={"type": "time_window", "start_tick": 5, "end_tick": None}))
    assert rule.schedule is not None and rule.schedule.type == "time_window" and rule.schedule.end_tick is None
