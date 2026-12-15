"""An affordance's cost, scaling and schedule are written with its expressions and commands.

``costs``, ``costs_per_tick``, ``opening_hours`` and ``modulations`` are not fields: each
refuses, naming what is written instead. ``time_in_window`` uses the level clock.
The four-argument form refuses, naming the three-argument one. A mistyped command target is
reported once, at its line, by name.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from townlet.config.affordances_v2_config import AffordanceParamConfig, AffordancesV2Config
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

CONFIGS = Path(__file__).resolve().parents[4] / "configs"
FIXTURE = CONFIGS / "test" / "meters_fixtures" / "interact_cost_when"
LEVEL = "L0"


def _affordance(**fields: Any) -> dict[str, Any]:
    return {
        "name": "SHOP",
        "interaction_type": "instant",
        "available_when": "true",
        "requires": "true",
        "interactions": {"on_start": [], "per_tick": [], "on_completion": []},
        **fields,
    }


@pytest.mark.parametrize(
    ("key", "value", "names"),
    [
        ("costs", {"money": 5.0}, ("requires", "m >= c", "on_start", "m - c")),
        ("costs_per_tick", {"money": 0.5}, ("requires", "m >= c", "per_tick", "m - c")),
        (
            "opening_hours",
            {"enabled": True, "schedule": [{"start": 9, "end": 17}]},
            ("available_when", "time_in_window(<clock>, start, end)"),
        ),
    ],
)
def test_a_replaced_affordance_key_refuses_naming_its_replacement(key: str, value: object, names: tuple[str, ...]) -> None:
    with pytest.raises(ValidationError) as caught:
        AffordanceParamConfig.model_validate(_affordance(**{key: value}))
    message = str(caught.value)
    assert f"`{key}` is not an affordance field" in message
    for name in names:
        assert name in message


def test_modulations_refuse_naming_the_let() -> None:
    modulation = {"bar": "energy", "affordances": ["SHOP"], "type": "linear_multiplier", "threshold": 0.3, "min_multiplier": 0.5}
    with pytest.raises(ValidationError) as caught:
        AffordancesV2Config.model_validate({"version": "1.0", "affordances": [_affordance()], "modulations": [modulation]})
    message = str(caught.value)
    assert "`modulations` is not an affordances field" in message
    assert "let: eff" in message


def _copy(tmp_path: Path) -> Path:
    pack = tmp_path / "pack"
    shutil.copytree(FIXTURE, pack, ignore=shutil.ignore_patterns(".compiled"))
    return pack


def _edit_affordance(pack: Path, name: str, **fields: Any) -> Path:
    path = pack / "levels" / LEVEL / "affordances.yaml"
    document = yaml.safe_load(path.read_text())
    next(a for a in document["affordances"]["affordances"] if a["name"] == name).update(fields)
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    return path


def _line(path: Path, text: str) -> int:
    return next(number for number, line in enumerate(path.read_text().splitlines(), start=1) if text in line)


def _refusal(pack: Path) -> CompilationError:
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    return caught.value


def test_explicit_period_refuses_naming_the_three_argument_form(tmp_path: Path) -> None:
    pack = _copy(tmp_path)
    path = _edit_affordance(pack, "NAP", available_when="time_in_window(tick, 9, 17, 24)")
    message = str(_refusal(pack))
    assert "Function 'time_in_window' expects at most 3 args, got 4: write time_in_window(time, start, end)" in message
    assert f"{path}:{_line(path, 'time_in_window(tick, 9, 17, 24)')}" in message
    assert message.count("expects at most 3 args") == 1


def test_a_temporally_inactive_level_refuses_windows_at_the_use_site(tmp_path: Path) -> None:
    pack = _copy(tmp_path)
    path = _edit_affordance(pack, "NAP", available_when="time_in_window(tick, 9, 17)")
    message = str(_refusal(pack))
    assert "day_length" in message and "time_in_window" in message
    assert f"{path}:{_line(path, 'time_in_window(tick, 9, 17)')}" in message


def test_a_mistyped_command_target_is_reported_once_at_its_line_by_name(tmp_path: Path) -> None:
    pack = _copy(tmp_path)
    commands = [{"modify": "enrgy", "value": "energy + 0.5"}]
    path = _edit_affordance(pack, "NAP", interactions={"on_start": commands, "per_tick": [], "on_completion": []})
    message = str(_refusal(pack))
    assert message.count("enrgy") == 1, message
    assert f"{path}:{_line(path, 'enrgy')}" in message
