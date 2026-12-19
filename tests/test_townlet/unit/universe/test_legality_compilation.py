"""Legality diagnostics, compiled round trip and behavior-check findings."""

import shutil
from pathlib import Path

import pytest
import yaml

from tests.test_townlet.helpers.group_declarations import group, object_catalog, simple_behavior
from tests.test_townlet.helpers.manual_episode import start_named_action_episode
from townlet.universe.__main__ import main
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

PACK = Path("configs/test/legality_trade")
LEVEL = "L0_trade"


def _compile(pack):
    return UniverseCompiler().compile(pack, use_cache=False, write_cache=False)


@pytest.mark.parametrize(
    ("file", "before", "replacement", "diagnostic"),
    [
        ("actions.yaml", 'when: "gold >= price"', 'when: "gold"', "not bool"),
        ("actions.yaml", 'when: "gold >= price"', 'when: "missing > 0"', "missing"),
        ("levels/L0_trade/affordances.yaml", 'available_when: "stock >= 1 and fuel >= 4"', 'available_when: "1"', "not bool"),
        ("levels/L0_trade/affordances.yaml", 'available_when: "stock >= 1 and fuel >= 4"', 'available_when: "missing > 0"', "missing"),
    ],
)
def test_invalid_predicate_is_refused_at_its_field(tmp_path, file, before, replacement, diagnostic):
    pack = tmp_path / "pack"
    shutil.copytree(PACK, pack)
    path = pack / file
    authored = path.read_text().replace(before, replacement)
    path.write_text(authored)
    line = next(i for i, text in enumerate(authored.splitlines(), 1) if replacement in text)
    with pytest.raises(CompilationError) as caught:
        _compile(pack)
    assert any(issue.location == f"{path}:{line}" and diagnostic in issue.message for issue in caught.value.issues)


def test_legality_program_round_trips():
    universe = _compile(PACK)
    artifact = universe.to_dict()
    level = artifact["all_levels"][LEVEL]
    assert set(level["legality_program"]["actions"]) == {
        str(universe.get_level(LEVEL).runtime_action_space.action_ids[name]) for name in ("BUY", "SELL")
    }
    assert level["legality_program"]["affordances"]
    reloaded = CompiledUniverse.from_dict(artifact)
    assert reloaded.to_dict()["all_levels"][LEVEL]["legality_program"] == level["legality_program"]
    level["legality_program"]["affordances"]["SHOP"] = False
    with pytest.raises(ValueError, match="legality_program"):
        CompiledUniverse.from_dict(artifact)


def test_check_reports_never_legal_buy(capsys):
    assert main(["check", str(PACK), "--level", LEVEL, "--ticks", "12", "--seed", "7"]) == 0
    assert "Never legal: BUY" in capsys.readouterr().out


def test_check_reports_reached_dead_end(tmp_path, capsys):
    pack = tmp_path / "pack"
    shutil.copytree("configs/test/check_wait", pack)
    actions = pack / "actions.yaml"
    actions.write_text(actions.read_text().replace('when: "true"', 'when: "fuel > 3"'))
    assert main(["check", str(pack), "--level", "L0_check", "--ticks", "2", "--seed", "7"]) == 1
    captured = capsys.readouterr()
    assert "No legal action" in captured.out
    assert "tick=1" in captured.out
    assert "in 1 tick from seed 7" in captured.out
    assert not captured.err


@pytest.mark.parametrize("predicate", ["false", "not true"])
def test_compile_refuses_when_all_actions_are_provably_false(tmp_path, predicate):
    pack = tmp_path / "pack"
    shutil.copytree("configs/test/check_wait", pack)
    actions = pack / "actions.yaml"
    actions.write_text(actions.read_text().replace('when: "true"', f'when: "{predicate}"'))
    with pytest.raises(CompilationError, match="NO_LEGAL_ACTION"):
        _compile(pack)


def _object_only_pack(tmp_path: Path, predicate: str) -> Path:
    pack = shutil.copytree("configs/test/check_wait", tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    groups = pack / "groups.yaml"
    roster = yaml.safe_load(groups.read_text())
    roster["groups"]["groups"].append(group("signal", "item", []))
    groups.write_text(yaml.safe_dump(roster, sort_keys=False))
    signal = simple_behavior("signal")
    signal["programs"] = {"read": []}
    catalog = object_catalog([signal], ground=1, arena=1, projection=None)
    # The first item action is disabled. The second keeps its authored index in the checked expressions.
    catalog["actions"] = [
        {"name": name, "source": {"type": "ground", "at": "here"}, "where": condition, "run": "read", "description": None}
        for name, condition in (("SCAN", "true"), ("READ", predicate))
    ]
    (pack / "items.yaml").write_text(yaml.safe_dump({"items": catalog}, sort_keys=False))
    actions = pack / "actions.yaml"
    actions.write_text(actions.read_text().replace('when: "true"', 'when: "false"'))
    level = pack / "levels/L0_check/level.yaml"
    settings = yaml.safe_load(level.read_text())
    settings["level"]["enabled_actions"]["custom"] = ["WAIT", "READ"]
    spawn = {"item_type": "signal", "spawn_count": 1, "placement": {"mode": "random"}, "schedule": None, "max_total": 1, "when": None}
    settings["items_appearance"] = {"version": "1.0", "items": [spawn]}
    level.write_text(yaml.safe_dump(settings, sort_keys=False))
    return pack


@pytest.mark.parametrize("predicate", ["false", "not true"])
def test_disabled_object_actions_cannot_rescue_an_impossible_enabled_set(tmp_path: Path, predicate: str) -> None:
    with pytest.raises(CompilationError, match="NO_LEGAL_ACTION"):
        _compile(_object_only_pack(tmp_path, predicate))


def test_object_selection_can_be_the_only_potentially_legal_action(tmp_path: Path) -> None:
    universe = _compile(_object_only_pack(tmp_path, "placed(item)"))
    reloaded = CompiledUniverse.from_dict(universe.to_dict())
    env, _ = start_named_action_episode(reloaded, level="L0_check", worlds=("w0",))
    mask = env.get_action_masks()[0]
    assert {name for name, index in env.action_ids.items() if mask[index]} == {"READ"}
