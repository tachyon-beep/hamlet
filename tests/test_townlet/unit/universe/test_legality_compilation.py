"""Legality diagnostics, compiled round trip and behavior-check findings."""

import shutil
from pathlib import Path

import pytest

from townlet.universe.__main__ import main
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

PACK = Path("configs/test/legality_trade")
LEVEL = "L0_trade"


def _compile(pack, level=LEVEL):
    return UniverseCompiler().compile(pack, primary_level=level, use_cache=False, write_cache=False)


@pytest.mark.parametrize(
    ("file", "before", "replacement", "diagnostic"),
    [
        ("actions.yaml", 'when: "gold >= price"', 'when: "gold"', "not bool"),
        ("actions.yaml", 'when: "gold >= price"', 'when: "missing > 0"', "missing"),
        ("levels/L0_trade/affordances.yaml", 'available_when: "stock >= 1 and bar.fuel >= 4"', 'available_when: "1"', "not bool"),
        ("levels/L0_trade/affordances.yaml", 'available_when: "stock >= 1 and bar.fuel >= 4"', 'available_when: "missing > 0"', "missing"),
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
    actions.write_text(actions.read_text().replace('when: "true"', 'when: "bar.fuel > 3"'))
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
        _compile(pack, "L0_check")
