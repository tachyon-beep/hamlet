"""A meter's dynamics are authored rules and terminals, and nothing else.

``configs/test/terminal_goal`` declares ``fuel``, a bounded agent variable, with its drain as the
``tick`` rule ``tick_fuel`` and its floor as the ``out_of_fuel`` terminal. Each test copies the
pack to ``tmp_path`` and edits the copy, so the engine, not a shipped declaration, is what is tested:

- a meter with no tick rule moves nothing;
- a bound with no terminal ends nothing;
- a terminal authored with a lethal bound's conventional id is an ordinary terminal, and a drive
  term may name it and pay at that bound.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.manual_episode import start_named_action_episode
from townlet.universe.compiler import UniverseCompiler

PACK = Path("configs/test/terminal_goal")
LEVEL = "L0_goal"
WORLDS = ("a", "b")


def _edit(path: Path, change: Callable[[dict], None]) -> None:
    body = yaml.safe_load(path.read_text())
    change(body)
    path.write_text(yaml.safe_dump(body, sort_keys=False))


def _copy(root: Path) -> Path:
    return shutil.copytree(PACK, root / "terminal_goal", ignore=shutil.ignore_patterns(".compiled"))


def _drop_out_of_fuel(level: Path) -> None:
    """Delete the authored ``out_of_fuel`` terminal and the term that pays it."""
    _edit(
        level / "terminals.yaml",
        lambda t: t["terminals"].update(conditions=[c for c in t["terminals"]["conditions"] if c["id"] != "out_of_fuel"], stops=["goal"]),
    )
    _edit(
        level / "drive.yaml",
        lambda d: d["drive"].update(extrinsic=[term for term in d["drive"]["extrinsic"] if term.get("terminal") != "out_of_fuel"]),
    )


def _start(pack: Path):
    universe = UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
    return start_named_action_episode(universe, level=LEVEL, worlds=WORLDS)


def test_a_meter_without_its_tick_rule_changes_nothing(tmp_path: Path) -> None:
    """Fuel's 1.0 drain is its authored ``tick`` rule and nothing else; with the rule deleted fuel stays put."""
    pack = _copy(tmp_path)
    (pack / "levels" / LEVEL / "rules.yaml").unlink()
    env, act = _start(pack)
    start = env.vfs_registry.get("fuel", reader="engine").clone()
    for _ in range(3):
        act("WAIT")
    assert torch.equal(env.vfs_registry.get("fuel", reader="engine"), start)
    assert not env.dones.any()


def test_a_bound_without_a_terminal_ends_nothing(tmp_path: Path) -> None:
    """Fuel drains to its low bound under its rule; the bound alone ends no world (a lethal bound
    is an authored terminal, and there is none once ``out_of_fuel`` is deleted)."""
    pack = _copy(tmp_path)
    level = pack / "levels" / LEVEL
    _drop_out_of_fuel(level)
    env, act = _start(pack)
    for _ in range(6):
        result = act("WAIT")
        assert (result.info["terminal"] < 0).all()
    assert (env.vfs_registry.get("fuel", reader="engine") == 0.0).all()
    assert not env.dones.any()


@pytest.mark.parametrize("value", ["-3.0", "0.0"])
def test_a_drive_term_may_name_a_terminal_at_a_lethal_bound(tmp_path: Path, value: str) -> None:
    """``fuel_lethal_min`` authored first is an ordinary terminal (its name means nothing to the
    engine): it ends the world when fuel reaches 0 and pays exactly its own term."""
    pack = _copy(tmp_path)
    level = pack / "levels" / LEVEL
    _drop_out_of_fuel(level)
    _edit(
        level / "terminals.yaml",
        lambda t: (
            t["terminals"]["conditions"].insert(0, {"id": "fuel_lethal_min", "when": "fuel <= 0.0"}),
            t["terminals"]["stops"].insert(0, "fuel_lethal_min"),
        ),
    )
    _edit(
        level / "drive.yaml",
        lambda d: d["drive"]["extrinsic"].append(
            {
                "weight": "1.0",
                "id": "fuel_lethal_min_pay",
                "kind": "terminal",
                "terminal": "fuel_lethal_min",
                "when": "true",
                "value": value,
            }
        ),
    )
    env, act = _start(pack)
    terminals = [entry["id"] for entry in env.level.terminal_program.to_plain()["conditions"]]
    assert terminals == ["fuel_lethal_min", "goal"]
    fuel = env.vfs_registry.get("fuel", reader="engine").clone()
    while bool((fuel > 1.0).all()):
        act("WAIT")
        fuel = env.vfs_registry.get("fuel", reader="engine").clone()
    result = act("WAIT")
    assert result.info["terminal"].tolist() == [0, 0]
    assert env.dones.all()
    # The ending step pays the lethal terminal's term and nothing else (a step term pays only on
    # a live step that does not end).
    expected = torch.full((len(WORLDS),), float(value), dtype=torch.float64)
    assert torch.equal(result.info["reward_components"]["extrinsic"], expected)
