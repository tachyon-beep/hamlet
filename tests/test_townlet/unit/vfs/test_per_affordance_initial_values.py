"""Each affordance group declares the same columns with its own initial value.

Level slots read their matching group's value. The roster includes every
affordance, even one the level does not deploy.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from tests.test_townlet.helpers.group_declarations import group
from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

WITNESS = Path(__file__).resolve().parents[4] / "configs" / "static_epistemic_access"
LEVEL = "L0_simple"


def _edit(path: Path, edit: Any) -> None:
    payload = yaml.safe_load(path.read_text())
    edit(payload)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def _pack(tmp_path: Path, initial: dict[str, float], *, deployed: list[str]) -> Path:
    pack = tmp_path / "pack"
    shutil.copytree(WITNESS, pack, ignore=shutil.ignore_patterns(".compiled"))

    def write_initial_values(doc: dict) -> None:
        rows = doc["groups"]["groups"]
        affordances = {row["name"]: row for row in rows if row["kind"] == "affordance"}
        for name, value in initial.items():
            if name not in affordances:
                affordances[name] = group(name, "affordance", [])
                rows.append(affordances[name])
            affordances[name]["members"].append(
                {
                    "id": "yield_amount",
                    "type": "scalar",
                    "lifetime": "episode",
                    "expression": None,
                    "readable_by": ["engine", "agent"],
                    "writable_by": ["engine"],
                    "exposed_to": [],
                    "bounds": None,
                    "initial_value": value,
                }
            )

    _edit(pack / "groups.yaml", write_initial_values)
    level = pack / "levels" / LEVEL

    def deploy(doc: dict[str, Any]) -> None:
        doc["level"]["enabled_affordances"] = deployed

    _edit(level / "level.yaml", deploy)
    _edit(
        level / "arena.yaml",
        lambda doc: doc["arena"]["placement"].update(
            affordances={name: spec for name, spec in doc["arena"]["placement"]["affordances"].items() if name in deployed}
        ),
    )
    return pack


def _refusal(pack: Path) -> str:
    with pytest.raises(CompilationError) as refused:
        UniverseCompiler().compile(pack, use_cache=False)
    return str(refused.value)


def test_reset_writes_each_row_its_declared_value_on_a_level_that_deploys_a_subset(tmp_path: Path) -> None:
    initial = {"SLEEP": 1.0, "WORK": 22.5, "DOCTOR": -3.0, "COOK": 9.5}
    universe = UniverseCompiler().compile(_pack(tmp_path, initial, deployed=["SLEEP", "WORK", "DOCTOR"]), use_cache=False)
    worlds = ("a", "b", "c")
    env, advance = start_vector_action_episode(universe, level=LEVEL, worlds=worlds)
    slots = universe.level_summary(LEVEL).affordance_ids
    assert "COOK" in slots  # Declared and undeployed, with its own initial value.
    expected = torch.tensor([initial[name] for name in slots]).expand(len(worlds), -1)
    assert torch.equal(env.vfs_registry.get("yield_amount", reader="engine"), expected)

    # A write moves the rows; the next episode's reset restores each one's declared value.
    env.vfs_registry.set("yield_amount", torch.zeros(len(worlds), len(slots)), writer="engine")
    env.vfs_registry.reset_episode_scoped(env.vfs_randomness.instant(tick=0, device=env.device))
    assert torch.equal(env.vfs_registry.get("yield_amount", reader="engine"), expected)


def test_a_group_that_names_no_declared_affordance_refuses_naming_it(tmp_path: Path) -> None:
    initial = {"SLEEP": 1.0, "WORK": 22.5, "DOCTOR": -3.0, "COOK": 9.5, "BATH": 2.0}
    message = _refusal(_pack(tmp_path, initial, deployed=["SLEEP"]))
    assert "Affordance vocabulary mismatch" in message
    assert "BATH" in message and "groups.yaml" in message


def test_a_deployed_affordance_missing_the_column_refuses_naming_it(tmp_path: Path) -> None:
    initial = {"SLEEP": 1.0, "DOCTOR": -3.0, "COOK": 9.5}
    message = _refusal(_pack(tmp_path, initial, deployed=["SLEEP", "WORK"]))
    assert "Affordance 'WORK' must repeat the variable roster" in message
    assert "groups.yaml" in message
