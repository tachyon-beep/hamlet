"""An affordance-scope variable declares one initial value per affordance, keyed by affordance name.

The mapping is pack scope; each level lowers it onto its own affordance slots. A key that
names no affordance the pack declares refuses, and so does a level that deploys an
affordance the mapping does not name. Reset writes each row its declared value; a row
the level neither deploys nor names is padding.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.compilers.vfs import UNDEPLOYED_AFFORDANCE_ROW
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
    _edit(
        pack / "variables.yaml",
        lambda v: v["variables"]["declarations"].append(
            {
                "id": "yield_amount",
                "scope": "affordance",
                "type": "scalar",
                "lifetime": "episode",
                "semantic_type": "custom",
                "readable_by": ["engine", "agent"],
                "writable_by": ["engine"],
                "exposed_to": [],
                "bounds": None,
                "initial_value": initial,
            }
        ),
    )
    level = pack / "levels" / LEVEL

    def deploy(doc: dict[str, Any]) -> None:
        doc["curriculum"]["enabled_affordances"] = deployed

    _edit(level / "curriculum.yaml", deploy)
    _edit(
        level / "arena.yaml",
        lambda doc: doc["arena"]["placement"].update(
            affordances={name: spec for name, spec in doc["arena"]["placement"]["affordances"].items() if name in deployed}
        ),
    )
    return pack


def _refusal(pack: Path) -> str:
    with pytest.raises(CompilationError) as refused:
        UniverseCompiler().compile(pack, primary_level=LEVEL, use_cache=False)
    return str(refused.value)


def test_reset_writes_each_row_its_declared_value_on_a_level_that_deploys_a_subset(tmp_path: Path) -> None:
    initial = {"SLEEP": 1.0, "WORK": 22.5, "DOCTOR": -3.0}
    universe = UniverseCompiler().compile(
        _pack(tmp_path, initial, deployed=["SLEEP", "WORK", "DOCTOR"]), primary_level=LEVEL, use_cache=False
    )
    worlds = ("a", "b", "c")
    env, advance = start_vector_action_episode(universe, level=LEVEL, worlds=worlds)
    slots = universe.metadata.affordance_ids
    assert "COOK" in slots  # declared by the level, deployed by nobody, named by no key
    expected = torch.tensor([initial.get(name, UNDEPLOYED_AFFORDANCE_ROW) for name in slots]).expand(len(worlds), -1)
    assert torch.equal(env.vfs_registry.get("yield_amount", reader="engine"), expected)

    # A write moves the rows; the next episode's reset restores each one's declared value.
    env.vfs_registry.set("yield_amount", torch.zeros(len(worlds), len(slots)), writer="engine")
    env.vfs_registry.reset_episode_scoped(env.vfs_randomness.instant(tick=0, device=env.device))
    assert torch.equal(env.vfs_registry.get("yield_amount", reader="engine"), expected)


def test_a_key_that_names_no_declared_affordance_refuses_naming_it(tmp_path: Path) -> None:
    message = _refusal(_pack(tmp_path, {"SLEEP": 1.0, "BATH": 2.0}, deployed=["SLEEP"]))
    assert "[VARIABLE-AFFORDANCE-INITIAL]" in message
    assert "Variable 'yield_amount' declares an initial value for ['BATH']" in message
    assert "variables.yaml" in message


def test_a_deployed_affordance_with_no_key_refuses_naming_it_and_the_level(tmp_path: Path) -> None:
    message = _refusal(_pack(tmp_path, {"SLEEP": 1.0}, deployed=["SLEEP", "WORK"]))
    assert "[VARIABLE-AFFORDANCE-INITIAL]" in message
    assert f"level '{LEVEL}' deploys ['WORK']" in message
