"""Inside an affordance's own pipeline, a bare affordance-scope read is that affordance's row.

An affordance-scope variable is one value per affordance. An affordance's commands and its
``available_when`` read it by its bare id, as the row of the affordance being evaluated, one
value per world. Everywhere else a scalar read refuses, and the message says where the
variable can be read. A command cannot write it.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from tests.test_townlet.helpers.manual_episode import start_vector_action_episode, walk_to_affordances
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

WITNESS = Path(__file__).resolve().parents[4] / "configs" / "static_epistemic_access"
LEVEL = "L0_simple"
# Distinct per-affordance values, each exact in float32.
YIELDS = {"SLEEP": 0.25, "WORK": 0.125, "DOCTOR": 0.5, "COOK": 0.0625}
# Each affordance's command subtracts its own row from a meter it alone touches, so no
# clip hides the read.
METERS = {"SLEEP": "energy", "WORK": "money", "DOCTOR": "health", "COOK": "sustenance"}


def _edit(path: Path, edit: Any) -> None:
    payload = yaml.safe_load(path.read_text())
    edit(payload)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def _affordances(pack: Path, edit: Any) -> None:
    _edit(pack / "levels" / LEVEL / "affordances.yaml", lambda doc: edit({a["name"]: a for a in doc["affordances"]["affordances"]}))


def _pack(tmp_path: Path, yields: dict[str, float] = YIELDS, name: str = "pack") -> Path:
    pack = tmp_path / name
    shutil.copytree(WITNESS, pack, ignore=shutil.ignore_patterns(".compiled"))
    _edit(
        pack / "variables.yaml",
        lambda v: v["variables"]["declarations"].append(
            {
                "id": "yield_amount",
                "scope": "affordance",
                "type": "scalar",
                "lifetime": "episode",
                "expression": None,
                "semantic_type": "custom",
                "readable_by": ["engine", "agent"],
                "writable_by": ["engine"],
                "exposed_to": [],
                "bounds": None,
                "initial_value": dict(yields),
            }
        ),
    )

    def reads_own_row(affordances: dict[str, Any]) -> None:
        for name, meter in METERS.items():
            affordances[name]["interactions"]["on_start"] = [{"modify": meter, "value": f"{meter} - yield_amount"}]

    _affordances(pack, reads_own_row)
    return pack


def _compile(pack: Path) -> CompiledUniverse:
    return UniverseCompiler().compile(pack, use_cache=False)


def _refusal(pack: Path) -> str:
    with pytest.raises(CompilationError) as refused:
        _compile(pack)
    return str(refused.value)


def _interact_once(universe: CompiledUniverse) -> tuple[torch.Tensor, dict[str, int]]:
    """Each world walks to its own affordance and interacts once; returns the meters after."""
    destinations = tuple(METERS)
    env, step = start_vector_action_episode(universe, level=LEVEL, worlds=tuple(f"w{i}" for i in range(len(destinations))))
    walk_to_affordances(env, step, destinations)
    step(torch.full((len(destinations),), env.action_ids["INTERACT"], dtype=torch.long))
    return env.vfs_registry.agent_state().clone(), dict(env.vfs_registry.agent_state_columns)


def test_each_affordance_command_reads_its_own_row(tmp_path: Path) -> None:
    declared, meters = _interact_once(_compile(_pack(tmp_path)))
    zeroed, _ = _interact_once(_compile(_pack(tmp_path, dict.fromkeys(YIELDS, 0.0), name="zeroed")))
    # The two packs differ only in the rows' declared values (same seed, same placements),
    # so the difference in the meter each affordance writes is the row its command read:
    # its own, and no other.
    for world, (name, meter) in enumerate(METERS.items()):
        moved = zeroed[world, meters[meter]] - declared[world, meters[meter]]
        assert torch.isclose(moved, torch.tensor(YIELDS[name]), atol=1e-6), (name, float(moved))


def test_available_when_reads_its_own_row(tmp_path: Path) -> None:
    pack = _pack(tmp_path)

    def gate(affordances: dict[str, Any]) -> None:
        for affordance in affordances.values():
            affordance["available_when"] = "yield_amount > 0.2"

    _affordances(pack, gate)
    universe = _compile(pack)
    env, _ = start_vector_action_episode(universe, level=LEVEL, worlds=("a", "b"))
    for name, value in YIELDS.items():
        assert env._affordance_open_mask(name).tolist() == [value > 0.2] * 2, name


def test_the_own_row_read_survives_the_compiled_artifact(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    _affordances(pack, lambda affordances: affordances["SLEEP"].update(available_when="yield_amount > 0.2"))
    artifact = tmp_path / "universe.msgpack"
    _compile(pack).save_to_cache(artifact)
    loaded = CompiledUniverse.load_from_cache(artifact)
    gates = dict(loaded.get_level(LEVEL).legality_program.affordances)
    gate = gates["SLEEP"]
    assert gate is not False
    (read,) = gate.expression.reads
    assert read.name == "yield_amount" and read.own_row
    assert gate.expression.context.affordance_row
    assert gate.affordance_row == loaded.level_summary(LEVEL).affordance_id_to_index["SLEEP"]


def test_a_command_cannot_write_its_affordance_row(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    _affordances(pack, lambda a: a["SLEEP"]["interactions"]["on_start"].append({"modify": "yield_amount", "value": "0.9"}))
    message = _refusal(pack)
    assert "MODIFY target 'yield_amount' is affordance-scope state" in message
    assert "reads its own row but cannot write it" in message


def test_a_scalar_read_outside_an_affordance_pipeline_refuses_naming_where_it_reads(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    _edit(pack / "levels" / LEVEL / "drive.yaml", lambda d: d["drive"]["extrinsic"][0].update(value="yield_amount"))
    message = _refusal(pack)
    assert "declared scope 'affordance', which a drive term cannot read" in message
    assert "an affordance's own commands, available_when and requires read it as that affordance's row" in message
