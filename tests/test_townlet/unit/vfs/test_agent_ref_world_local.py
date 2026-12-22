"""An agent_ref holds its own world's agent or null (S1).

Row w of every registry scope is world w's, and world w has one agent (agent w). An
`agent_ref` naming any other agent would be a cross-world read (`x.ref.bar.y` gathered
another world's row). So:

- every write is checked: an agent_ref in world w must be w or -1 (an engine defect
  otherwise), in every scope with registry storage, in the item arena, and on restore;
- the constructs that could only produce a cross-world reference are refused at compile:
  a constant initial value (it is every world's) and a constant write expression.

The same rule holds for `item_ref` (an item row belongs to one world).

Under S1 an agent_ref is therefore a nullable self-pointer, and `agent_id` is one. Neither is
a number, because the row it holds depends on the order of the worlds in the batch.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.command_pack import LEVEL as COMMAND_LEVEL
from tests.test_townlet.helpers.command_pack import compile_pack, member, write_command_pack
from tests.test_townlet.helpers.config_builder import append_rules
from tests.test_townlet.helpers.group_declarations import agent_members
from tests.test_townlet.helpers.manual_episode import start_named_action_episode
from tests.test_townlet.unit.vfs.test_vtc_action_writes import _action, _write
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError
from townlet.vfs.profiles import CompiledItemProfile
from townlet.vfs.registry import VariableRegistry
from townlet.vfs.schema import VariableDef, VariableScope
from townlet.vfs.vtc import VTCWriteRefusalError, VTCWriteTarget, compile_vtc_action_writes

WITNESS = Path(__file__).resolve().parents[4] / "configs" / "static_epistemic_access"
LEVEL = "L0_simple"


def _ref(var_id: str, scope: str, var_type: str = "agent_ref", lifetime: str = "episode") -> VariableDef:
    return VariableDef(
        computed=False,
        bounds=None,
        id=var_id,
        scope=scope,
        type=var_type,
        lifetime=lifetime,
        readable_by=["engine"],
        writable_by=["engine"],
        default=None,
    )


def _registry(*variables: VariableDef) -> VariableRegistry:
    return VariableRegistry(variables=list(variables), num_agents=3, num_affordances=2, items_per_world=0, device=torch.device("cpu"))


@pytest.mark.parametrize(
    ("scope", "good", "bad", "world"),
    [
        ("agent", [0, -1, 2], [0, 2, 2], 1),
        ("global", [-1, 1, 2], [-1, 1, 0], 2),
        ("affordance", [[0, -1], [1, 1], [-1, 2]], [[0, -1], [1, 0], [-1, 2]], 1),
    ],
)
def test_an_agent_ref_names_its_own_worlds_agent_or_null(scope: str, good: list, bad: list, world: int) -> None:
    registry = _registry(_ref("buddy", scope))
    registry.set("buddy", torch.tensor(good), writer="engine")
    assert registry.get("buddy", reader="engine").tolist() == good

    with pytest.raises(RuntimeError, match=rf"Engine defect: agent_ref 'buddy' in world {world} names agent"):
        registry.set_engine_value("buddy", torch.tensor(bad))
    assert registry.get("buddy", reader="engine").tolist() == good  # a refused write applies nothing


def test_a_restored_snapshot_with_a_cross_world_ref_is_refused_whole() -> None:
    source = _registry(_ref("buddy", "agent", lifetime="persistent"))
    state = source.persistent_state()
    state["buddy"] = torch.tensor([0, 0, 2])
    target = _registry(_ref("buddy", "agent", lifetime="persistent"))
    with pytest.raises(RuntimeError, match="agent_ref 'buddy' in world 1 names agent 0"):
        target.restore_persistent_state(state)
    assert target.get("buddy", reader="engine").tolist() == [-1, -1, -1]


def test_persistent_projection_keeps_world_local_references_and_item_slots():
    registry = VariableRegistry(
        variables=[_ref("buddy", "global", lifetime="persistent"), _ref("held", "affordance", "item_ref", "persistent")],
        num_agents=3,
        num_affordances=2,
        items_per_world=3,
        item_profiles={"tool": CompiledItemProfile("tool", [])},
        device=torch.device("cpu"),
    )
    snapshot = {"buddy": torch.tensor([0, -1, 2]), "held": torch.tensor([[2, -1], [-1, 3], [7, 8]])}
    projected = registry.project_persistent_rows(snapshot, producer_rows=(2, 0, 1))
    registry.restore_persistent_state(projected)
    assert registry.get("buddy", reader="engine").tolist() == [0, 1, -1]
    assert registry.get("held", reader="engine").tolist() == [[1, 2], [5, -1], [-1, 6]]
    assert snapshot["held"].tolist() == [[2, -1], [-1, 3], [7, 8]]


def test_an_item_profile_agent_ref_names_its_items_world() -> None:
    class _Var:
        name, type, initial_value = "owner", "agent_ref", None
        readable_by, writable_by, exposed_to = ("engine",), ("engine",), ()
        bounds = None

    class _Profile:
        variables = [_Var()]

    registry = VariableRegistry(
        variables=[], num_agents=2, items_per_world=2, item_profiles={"tool": _Profile()}, device=torch.device("cpu")
    )
    registry.register_item_instance(3, "tool")  # row 3 is world 1's second slot
    registry.write_item("tool", "owner", 1, 3, writer="engine")
    registry.write_item("tool", "owner", -1, 3, writer="engine")
    with pytest.raises(RuntimeError, match=r"agent_ref 'tool.owner' on item row 3 \(world 1\) names agent 0"):
        registry.write_item("tool", "owner", 0, 3, writer="engine")


# --- compile-time refusals --------------------------------------------------------------------


def _pack_with(tmp_path: Path, declaration: dict) -> Path:
    pack = tmp_path / "pack"
    shutil.copytree(WITNESS, pack, ignore=shutil.ignore_patterns(".compiled"))
    path = pack / "groups.yaml"
    payload = yaml.safe_load(path.read_text())
    agent_members(payload).append(declaration)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    return pack


@pytest.mark.parametrize("var_type", ["agent_ref", "item_ref"])
@pytest.mark.parametrize("initial", [0, 2])
def test_a_constant_reference_initial_value_is_refused_at_its_declaration(tmp_path: Path, var_type: str, initial: int) -> None:
    pack = _pack_with(
        tmp_path,
        {
            "id": "buddy",
            "type": var_type,
            "lifetime": "episode",
            "expression": None,
            "readable_by": ["engine"],
            "writable_by": ["engine"],
            "exposed_to": [],
            "bounds": None,
            "initial_value": initial,
        },
    )
    with pytest.raises(CompilationError) as refusal:
        UniverseCompiler().compile(pack, use_cache=False)
    message = str(refusal.value)
    assert f"{var_type} initial_value {initial} names one fixed batch row" in message
    assert re.search(r"groups\.yaml:\d+", message), message


@pytest.mark.parametrize("initial", [None, -1])
def test_a_null_reference_initial_value_compiles(tmp_path: Path, initial: int | None) -> None:
    pack = _pack_with(
        tmp_path,
        {
            "id": "buddy",
            "type": "agent_ref",
            "lifetime": "episode",
            "expression": None,
            "readable_by": ["engine"],
            "writable_by": ["engine"],
            "exposed_to": [],
            "bounds": None,
            "initial_value": initial,
        },
    )
    universe = UniverseCompiler().compile(pack, use_cache=False)
    env, _ = start_named_action_episode(universe, level=LEVEL, worlds=("first", "second", "third"))
    assert env.vfs_registry.get("buddy", reader="engine").tolist() == [-1, -1, -1]


_REF_TARGETS = {"buddy": VTCWriteTarget(VariableScope.AGENT, "agent_ref", (), bounds=None, expression=None)}


def _ref_write(expression: str):
    return _action(
        action_id=3,
        name="BIND",
        writes=[_write(variable_id="buddy", expression=expression, condition=None, composition="overwrite", clamp=None)],
    )


@pytest.mark.parametrize("expression", ["0", "2", "1 + 1", "max(1, 2)"])
def test_a_constant_agent_ref_write_is_refused_at_compile(expression: str) -> None:
    with pytest.raises(VTCWriteRefusalError, match="assigns the constant .* to agent_ref 'buddy'"):
        compile_vtc_action_writes([_ref_write(expression)], _REF_TARGETS)


def test_agent_id_and_null_are_the_agent_ref_writes() -> None:
    program = compile_vtc_action_writes([_ref_write("agent_id")], _REF_TARGETS)
    values = program.apply(
        variable_bounds={},
        day_length=None,
        actions=torch.tensor([3, 0, 3]),
        vfs_state={"buddy": torch.full((3,), -1)},
        active_mask=torch.ones(3, dtype=torch.bool),
        device=torch.device("cpu"),
        draws=None,
    ).values
    assert values["buddy"].tolist() == [0, -1, 2]
    compile_vtc_action_writes([_ref_write("-1")], _REF_TARGETS)


def _rule(target: str, expression: str) -> dict:
    write = {"variable_id": target, "expression": expression, "condition": None, "composition": "overwrite"}
    write.update(clamp=None, phase=None, priority=None, telemetry_label=None)
    return {"id": "r", "priority": None, "phase": "tick", "condition": None, "writes": [write]}


@pytest.mark.parametrize(
    ("expression", "needle"),
    [
        ("agent_id", "write a number of your own, such as 1"),
        ("who", "write a number of your own, such as 1"),
        ("-1.0 - agent_id", "numeric operands"),
        ("where(agent_id == 0, 1.0, 2.0)", "agent_ref"),
        ("where(agent_id < 1, 1.0, 2.0)", "numeric operands"),
        ("gather(one_hot(agent_id, 4), 0)", "agent_ref"),
    ],
)
def test_no_rule_can_turn_an_agent_into_a_number(tmp_path: Path, expression: str, needle: str) -> None:
    pack = write_command_pack(tmp_path, {}, members=[member("fuel"), member("who", -1, type="agent_ref")])
    path = pack / f"levels/{COMMAND_LEVEL}/rules.yaml"
    append_rules(pack, [_rule("fuel", expression)], path)
    with pytest.raises(CompilationError) as caught:
        compile_pack(pack)
    assert needle in str(caught.value) and "rules.yaml:" in str(caught.value)
