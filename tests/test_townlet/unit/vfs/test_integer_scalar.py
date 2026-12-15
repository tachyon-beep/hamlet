"""A declared int is an exact per-world index through commands, transition writes and profile evaluation."""

from pathlib import Path

import pytest
import torch
from pydantic import ValidationError

from tests.test_townlet.helpers.manual_episode import start_named_action_episode, start_vector_action_episode
from tests.test_townlet.unit.vfs.test_spatial_expression_variables import _variable_rows
from tests.test_townlet.unit.vfs.test_wp12_write_shapes import (
    LEVEL,
    _action_write,
    _compile,
    _declaration,
    _edit_yaml,
    _pack,
    _refusal,
    _rule,
)
from townlet.effects.context import ExecutionContext
from townlet.universe.compiled import CompiledUniverse
from townlet.vfs.registry import VariableRegistry
from townlet.vfs.schema import VariableDef
from townlet.world.expression.domain import ExpressionDomainError

BIG = (1 << 60) + 1


def _integer(name, **fields):
    return _declaration(name, "agent", type="int", **{"initial_value": 0, **fields})


def _commands(pack, commands):
    def edit(payload):
        advance = next(action for action in payload["actions"]["custom_actions"] if action["name"] == "ADVANCE")
        advance["commands"] = commands

    _edit_yaml(pack / "actions.yaml", edit)


def test_compiled_int_is_a_world_local_gather_and_scatter_index_after_cache_reload(tmp_path: Path) -> None:
    declarations = [
        _integer("cursor", readable_by=["agent", "engine"]),
        _integer("following", expression="(cursor + 1) % 3"),
        _declaration("cells", "agent", type="vecNi", dims=3, initial_value=[BIG, BIG + 1, BIG + 2]),
        _integer("chosen", expression="gather(cells, cursor)"),
        _integer("written", initial_value=BIG),
        _integer("previous", expression="lag(written, 1)"),
        _declaration("counter", "global", type="int", initial_value=BIG),
        _declaration("successor", "global", type="int", initial_value=0, expression="counter + 1"),
        _declaration("total", "global", type="int", initial_value=0, expression="sum_over(written, where: true, empty: 0)"),
        _declaration(
            "visible_cursor",
            "agent",
            readable_by=["agent", "engine"],
            expression="cursor",
            exposed_to=["agent"],
            normalization={"kind": "minmax", "min": 0.0, "max": 2.0, "clip": True},
        ),
    ]
    pack = _pack(
        tmp_path,
        "indices",
        declarations=declarations,
        action_write={**_action_write("cursor", "following"), "composition": "overwrite"},
        rules=[_rule("count", "counter", "1")],
    )
    _commands(
        pack,
        [
            {"modify": "written", "value": "chosen + 10"},
            {"modify": "cells", "value": "scatter(cells, following, written)"},
        ],
    )
    fresh = _compile(pack)
    cache = tmp_path / "index.msgpack"
    fresh.save_to_cache(cache)
    for universe in (fresh, CompiledUniverse.load_from_cache(cache)):
        env, step = start_vector_action_episode(universe, level=LEVEL, worlds=("left", "right"))
        registry = env.vfs_registry

        def read(name):
            value = registry.get(name, reader="engine")
            assert value.dtype == torch.int64
            return value.tolist()

        assert read("chosen") == read("written") == read("counter") == [BIG, BIG]
        assert read("successor") == [BIG + 1, BIG + 1]
        assert "cursor" not in registry.agent_state_names
        advance, wait = env.action_ids["ADVANCE"], env.action_ids["WAIT"]
        result = step(torch.tensor([advance, wait]))
        assert read("cursor") == [1, 0]
        assert read("following") == [2, 1]
        assert read("chosen") == read("written") == [BIG + 10, BIG]
        assert read("cells") == [[BIG, BIG + 10, BIG + 2], [BIG, BIG + 1, BIG + 2]]
        assert read("counter") == [BIG + 1, BIG + 1]
        assert read("successor") == [BIG + 2, BIG + 2]
        assert read("previous") == [BIG, BIG]
        assert read("total") == [BIG + 10, BIG]
        rows, value_lane, slots = _variable_rows(env, result.observations)
        assert "cursor" not in slots
        assert rows[:, slots.index("visible_cursor"), value_lane].tolist() == [0.5, 0.0]
        step(torch.tensor([advance, advance]))
        assert read("cursor") == [2, 1]
        assert read("chosen") == [BIG + 20, BIG + 10]
        assert read("previous") == [BIG + 10, BIG]


@pytest.mark.parametrize("expression", ["gather(cells, cursor)", "gather(scatter(cells, cursor, 7), 0)"])
@pytest.mark.parametrize("guarded", [True, False])
def test_only_a_live_out_of_range_integer_index_fails(tmp_path: Path, expression: str, guarded: bool) -> None:
    if guarded:
        expression = f"if cursor < 2 then {expression} else -1"
    pack = _pack(
        tmp_path,
        "guard",
        declarations=[
            _integer("cursor"),
            _declaration("cells", "agent", type="vec2i", initial_value=[7, 0]),
            _integer("chosen", expression=expression),
        ],
        action_write=_action_write("cursor", "2"),
    )
    env, step = start_vector_action_episode(_compile(pack), level=LEVEL, worlds=("left", "right"))
    actions = torch.tensor([env.action_ids["ADVANCE"], env.action_ids["WAIT"]])
    if guarded:
        step(actions)
        assert env.vfs_registry.get("chosen", reader="engine").tolist() == [-1, 7]
    else:
        with pytest.raises(ExpressionDomainError) as caught:
            step(actions)
        assert caught.value.worlds == (0,)


def _write_pack(tmp_path, path, expression, *, clamp=None, initial=BIG):
    declarations = [_integer("counter", initial_value=initial)]
    if path == "action":
        write = {**_action_write("counter", expression), "clamp": clamp}
        return _pack(tmp_path, path, declarations=declarations, action_write=write)
    rule = _rule("count", "counter", expression)
    rule["writes"][0]["clamp"] = clamp
    return _pack(tmp_path, path, declarations=declarations, rules=[rule])


@pytest.mark.parametrize("path", ["action", "rule"])
def test_integer_writes_are_exact_and_check_overflow(tmp_path: Path, path: str) -> None:
    pack = _write_pack(tmp_path, path, "1", initial=(1 << 63) - 2)
    env, step = start_named_action_episode(_compile(pack), level=LEVEL, worlds=("one",))
    step("ADVANCE")
    assert env.vfs_registry.get("counter", reader="engine").tolist() == [(1 << 63) - 1]
    with pytest.raises(ExpressionDomainError):
        step("ADVANCE")


@pytest.mark.parametrize("path", ["action", "rule"])
def test_integral_write_clamp_keeps_low_bits(tmp_path: Path, path: str) -> None:
    start = 1 << 40
    pack = _write_pack(tmp_path, path, "3", initial=start, clamp=[0, start + 5])
    env, step = start_named_action_episode(_compile(pack), level=LEVEL, worlds=("one",))
    for expected in [start + 3, start + 5]:
        step("ADVANCE")
        assert env.vfs_registry.get("counter", reader="engine").tolist() == [expected]


@pytest.mark.parametrize("path", ["action", "rule"])
@pytest.mark.parametrize("expression", ["1.5", "1.0", "false", "counter / 1"])
def test_integer_writes_refuse_non_integer_expressions(tmp_path: Path, path: str, expression: str) -> None:
    message = _refusal(_write_pack(tmp_path, path, expression))
    assert "[VTC-WRITE-TYPE]" in message and "declared int" in message, message
    assert f"{path}s.yaml:" in message


@pytest.mark.parametrize("path", ["action", "rule"])
@pytest.mark.parametrize("clamp", [[0, 1.5], [0, (1 << 53) + 1], [False, 1]])
def test_integer_writes_reject_lossy_clamps(tmp_path: Path, path: str, clamp: list) -> None:
    message = _refusal(_write_pack(tmp_path, path, "1", clamp=clamp))
    assert "clamp" in message and f"{path}s.yaml:" in message, message


@pytest.mark.parametrize("path", ["command", "profile"])
@pytest.mark.parametrize("expression", ["1.0", "true"])
def test_command_and_computed_integer_types_are_strict(tmp_path: Path, path: str, expression: str) -> None:
    declaration = _integer("cursor", expression=expression if path == "profile" else None)
    pack = _pack(tmp_path, path, declarations=[declaration])
    if path == "command":
        _commands(pack, [{"modify": "cursor", "value": expression}])
    message = _refusal(pack)
    assert "cursor" in message and ("declared as int" in message or "expected int" in message), message


def _definition(**fields):
    return VariableDef.model_validate(
        {
            "id": "cursor",
            "scope": "agent",
            "type": "int",
            "lifetime": "persistent",
            "readable_by": ["engine"],
            "writable_by": ["engine"],
            "default": BIG,
            "bounds": None,
            "computed": False,
            **fields,
        }
    )


@pytest.mark.parametrize("fields", [{"default": False}, {"default": 2.0}, {"default": 1 << 63}, {"shape": [1]}, {"scope": "item"}])
def test_runtime_definition_cannot_bypass_the_integer_contract(fields):
    with pytest.raises(ValidationError, match="int64"):
        _definition(**fields)


@pytest.mark.parametrize("scope", ["agent", "global", "affordance"])
def test_stored_integer_state_survives_restore_without_rounding(scope):
    registry = VariableRegistry(variables=[_definition(scope=scope)], num_agents=2, num_affordances=2, device=torch.device("cpu"))
    initial = registry.get("cursor", reader="engine")
    assert initial.dtype == torch.int64 and (initial == BIG).all()
    snapshot = registry.persistent_state()
    registry.set("cursor", initial + 1, writer="engine")
    registry.restore_persistent_state(snapshot)
    assert torch.equal(registry.get("cursor", reader="engine"), initial)
    with pytest.raises(ValueError, match="dtype"):
        registry.set("cursor", initial.float(), writer="engine")
    if scope != "affordance":
        with pytest.raises(ValueError, match="dtype"):
            ExecutionContext(vfs_registry=registry, target_index=0).set_path("cursor", torch.tensor(1.5))
