"""A declared int is an exact per-world index through commands, transition writes and profile evaluation."""

from pathlib import Path

import pytest
import torch
from pydantic import ValidationError

from tests.test_townlet.helpers.group_declarations import agent_members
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
            semantic_type="custom",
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


@pytest.mark.parametrize("kind", ["vec2i", "vecNi"])
@pytest.mark.parametrize("value", ["gather(cells, cursor)", "gather(scatter(cells, cursor, 7), 0)"])
@pytest.mark.parametrize("guarded", [True, False])
def test_command_index_remains_a_read_after_substitution(tmp_path: Path, kind: str, value: str, guarded: bool) -> None:
    dims = {"dims": 2} if kind == "vecNi" else {}
    declarations = [
        _declaration("cursor", "global", type="int", initial_value=0, expression="2"),
        _declaration("cells", "agent", type=kind, initial_value=[10, 20], **dims),
        _integer("chosen"),
    ]
    pack = _pack(tmp_path, "inline", declarations=declarations)
    if guarded:
        value = f"where(cursor < 2, {value}, -1)"
    _commands(pack, [{"modify": "chosen", "value": value}])
    fresh = _compile(pack)
    for universe in (fresh, CompiledUniverse.from_dict(fresh.to_dict())):
        env, step = start_vector_action_episode(universe, level=LEVEL, worlds=("left", "right"))
        actions = torch.tensor([env.action_ids["ADVANCE"], env.action_ids["WAIT"]])
        if guarded:
            step(actions)
            assert env.vfs_registry.get("chosen", reader="engine").tolist() == [-1, 0]
        else:
            with pytest.raises(ExpressionDomainError) as caught:
                step(actions)
            assert caught.value.worlds == (0,)


@pytest.mark.parametrize(
    ("source", "needle"),
    [
        ("is_null(where(true, cursor, owner))", "not provably an entity"),
        ("is_null(where(true, agent_id, owner))", "agent_id"),
        ("is_null(item.owner)", "item.owner"),
        ("is_null(owner", "does not parse"),
        ("cursor + 1", "declared as bool"),
        ("gather(cells, 2) == 0", "index 2 into width 2"),
    ],
)
def test_command_sources_are_checked_in_their_own_context_on_compile_and_load(tmp_path: Path, source: str, needle: str) -> None:
    declarations = [
        _integer("cursor"),
        _declaration("owner", "agent", type="agent_ref", initial_value=None),
        _declaration("cells", "agent", type="vec2i", initial_value=[10, 20]),
        _declaration("gate", "agent", type="bool", initial_value=False, expression="is_null(owner)"),
    ]
    pack = _pack(tmp_path, "sources", declarations=declarations)
    _commands(pack, [{"modify": "owner", "value": "where(gate, -1, owner)"}])
    payload = _compile(pack).to_dict()

    def replace_gate(document):
        gate = next(d for d in agent_members(document) if d["id"] == "gate")
        gate["expression"] = source

    _edit_yaml(pack / "groups.yaml", replace_gate)
    refusal = _refusal(pack)
    assert "groups.yaml:" in refusal and needle in refusal, refusal
    replace_gate(payload)
    with pytest.raises(ValueError) as caught:
        CompiledUniverse.from_dict(payload)
    assert needle in str(caught.value)


def test_cached_command_source_must_match_the_rechecked_profile(tmp_path: Path) -> None:
    declarations = [_integer("chosen"), _declaration("cursor", "global", type="int", expression="2", initial_value=0)]
    pack = _pack(tmp_path, "stale", declarations=declarations)
    _commands(pack, [{"modify": "chosen", "value": "cursor"}])
    payload = _compile(pack).to_dict()
    variables = payload["compiled_vfs_profiles"]["global_profile"]["variables"]
    next(v for v in variables if v["name"] == "cursor")["result_type"] = "float"
    with pytest.raises(ValueError, match="compiled_vfs_profiles"):
        CompiledUniverse.from_dict(payload)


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


def _vector_write_pack(tmp_path, path, clamp, initial):
    declarations = [
        _declaration("cells", "agent", type="vec2i", initial_value=initial),
        _integer("chosen", expression="gather(cells, 0)"),
    ]
    if path == "action":
        write = {**_action_write("cells", "0"), "clamp": clamp}
        return _pack(tmp_path, path, declarations=declarations, action_write=write)
    rule = _rule("clip", "cells", "0")
    rule["writes"][0]["clamp"] = clamp
    return _pack(tmp_path, path, declarations=declarations, rules=[rule])


@pytest.mark.parametrize("path", ["action", "rule"])
@pytest.mark.parametrize(
    "clamp",
    [
        [0, (1 << 53) + 1],
        [-(1 << 53) - 1, 0],
        [(1 << 63) - 1, (1 << 63) - 1],
        [0, 1 << 1024],
        [-(1 << 1024), 0],
    ],
)
def test_integer_clamp_endpoints_must_survive_binary64_conversion(tmp_path: Path, path: str, clamp: list[int]) -> None:
    refusal = _refusal(_vector_write_pack(tmp_path, path, clamp, [1, -1]))
    assert f"{path}s.yaml:" in refusal and "clamp" in refusal and "binary64" in refusal, refusal


@pytest.mark.parametrize("path", ["action", "rule"])
def test_exact_large_integer_clamps_keep_their_float_identity_and_values(tmp_path: Path, path: str) -> None:
    low, high = -(1 << 63), (1 << 53) + 2
    initial = [BIG, low]
    integer = _compile(_vector_write_pack(tmp_path / "integer", path, [low, high], initial))
    decimal = _compile(_vector_write_pack(tmp_path / "decimal", path, [float(low), float(high)], initial))
    assert integer.get_level(LEVEL).transition_graph_hash == decimal.get_level(LEVEL).transition_graph_hash
    assert integer.get_level(LEVEL).vfs_hash == decimal.get_level(LEVEL).vfs_hash
    env, step = start_named_action_episode(CompiledUniverse.from_dict(integer.to_dict()), level=LEVEL, worlds=("left", "right"))
    step("ADVANCE")
    assert env.vfs_registry.get("cells", reader="engine").tolist() == [[high, low], [high, low]]


@pytest.mark.parametrize("path", ["action", "rule"])
@pytest.mark.parametrize("clamp", [[1e22, 1e23], [-1e23, -1e22]])
def test_vector_write_clamps_must_admit_an_int64_result(tmp_path, path, clamp):
    refusal = _refusal(_vector_write_pack(tmp_path, path, clamp, [1, -1]))
    assert f"{path}s.yaml:" in refusal and "clamp" in refusal and "int64" in refusal, refusal


@pytest.mark.parametrize("path", ["action", "rule"])
@pytest.mark.parametrize(
    ("clamp", "initial", "expected"),
    [
        ([0.5, 1 << 51], [(1 << 50) + 1, -2], [(1 << 50) + 1, 0]),
        ([-(1 << 62), -3.75], [-BIG, 1], [-BIG, -3]),
        ([3.75, 5.5], [-BIG, BIG], [3, 5]),
        ([-1e22, 1e22], [BIG, -BIG], [BIG, -BIG]),
    ],
)
def test_vector_write_clamps_preserve_integer_elements_and_truncate_clipped_bounds(tmp_path, path, clamp, initial, expected):
    pack = _vector_write_pack(tmp_path, path, clamp, initial)
    universe = CompiledUniverse.from_dict(_compile(pack).to_dict())
    env, step = start_named_action_episode(universe, level=LEVEL, worlds=("left", "right"))
    step("ADVANCE")
    assert env.vfs_registry.get("cells", reader="engine").tolist() == [expected, expected]
    assert env.vfs_registry.get("chosen", reader="engine").tolist() == [expected[0], expected[0]]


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


@pytest.mark.parametrize("path", ["action", "rule"])
@pytest.mark.parametrize("clamp", [[0, float("nan")], [0, float("inf")], [float("-inf"), 0]])
def test_nonfinite_write_clamps_fail_at_the_authored_field(tmp_path: Path, path: str, clamp: list) -> None:
    message = _refusal(_write_pack(tmp_path, path, "1", clamp=clamp))
    assert "clamp" in message and "finite" in message and f"{path}s.yaml:" in message, message
    assert "JSON" not in message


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
