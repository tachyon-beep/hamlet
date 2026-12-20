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


def _shown(expression: str, maximum: float) -> dict:
    return _declaration(
        "shown",
        "agent",
        readable_by=["agent", "engine"],
        expression=expression,
        semantic_type="custom",
        exposed_to=["agent"],
        normalization={"kind": "minmax", "min": 0.0, "max": maximum, "clip": True},
    )


@pytest.mark.parametrize(("code", "masked"), [(0, 0), (2, 9), (5, 9), (8, 9), (9, 9)])
@pytest.mark.parametrize(
    "expression",
    [
        "if obscured and any(code == 2, code == 5, code == 8) then 9 else code",
        "if obscured then gather(code_map, code) else code",
    ],
)
def test_masking_publishes_only_the_declared_report_after_reload(tmp_path: Path, expression: str, code: int, masked: int) -> None:
    declarations = [
        _integer("code", initial_value=code, writable_by=[]),
        _declaration("obscured", "agent", type="bool", initial_value=False),
        _shown(expression, 9.0),
    ]
    if "code_map" in expression:
        declarations.append(
            _declaration("code_map", "agent", type="vecNi", dims=10, initial_value=[0, 1, 9, 3, 4, 9, 6, 7, 9, 9], writable_by=[])
        )
    toggle = {**_action_write("obscured", "not obscured"), "composition": "overwrite"}
    pack = _pack(tmp_path, "reports", declarations=declarations, action_write=toggle)
    cache = tmp_path / "reports.msgpack"
    _compile(pack).save_to_cache(cache)
    env, step = start_vector_action_episode(CompiledUniverse.load_from_cache(cache), level=LEVEL, worlds=("left", "right"))
    registry = env.vfs_registry
    private = [decl["id"] for decl in declarations if not decl["exposed_to"]]
    for name in private:
        with pytest.raises(PermissionError, match=name):
            registry.get(name, reader="agent")
    advance, wait = env.action_ids["ADVANCE"], env.action_ids["WAIT"]
    for actions, expected in (([wait, advance], [code, masked]), ([advance, advance], [masked, code])):
        result = step(torch.tensor(actions))
        rows, lane, slots = _variable_rows(env, result.observations)
        assert set(private).isdisjoint(slots)
        assert registry.get("code", reader="engine").tolist() == [code, code]
        assert registry.get("shown", reader="agent").tolist() == expected
        assert rows[:, slots.index("shown"), lane].tolist() == pytest.approx([value / 9 for value in expected])


@pytest.mark.parametrize(("last_id", "alert"), [(8, False), (1_000_003, True)])
def test_a_sparse_three_category_alert_can_edit_one_vector(tmp_path: Path, last_id: int, alert: bool) -> None:
    pack = _pack(
        tmp_path,
        "alerts",
        declarations=[
            _integer("category", initial_value=1_000_003),
            _integer("amount", initial_value=100),
            _declaration("ids", "agent", type="vecNi", dims=3, initial_value=[2, 5, last_id], writable_by=[]),
            _declaration(
                "alert",
                "agent",
                type="bool",
                initial_value=False,
                expression="amount >= 100 and any(category == gather(ids, 0), category == gather(ids, 1), category == gather(ids, 2))",
            ),
        ],
    )
    env, step = start_named_action_episode(_compile(pack), level=LEVEL, worlds=("account",))
    step("WAIT")
    assert env.vfs_registry.get("alert", reader="engine").tolist() == [alert]


def _indexed_report(tmp_path: Path, receiver: str) -> Path:
    return _pack(
        tmp_path,
        "receiver",
        declarations=[
            _integer("code", initial_value=2),
            _declaration("obscured", "agent", type="bool", initial_value=False),
            _integer("report", expression="if obscured then 9 else code"),
            _shown("report", 8.0),
            _declaration("cells", "agent", type="vecNi", dims=9, initial_value=list(range(9))),
            _integer("chosen", expression=receiver),
        ],
        action_write={**_action_write("obscured", "true"), "composition": "overwrite"},
    )


def test_a_literal_index_outside_the_recipient_range_fails_at_the_declaration(tmp_path: Path) -> None:
    refusal = _refusal(_indexed_report(tmp_path, "gather(cells, 9)"))
    assert "groups.yaml:" in refusal
    assert "index 9 into width 9" in refusal


@pytest.mark.parametrize(
    "receiver",
    [
        "gather(cells, 4 + 5)",
        "gather(cells, if true then 9 else 2)",
        "gather(cells, if true then 9 else cursor)",
        "gather(cells, bad)",
        "gather(cells, where(false, cursor, bad))",
        "gather(scatter(cells, bad, 3), 0)",
        "if gather(one_hot(bad, 9), 0) > 0 then 1 else 0",
        "if true then gather(cells, 4 + 5) else 2",
    ],
)
def test_an_unconditional_constant_index_is_checked_at_its_use(tmp_path: Path, receiver: str) -> None:
    pack = _pack(
        tmp_path,
        "static",
        declarations=[
            _integer("cursor"),
            _declaration("cells", "agent", type="vecNi", dims=9, initial_value=list(range(9))),
            _integer("chosen"),
            _declaration("bad", "global", type="int", initial_value=0, expression="base + 1"),
            _declaration("base", "global", type="int", initial_value=0, expression="4 * 2"),
        ],
        rules=[_rule("read", "chosen", receiver)],
    )
    refusal = _refusal(pack)
    assert "rules.yaml:" in refusal and "EXPRESSION-INDEX-RANGE" in refusal
    assert "index 9 into width 9" in refusal


def test_a_named_constant_index_is_checked_in_the_profile_even_if_a_reader_guards_it(tmp_path: Path) -> None:
    pack = _pack(
        tmp_path,
        "profile",
        declarations=[
            _declaration("cells", "agent", type="vec2i", initial_value=[10, 20]),
            _integer("chosen", expression="gather(cells, bad)"),
            _declaration("bad", "global", type="int", initial_value=0, expression="2"),
            _integer("seen"),
        ],
        rules=[_rule("guarded", "seen", "where(bad < 2, chosen, 0)")],
    )
    refusal = _refusal(pack)
    assert "groups.yaml:" in refusal and "index 2 into width 2" in refusal


def test_only_an_unconditionally_selected_command_requires_a_valid_constant_index(tmp_path: Path) -> None:
    pack = _pack(
        tmp_path,
        "branches",
        declarations=[
            _declaration("cells", "agent", type="vec2i", initial_value=[10, 20]),
            _declaration("bad", "global", type="int", initial_value=0, expression="2"),
            _integer("chosen"),
        ],
        action_write=_action_write("chosen", "gather(cells, bad)", condition="bad < 2"),
    )
    body = [{"modify": "chosen", "value": "gather(cells, bad)"}]
    _commands(pack, [{"if": "bad < 2", "then": body, "else": [{"modify": "chosen", "value": "-1"}]}])
    env, step = start_named_action_episode(CompiledUniverse.from_dict(_compile(pack).to_dict()), level=LEVEL, worlds=("left",))
    step("ADVANCE")
    assert env.vfs_registry.get("chosen", reader="engine").tolist() == [-1]
    _commands(pack, [{"if": "bad == 2", "then": body, "else": []}])
    refusal = _refusal(pack)
    assert "actions.yaml:" in refusal and "index 2 into width 2" in refusal


def test_a_first_match_discards_later_switch_tests_with_bad_indices(tmp_path: Path) -> None:
    pack = _pack(
        tmp_path,
        "switch",
        declarations=[_declaration("cells", "agent", type="vec2i", initial_value=[10, 20]), _integer("chosen")],
    )
    cases = [
        {"when": "true", "do": [{"modify": "chosen", "value": "1"}]},
        {"when": "gather(cells, 1 + 1) == 10", "do": [{"modify": "chosen", "value": "2"}]},
    ]
    _commands(pack, [{"switch": "true", "cases": cases, "default": []}])
    env, step = start_named_action_episode(_compile(pack), level=LEVEL, worlds=("left",))
    step("ADVANCE")
    assert env.vfs_registry.get("chosen", reader="engine").tolist() == [1]


@pytest.mark.parametrize(
    "receiver",
    [
        "where(false, gather(cells, 4 + 5), 2)",
        "if cursor > 0 then gather(cells, 4 + 5) else 2",
        "masked_set(gather(cells, 4 + 5), 2, true)",
        "masked_add(2, gather(cells, 4 + 5), false)",
        "if false and gather(cells, 4 + 5) == 3 then 0 else 2",
        "if gather(cells, 4 + 5) == 3 or true then 2 else 0",
    ],
)
def test_a_guard_can_discard_an_undefined_constant_index(tmp_path: Path, receiver: str) -> None:
    pack = _pack(
        tmp_path,
        "guarded",
        declarations=[
            _integer("cursor"),
            _declaration("cells", "agent", type="vecNi", dims=9, initial_value=list(range(9))),
            _integer("chosen", expression=receiver),
            _integer("seen"),
        ],
        rules=[_rule("guarded", "seen", "gather(cells, 4 + 5)", condition="cursor > 0")],
    )
    env, step = start_named_action_episode(_compile(pack), level=LEVEL, worlds=("left",))
    step("WAIT")
    assert env.vfs_registry.get("chosen", reader="engine").tolist() == [2]


@pytest.mark.parametrize("bad_rule_gate", [True, False])
def test_a_false_predicate_can_mask_an_invalid_index_in_either_half_of_a_rule_condition(tmp_path: Path, bad_rule_gate: bool) -> None:
    predicate = "gather(cells, bad) == 10"
    rule = _rule("guarded", "seen", "1", condition=predicate if bad_rule_gate else "false")
    rule["writes"][0]["condition"] = "false" if bad_rule_gate else predicate
    pack = _pack(
        tmp_path,
        "multi",
        declarations=[
            _integer("seen"),
            _declaration("cells", "agent", type="vec2i", initial_value=[10, 20]),
            _declaration("bad", "global", type="int", initial_value=0, expression="2"),
        ],
        rules=[rule],
    )
    env, step = start_named_action_episode(_compile(pack), level=LEVEL, worlds=("left",))
    step("WAIT")
    assert env.vfs_registry.get("seen", reader="engine").tolist() == [0]


@pytest.mark.parametrize(
    ("receiver", "function"),
    [("gather(cells, report)", "gather"), ("gather(scatter(cells, report, 3), 0)", "scatter")],
)
def test_only_the_selected_bad_index_identifies_its_field_and_stack_after_reload(tmp_path: Path, receiver: str, function: str) -> None:
    expression = f"if code < 0 then gather(cells, code + 20) else {receiver}"
    pack = _indexed_report(tmp_path, expression)
    universe = _compile(pack)
    for compiled in (universe, CompiledUniverse.from_dict(universe.to_dict())):
        env, step = start_vector_action_episode(compiled, level=LEVEL, worlds=("left", "right"))
        with pytest.raises(ExpressionDomainError) as caught:
            step(torch.tensor([env.action_ids["WAIT"], env.action_ids["ADVANCE"]]))
        assert caught.value.worlds == (1,)
        assert caught.value.site == "profile chosen"
        message = str(caught.value)
        assert "groups.yaml:" in message and ".expression" in message
        assert "index 9 into width 9" in message and "index 22" not in message
        assert "stack" in message and function in message and "world 1" in message


@pytest.mark.parametrize(
    "receiver",
    [
        "gather(cells, gather(source, cursor))",
        "gather(scatter(cells, gather(source, cursor), 3), 0)",
        "gather(one_hot(gather(source, cursor), 9), 0)",
    ],
)
def test_an_invalid_index_reports_the_failed_read_without_its_placeholder(tmp_path: Path, receiver: str) -> None:
    pack = _pack(
        tmp_path,
        "nested",
        declarations=[
            _integer("cursor"),
            _declaration("source", "agent", type="vec2i", initial_value=[1, 30]),
            _declaration("cells", "agent", type="vecNi", dims=9, initial_value=list(range(9))),
            _declaration("chosen", "agent", expression=receiver),
        ],
        action_write=_action_write("cursor", "2"),
    )
    env, step = start_vector_action_episode(_compile(pack), level=LEVEL, worlds=("left", "right"))
    with pytest.raises(ExpressionDomainError) as caught:
        step(torch.tensor([env.action_ids["WAIT"], env.action_ids["ADVANCE"]]))
    assert caught.value.worlds == (1,)
    assert "world 1 index 2 into width 2" in str(caught.value)
    assert "index 30" not in str(caught.value)


def test_clipping_the_display_preserves_the_actual_value_for_a_guarded_receiver(tmp_path: Path) -> None:
    pack = _indexed_report(tmp_path, "if report >= 0 and report < 9 then gather(cells, report) else -1")
    env, step = start_vector_action_episode(_compile(pack), level=LEVEL, worlds=("left", "right"))
    result = step(torch.tensor([env.action_ids["WAIT"], env.action_ids["ADVANCE"]]))
    rows, lane, slots = _variable_rows(env, result.observations)
    assert rows[:, slots.index("shown"), lane].tolist() == [0.25, 1.0]
    assert env.vfs_registry.get("report", reader="engine").tolist() == [2, 9]
    assert env.vfs_registry.get("chosen", reader="engine").tolist() == [2, -1]


def test_index_in_a_reused_formula_reports_the_definition_and_consuming_rule(tmp_path: Path) -> None:
    pack = _pack(
        tmp_path,
        "reused",
        declarations=[
            _integer("cursor"),
            _declaration("cells", "agent", type="vec2i", initial_value=[7, 8]),
            _integer("picked", expression="gather(cells, cursor)"),
            _integer("seen"),
        ],
        action_write=_action_write("cursor", "2"),
        rules=[_rule("inspect", "seen", "where(cursor < 2, picked, 0) + picked")],
    )
    restored = CompiledUniverse.from_dict(_compile(pack).to_dict())
    env, step = start_vector_action_episode(restored, level=LEVEL, worlds=("left", "right"))
    with pytest.raises(ExpressionDomainError) as caught:
        step(torch.tensor([env.action_ids["WAIT"], env.action_ids["ADVANCE"]]))
    assert caught.value.site == "rule inspect expression"
    assert caught.value.worlds == (1,)
    (detail,) = caught.value.details
    assert "groups.yaml:" in detail and ".expression" in detail and "index 2 into width 2" in detail
    assert "rule inspect expression -> + -> gather" in detail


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
def test_command_index_checks_a_constant_only_when_selected(tmp_path: Path, kind: str, value: str, guarded: bool) -> None:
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
    if not guarded:
        refusal = _refusal(pack)
        assert "actions.yaml:" in refusal and "index 2 into width 2" in refusal
        return
    fresh = _compile(pack)
    for universe in (fresh, CompiledUniverse.from_dict(fresh.to_dict())):
        env, step = start_vector_action_episode(universe, level=LEVEL, worlds=("left", "right"))
        actions = torch.tensor([env.action_ids["ADVANCE"], env.action_ids["WAIT"]])
        step(actions)
        assert env.vfs_registry.get("chosen", reader="engine").tolist() == [-1, 0]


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
