"""Tests for command compiler with expression validation."""

import pytest

from tests.test_townlet._fixtures.command_namespace import command_compiler
from townlet.effects.schema import CommandNode, CommandType
from townlet.vfs.collections import CollectionSpec
from townlet.world.expression.type_checker import TypeCheckError


def test_compiler_modify_validates_path():
    """Compiler validates modify command path exists."""
    node = CommandNode(type=CommandType.MODIFY, path="energy", value_expr="5.0")

    schema = {"energy": "float"}
    compiler = command_compiler(schema)

    compiled = compiler.compile_command(node)
    assert compiled.path == "energy"


def test_compiler_modify_rejects_invalid_path():
    """Compiler rejects invalid path in modify command."""
    node = CommandNode(type=CommandType.MODIFY, path="invalid", value_expr="5.0")

    schema = {"energy": "float"}
    compiler = command_compiler(schema)

    with pytest.raises(TypeCheckError, match="invalid"):
        compiler.compile_command(node)


def test_compiler_modify_validates_expression():
    """Compiler type-checks value expression."""
    node = CommandNode(type=CommandType.MODIFY, path="energy", value_expr="energy + 0.05")

    schema = {"energy": "float"}
    compiler = command_compiler(schema)

    compiled = compiler.compile_command(node)
    assert compiled.value_expr is None


def test_compiler_modify_rejects_type_mismatch():
    """Compiler rejects type mismatch in modify command."""
    node = CommandNode(
        type=CommandType.MODIFY,
        path="energy",  # float
        value_expr="true",  # bool - type mismatch!
    )

    schema = {"energy": "float"}
    compiler = command_compiler(schema)

    with pytest.raises(TypeCheckError, match="Type mismatch"):
        compiler.compile_command(node)


def test_compiler_if_validates_bool_condition():
    """Compiler validates if condition is boolean."""
    node = CommandNode(
        type=CommandType.IF,
        condition_expr="energy < 0.2",  # Should be bool
        then_commands=[],
        else_commands=[],
    )

    schema = {"energy": "float"}
    compiler = command_compiler(schema)

    compiled = compiler.compile_command(node)
    assert compiled.condition_expr is None


def test_compiler_if_rejects_non_bool_condition():
    """Compiler rejects non-boolean if condition."""
    node = CommandNode(
        type=CommandType.IF,
        condition_expr="energy",  # float, not bool!
        then_commands=[],
        else_commands=[],
    )

    schema = {"energy": "float"}
    compiler = command_compiler(schema)

    with pytest.raises(TypeCheckError, match="bool"):
        compiler.compile_command(node)


def test_compiler_for_each_accepts_registered_collection_without_expr():
    """Compiler should accept enum-style for_each collection without collection_expr."""
    node = CommandNode(
        type=CommandType.FOR_EACH,
        collection="all_agents",
        body=[],
    )

    compiler = command_compiler({})
    compiled = compiler.compile_command(node)

    assert compiled.collection == "all_agents"
    assert compiled.collection_ast is None


def test_compiler_for_each_rejects_unknown_collection():
    """Compiler should reject unknown for_each collections early."""
    node = CommandNode(
        type=CommandType.FOR_EACH,
        collection="not_real",
        body=[],
    )

    compiler = command_compiler({})

    with pytest.raises(TypeCheckError, match="unknown collection 'not_real'"):
        compiler.compile_command(node)


def test_compiler_for_each_accepts_only_a_world_local_agent_expression():
    """An expression source needs no resolver, but it must read an agent_ref rather than a number."""
    node = CommandNode(
        type=CommandType.FOR_EACH,
        collection=None,
        collection_expr="held",
        body=[],
    )

    compiled = command_compiler({"held": "agent_ref"}).compile_command(node)

    assert compiled.collection is None
    assert compiled.collection_ast is not None

    for other in ("int", "float", "item_ref"):
        with pytest.raises(TypeCheckError, match="for_each 'held' is not provably an agent of this world"):
            command_compiler({"held": other}).compile_command(node)


def test_compiler_switch_happy_path():
    """Compiler type-checks switch equality cases."""
    node = CommandNode(
        type=CommandType.SWITCH,
        switch_expr="mode",
        cases=[("1", []), ("2", [])],
    )

    schema = {"mode": "int"}
    compiler = command_compiler(schema)

    compiled = compiler.compile_command(node)
    assert compiled.switch_ast is not None
    assert compiled.case_asts and len(compiled.case_asts) == 2


def test_compiler_switch_rejects_type_mismatch_case():
    """Compiler rejects switch case with mismatched type."""
    node = CommandNode(
        type=CommandType.SWITCH,
        switch_expr="mode",
        cases=[("true", [])],
    )

    schema = {"mode": "int"}
    compiler = command_compiler(schema)

    with pytest.raises(TypeCheckError, match="type mismatch"):
        compiler.compile_command(node)


@pytest.mark.parametrize("wrapper", ["plain", "switch", "parallel", "delay"])
@pytest.mark.parametrize("member", ["links", "missing"])
def test_nested_for_each_checks_the_outer_items_members_in_each_compound(wrapper: str, member: str) -> None:
    """Only the outer loop supplies the owner of the inner collection."""
    specs = (
        CollectionSpec("agent", "agent", "shelf", 2, ("binder",)),
        CollectionSpec("binder", "item", "links", 3, ("pass",)),
    )
    inner = CommandNode(
        type=CommandType.FOR_EACH,
        collection=f"item.{member}",
        body=[CommandNode(type=CommandType.MODIFY, path="item.charge", value_expr="item.charge + 1.0")],
    )
    nested = {
        "plain": inner,
        "switch": CommandNode(type=CommandType.SWITCH, switch_expr="mode", cases=[("1", [inner])]),
        "parallel": CommandNode(type=CommandType.PARALLEL, parallel_commands=[inner]),
        "delay": CommandNode(type=CommandType.DELAY, delay_ticks_expr="1", delay_commands=[inner]),
    }[wrapper]
    outer = CommandNode(type=CommandType.FOR_EACH, collection="shelf", body=[nested])
    compiler = command_compiler({"mode": "int", "item.charge": "float"}, collections=specs)
    if member == "missing":
        with pytest.raises(TypeCheckError, match="item.missing"):
            compiler.compile_command(outer)
        return

    compiled = compiler.compile_command(outer)
    child = compiled.body[0]
    if wrapper == "switch":
        child = child.case_asts[0][1][0]
    elif wrapper == "parallel":
        child = child.parallel_commands[0]
    elif wrapper == "delay":
        child = child.delay_commands[0]
    assert child.collection == "item.links"
    assert child.body[0].value_ast is not None


def test_compiler_delay_rejects_when_time_disabled():
    """delay commands are gated by time_enabled flag."""
    node = CommandNode(
        type=CommandType.DELAY,
        delay_ticks_expr="1",
        delay_commands=[CommandNode(type=CommandType.MODIFY, path="foo", value_expr="1")],
    )

    compiler = command_compiler({"foo": "float"}, time_enabled=False)

    with pytest.raises(TypeCheckError, match="time is disabled"):
        compiler.compile_command(node)


# --- SPAWN_ITEM validation tests ---


def test_compiler_spawn_item_validates_item_type_required():
    """Compiler requires item_type for SPAWN_ITEM."""
    node = CommandNode(
        type=CommandType.SPAWN_ITEM,
        item_type=None,  # Missing!
        position="random",
    )

    compiler = command_compiler({})

    with pytest.raises(TypeCheckError, match="item_type"):
        compiler.compile_command(node)


def test_compiler_spawn_item_accepts_simple_position():
    """Compiler accepts simple position values without validation."""
    node = CommandNode(
        type=CommandType.SPAWN_ITEM,
        item_type="health_potion",
        position="random",
        quantity=1,
    )

    compiler = command_compiler({})
    compiled = compiler.compile_command(node)

    assert compiled.item_type == "health_potion"
    assert compiled.position == "random"


def test_compiler_spawn_item_validates_position_expression():
    """Compiler parses and validates complex position expressions."""
    node = CommandNode(
        type=CommandType.SPAWN_ITEM,
        item_type="health_potion",
        position="coords",  # Not a simple value
        position_expr="cell + 1",
        quantity=1,
    )

    compiler = command_compiler({"cell": "int"})
    compiled = compiler.compile_command(node)

    assert compiled.item_type == "health_potion"
    assert compiled.position_ast is not None
