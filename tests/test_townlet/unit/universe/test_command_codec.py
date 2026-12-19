"""The cache retains every command operand and validates it against the declaration."""

from dataclasses import fields

import pytest

from townlet.effects.schema import CommandNode, CommandType
from townlet.universe.ast_codec import decode_commands, encode_commands
from townlet.universe.compilers.artifact import validate_stored_commands


def test_command_transport_includes_every_field_except_the_rebuilt_expression_trees():
    (wire,) = encode_commands([CommandNode(type=CommandType.IF)])
    assert set(wire) == {field.name for field in fields(CommandNode) if not field.name.endswith(("_ast", "_asts"))}


@pytest.mark.parametrize("slot", [None, 0, 1])
def test_an_insert_keeps_the_declared_owner_and_slot_inside_a_loop(slot):
    insert = CommandNode(type=CommandType.INSERT, collection="self.links", slot=slot)
    loop = CommandNode(type=CommandType.FOR_EACH, collection="Desk.inbox", body=(insert,))
    wire = encode_commands([loop])
    assert decode_commands(wire, field_name="actions") == (loop,)
    del wire[0]["body"][0]["slot"]
    with pytest.raises(ValueError, match=r"actions\[0\]\.body\[0\]\.slot"):
        decode_commands(wire, field_name="actions")


@pytest.mark.parametrize("replacement", [None, True, 0, 1.0])
def test_rebinding_a_fixed_slot_in_the_cache_is_refused_even_if_python_values_compare_equal(replacement):
    expected = (CommandNode(type=CommandType.INSERT, collection="self.links", slot=1),)
    wire = encode_commands(expected)
    wire[0]["slot"] = replacement
    with pytest.raises(ValueError, match="disagrees with its declaration"):
        commands = decode_commands(wire, field_name="items")
        validate_stored_commands({"program": commands}, {"program": expected}, field_name="items")


def test_the_spawn_body_cannot_change_its_attachment_anchor_in_transit():
    attach = CommandNode(type=CommandType.ATTACH, target="self")
    expected = (CommandNode(type=CommandType.SPAWN_ITEM, item_type="seed", position="self", quantity=2, body=(attach,)),)
    wire = encode_commands(expected)
    assert decode_commands(wire, field_name="items") == expected
    wire[0]["body"][0]["target"] = "target"
    altered = decode_commands(wire, field_name="items")
    with pytest.raises(ValueError, match="disagrees with its declaration"):
        validate_stored_commands({"program": altered}, {"program": expected}, field_name="items")
