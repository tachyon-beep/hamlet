"""The cache retains every command operand and validates it against the declaration."""

from dataclasses import fields

import pytest

from townlet.effects.schema import CommandNode, CommandType
from townlet.universe.ast_codec import decode_commands, encode_commands
from townlet.universe.compilers.artifact import validate_stored_commands


def test_command_transport_excludes_only_rebuilt_expression_trees_and_draw_addresses():
    wire, interrupt = encode_commands(
        [
            CommandNode(
                type=CommandType.IF,
                draw_sites={"condition": "derived"},
                parallel_reads=(("derived",),),
                delay_site="derived",
                sample_sources={"min": "derived"},
            ),
            CommandNode(type=CommandType.INTERRUPT_EFFECT, effect_id="work", target="self", which="oldest", if_absent="ignore"),
        ]
    )
    rebuilt = {"draw_sites", "parallel_reads", "delay_site", "sample_sources"}
    fields_on_wire = {f.name for f in fields(CommandNode) if not f.name.endswith(("_ast", "_asts")) and f.name not in rebuilt}
    assert set(interrupt) == fields_on_wire
    assert set(wire) == fields_on_wire - {"which", "if_absent"}
    with pytest.raises(ValueError, match="draw_sites"):
        decode_commands([{**wire, "draw_sites": {"condition": "untrusted"}}], field_name="actions")
    with pytest.raises(ValueError, match="parallel_reads"):
        decode_commands([{**wire, "parallel_reads": [["untrusted"]]}], field_name="actions")
    with pytest.raises(ValueError, match="delay_site"):
        decode_commands([{**wire, "delay_site": "untrusted"}], field_name="actions")
    with pytest.raises(ValueError, match="sample_sources"):
        decode_commands([{**wire, "sample_sources": {"min": "untrusted"}}], field_name="actions")
    with pytest.raises(ValueError, match="which"):
        decode_commands([{**wire, "which": "oldest"}], field_name="actions")


@pytest.mark.parametrize("name,other", [("which", "newest"), ("if_absent", "error")])
def test_interrupt_selection_survives_reload_and_cannot_be_rebound(name, other):
    expected = (CommandNode(type=CommandType.INTERRUPT_EFFECT, effect_id="work", target="self", which="all", if_absent="ignore"),)
    wire = encode_commands(expected)
    assert decode_commands(wire, field_name="items") == expected
    wire[0][name] = other
    with pytest.raises(ValueError, match="disagrees with its declaration"):
        altered = decode_commands(wire, field_name="items")
        validate_stored_commands({"program": altered}, {"program": expected}, field_name="items")
    del wire[0][name]
    with pytest.raises(ValueError, match=name):
        decode_commands(wire, field_name="items")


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
