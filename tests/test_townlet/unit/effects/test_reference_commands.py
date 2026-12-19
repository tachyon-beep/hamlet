"""Authoring checks shared by object actions and ordinary command lists."""

import pytest
from pydantic import ValidationError

from townlet.config.effects_config import CommandConfig
from townlet.effects.compiler import CommandCompiler
from townlet.effects.parser import CommandParser
from townlet.vfs.collections import CollectionSpec
from townlet.vfs.namespace import INTERACTION_PIPELINE, ItemBinding, Namespace
from townlet.world.expression.type_checker import TypeCheckError


def _compile(*authored, bound=True):
    namespace = Namespace(variables=[], item_profiles={"signal": {}, "box": {}}).with_collections(
        collections=(CollectionSpec("worker", "agent", "queue", 3, ("signal",)), CollectionSpec("box", "item", "links", 2, ("signal",))),
        item_groups=("signal", "box"),
    )
    binding = INTERACTION_PIPELINE
    if bound:
        binding = binding.with_item(ItemBinding.of_profile("box"))
    parser = CommandParser()
    return CommandCompiler(namespace, context=binding, expressions={}, time_enabled=False).compile_commands(
        [parser.parse_command(CommandConfig.model_validate(cmd)) for cmd in authored]
    )


def test_rebinding_preserves_the_original_owner_for_edits():
    (loop,) = _compile(
        {
            "for_each": "queue",
            "do": [
                {"insert": "item", "into": "self.links", "slot": None},
                {"discard": "item", "from": "queue"},
                {"unplace": "item"},
                {"place": "item", "position": "self"},
            ],
        }
    )
    assert loop.collection == "queue"
    assert loop.collection_ast is None
    assert loop.body[0].collection == "self.links"
    assert loop.body[0].slot is None


@pytest.mark.parametrize(
    "command",
    [
        {"insert": "item", "into": "queue"},
        {"discard": "item", "from": None},
        {"insert": "item", "into": "queue", "slot": False},
        {"unplace": "item", "position": "self"},
        {"place": "item"},
    ],
)
def test_require_an_explicit_policy(command):
    with pytest.raises(ValidationError):
        CommandConfig.model_validate(command)


@pytest.mark.parametrize(
    "command,reason",
    [
        ({"insert": "item", "into": "missing", "slot": None}, "unknown collection"),
        ({"insert": "item", "into": "queue", "slot": None}, "box"),
        ({"for_each": "queue", "do": [{"insert": "item", "into": "queue", "slot": 3}]}, "slot"),
        ({"place": "item", "position": "bogus"}, "position"),
        ({"parallel": [{"unplace": "item"}, {"place": "item", "position": "target"}]}, "same targets"),
    ],
)
def test_invalid_mutations_rejected_before_execution(command, reason):
    with pytest.raises(TypeCheckError, match=reason):
        _compile(command)


def test_empty_binding_refuses_even_for_an_existing_collection():
    with pytest.raises(TypeCheckError, match="bound item"):
        _compile({"discard": "item", "from": "queue"}, bound=False)
