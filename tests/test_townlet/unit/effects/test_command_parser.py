"""Tests for command parser and AST."""

from townlet.config.effects_config import CommandConfig
from townlet.effects.parser import CommandParser
from townlet.effects.schema import CommandNode, CommandType


def test_command_node_modify():
    """CommandNode for modify command."""
    node = CommandNode(type=CommandType.MODIFY, path="energy", value_expr="energy + 0.05")

    assert node.type == CommandType.MODIFY
    assert node.path == "energy"
    assert node.value_expr == "energy + 0.05"


def test_command_node_spawn_effect():
    """CommandNode for spawn_effect command."""
    node = CommandNode(type=CommandType.SPAWN_EFFECT, effect_id="poisoned", target_expr="self", intensity=2.0)

    assert node.type == CommandType.SPAWN_EFFECT
    assert node.effect_id == "poisoned"
    assert node.target_expr == "self"
    assert node.intensity == 2.0


def test_command_node_if():
    """CommandNode for if command with nested then/else."""
    node = CommandNode(
        type=CommandType.IF,
        condition_expr="energy < 0.2",
        then_commands=[CommandNode(type=CommandType.MODIFY, path="is_crisis", value_expr="true")],
        else_commands=[CommandNode(type=CommandType.MODIFY, path="is_crisis", value_expr="false")],
    )

    assert node.type == CommandType.IF
    assert node.condition_expr == "energy < 0.2"
    assert len(node.then_commands) == 1
    assert len(node.else_commands) == 1


def test_parser_modify_command():
    """Parser converts modify CommandConfig to CommandNode."""
    config = CommandConfig(modify="energy", value="energy + 0.05")

    parser = CommandParser()
    node = parser.parse_command(config)

    assert node.type == CommandType.MODIFY
    assert node.path == "energy"
    assert node.value_expr == "energy + 0.05"


def test_parser_spawn_effect_command():
    """Parser converts spawn_effect CommandConfig to CommandNode."""
    config = CommandConfig(spawn_effect="poisoned", target="self", intensity=2.0)

    parser = CommandParser()
    node = parser.parse_command(config)

    assert node.type == CommandType.SPAWN_EFFECT
    assert node.effect_id == "poisoned"
    assert node.target == "self"
    assert node.target_expr == "self"
    assert node.intensity == 2.0


def test_parser_if_command():
    """Parser converts if CommandConfig to CommandNode with nesting."""

    config = CommandConfig.model_validate(
        {
            "if": "energy < 0.2",
            "then": [{"modify": "is_crisis", "value": "true"}],
            "else": [{"modify": "is_crisis", "value": "false"}],
        }
    )

    parser = CommandParser()
    node = parser.parse_command(config)

    assert node.type == CommandType.IF
    assert node.condition_expr == "energy < 0.2"
    assert len(node.then_commands) == 1
    assert node.then_commands[0].type == CommandType.MODIFY
    assert len(node.else_commands) == 1


def test_parser_spawn_item_command():
    """Parser converts spawn_item CommandConfig to CommandNode."""
    config = CommandConfig(spawn_item="health_potion", position="random", quantity=2, do=[])

    parser = CommandParser()
    node = parser.parse_command(config)

    assert node.type == CommandType.SPAWN_ITEM
    assert node.item_type == "health_potion"
    assert node.position == "random"
    assert node.position_expr == "random"
    assert node.quantity == 2
    assert node.initial_state is None


def test_parser_preserves_the_commands_for_each_spawned_item():
    config = CommandConfig.model_validate(
        {
            "spawn_item": "seed",
            "position": "target",
            "quantity": 2,
            "do": [{"insert": "item", "into": "shelf", "slot": None}, {"attach": "item", "to": "self"}],
        }
    )
    node = CommandParser().parse_command(config)
    assert node.type == CommandType.SPAWN_ITEM
    assert [child.type for child in node.body] == [CommandType.INSERT, CommandType.ATTACH]
    assert node.body[0].collection == "shelf"
    assert node.body[1].target == "self"


def test_parser_for_each_all_agents_is_a_resolver_collection():
    config = CommandConfig.model_validate({"for_each": "all_agents", "do": [{"modify": "health", "value": "health"}]})

    node = CommandParser().parse_command(config)

    assert node.collection == "all_agents"
    assert node.collection_expr is None


def test_parser_sample_command():
    """Parser converts sample CommandConfig to CommandNode."""
    config = CommandConfig(sample="uniform", params={"min": 0.0, "max": 1.0}, store_in="temp.roll")

    parser = CommandParser()
    node = parser.parse_command(config)

    assert node.type == CommandType.SAMPLE
    assert node.sample_distribution == "uniform"
    assert node.sample_params == {"min": 0.0, "max": 1.0}
    assert node.sample_store_path == "temp.roll"


def test_parser_for_each_command():
    """Parser converts for_each CommandConfig to CommandNode."""
    config = CommandConfig.model_validate(
        {
            "for_each": "nearby_items",  # Expression-based, not registered resolver
            "do": [{"modify": "item.durability", "value": "item.durability - 1"}],
        }
    )

    parser = CommandParser()
    node = parser.parse_command(config)

    assert node.type == CommandType.FOR_EACH
    assert node.collection_expr == "nearby_items"
    assert len(node.body) == 1
    assert node.body[0].type == CommandType.MODIFY


def test_parser_switch_command():
    """Parser converts switch CommandConfig to CommandNode."""
    config = CommandConfig(
        switch="energy",
        cases=[
            {"when": "energy < 0.2", "do": [CommandConfig(modify="state", value="'critical'")]},
            {"when": "energy < 0.5", "do": [CommandConfig(modify="state", value="'low'")]},
        ],
        default=[CommandConfig(modify="state", value="'normal'")],
    )

    parser = CommandParser()
    node = parser.parse_command(config)

    assert node.type == CommandType.SWITCH
    assert node.switch_expr == "energy"
    assert len(node.cases) == 2
    assert node.cases[0][0] == "energy < 0.2"  # when expression
    assert len(node.cases[0][1]) == 1  # do commands
    assert len(node.default_commands) == 1


def test_parser_parallel_command():
    """Parser converts parallel CommandConfig to CommandNode."""
    config = CommandConfig.model_validate(
        {
            "parallel": [
                {"modify": "energy", "value": "energy + 0.1"},
                {"modify": "mood", "value": "mood + 0.05"},
            ]
        }
    )

    parser = CommandParser()
    node = parser.parse_command(config)

    assert node.type == CommandType.PARALLEL
    assert len(node.parallel_commands) == 2
    assert node.parallel_commands[0].type == CommandType.MODIFY
    assert node.parallel_commands[1].type == CommandType.MODIFY


def test_parser_delay_command():
    """Parser converts delay CommandConfig to CommandNode."""
    config = CommandConfig.model_validate({"delay": "10", "do": [{"modify": "energy", "value": "energy + 0.5"}]})

    parser = CommandParser()
    node = parser.parse_command(config)

    assert node.type == CommandType.DELAY
    assert node.delay_ticks_expr == "10"
    assert len(node.delay_commands) == 1
    assert node.delay_commands[0].type == CommandType.MODIFY


def test_parser_invalid_command_raises():
    """CommandConfig validation rejects empty command."""
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="Exactly one command type required"):
        CommandConfig()


def test_parser_spawn_effect_numeric_target_stays_an_expression():
    """A numeric target is an expression for the compiler to judge (it refuses a constant row, S1)."""
    config = CommandConfig(spawn_effect="buff", target="5", intensity=1.0)

    parser = CommandParser()
    node = parser.parse_command(config)

    assert node.type == CommandType.SPAWN_EFFECT
    assert node.target is None
    assert node.target_expr == "5"


def test_parser_spawn_effect_expression_target():
    """Parser handles expression targets for spawn_effect."""
    config = CommandConfig(spawn_effect="buff", target="argmax(1, 0)", intensity=1.0)

    parser = CommandParser()
    node = parser.parse_command(config)

    assert node.type == CommandType.SPAWN_EFFECT
    assert node.target is None  # Expression - resolved at runtime
    assert node.target_expr == "argmax(1, 0)"


def test_parser_parse_commands_list():
    """Parser handles list of commands."""
    configs = [
        CommandConfig(modify="energy", value="energy + 0.1"),
        CommandConfig(modify="mood", value="mood + 0.05"),
    ]

    parser = CommandParser()
    nodes = parser.parse_commands(configs)

    assert len(nodes) == 2
    assert all(n.type == CommandType.MODIFY for n in nodes)


def test_switch_case_missing_when_refuses_at_the_dto():
    """A switch case is a typed {when, do} node: a case without 'when' never reaches the parser."""
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="when"):
        CommandConfig(
            switch="energy",
            cases=[{"do": [{"modify": "x", "value": "1"}]}],  # Missing 'when'
            default=[],
        )
