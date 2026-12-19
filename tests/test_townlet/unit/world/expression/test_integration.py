"""Integration tests for expression system.

Tests the complete pipeline: Parse → Type Check → Evaluate
"""

import pytest
import torch

from tests.test_townlet.helpers.expression import expression_context
from townlet.world.expression import ExpressionParser
from townlet.world.expression.evaluator import Evaluator
from townlet.world.expression.frame import Frame
from townlet.world.expression.parser import BracketIndexError
from townlet.world.expression.type_checker import TypeChecker, TypeCheckError


def test_full_pipeline():
    """Test Parse → Type Check → Evaluate pipeline."""
    parser = ExpressionParser()

    # Parse
    ast = parser.parse("health + 10")
    assert ast is not None

    # Type Check (schema uses paths)
    schema = {"health": "float"}
    type_checker = TypeChecker(schema=schema)
    type_checker.check(ast)

    # Evaluate
    context = expression_context(Frame(1, ()), bars={"health": torch.tensor(50.0)}, vfs={}, temporal={})
    evaluator = Evaluator(context.frame, context)
    result = evaluator.settled(ast)
    assert torch.allclose(result, torch.tensor(60.0))


def test_pipeline_with_complex_expression():
    """Test pipeline with nested operations."""
    parser = ExpressionParser()

    ast = parser.parse("(energy * 2) + (health / 5)")
    schema = {"energy": "float", "health": "float"}
    type_checker = TypeChecker(schema=schema)
    type_checker.check(ast)

    context = expression_context(Frame(1, ()), bars={"energy": torch.tensor(25.0), "health": torch.tensor(100.0)}, vfs={}, temporal={})
    evaluator = Evaluator(context.frame, context)
    result = evaluator.settled(ast)

    assert torch.allclose(result, torch.tensor(70.0))  # (25*2) + (100/5) = 50 + 20


def test_pipeline_with_comparison():
    """Test pipeline with comparison operator."""
    parser = ExpressionParser()

    ast = parser.parse("health > 50")
    schema = {"health": "float"}
    type_checker = TypeChecker(schema=schema)
    type_checker.check(ast)

    context = expression_context(Frame(1, ()), bars={"health": torch.tensor(75.0)}, vfs={}, temporal={})
    evaluator = Evaluator(context.frame, context)
    result = evaluator.settled(ast)

    assert result.item() is True


def test_pipeline_with_logical_operators():
    """Test pipeline with logical operations."""
    parser = ExpressionParser()

    ast = parser.parse("energy > 20 and health < 100")
    schema = {"energy": "float", "health": "float"}
    type_checker = TypeChecker(schema=schema)
    type_checker.check(ast)

    context = expression_context(Frame(1, ()), bars={"energy": torch.tensor(30.0), "health": torch.tensor(50.0)}, vfs={}, temporal={})
    evaluator = Evaluator(context.frame, context)
    result = evaluator.settled(ast)

    assert result.item() is True


def test_pipeline_with_function_call():
    """A registered function is type-checked through the registry and then evaluated."""
    parser = ExpressionParser()

    ast = parser.parse("clamp(energy + 10, 0, 50)")
    schema = {"energy": "float"}
    assert TypeChecker(schema=schema).check(ast) == "float"

    context = expression_context(Frame(2, ()), bars={"energy": torch.tensor([45.0, 20.0])}, vfs={}, temporal={})
    result = Evaluator(context.frame, context).settled(ast)

    assert torch.allclose(result, torch.tensor([50.0, 30.0]))

    with pytest.raises(TypeCheckError, match="requires numeric args"):
        TypeChecker(schema={"flag": "bool"}).check(parser.parse("clamp(flag, 0, 1)"))


def test_pipeline_type_error_detection():
    """Test that type checker catches errors before evaluation."""
    parser = ExpressionParser()

    ast = parser.parse("unknown_var + 10")
    schema = {"health": "float"}  # unknown_var not in schema
    type_checker = TypeChecker(schema=schema)

    with pytest.raises(TypeCheckError, match="Variable 'unknown_var' not found in schema"):
        type_checker.check(ast)


def test_pipeline_with_unary_negation():
    """Test pipeline with unary negation."""
    parser = ExpressionParser()

    ast = parser.parse("-energy")
    schema = {"energy": "float"}
    type_checker = TypeChecker(schema=schema)
    type_checker.check(ast)

    context = expression_context(Frame(1, ()), bars={"energy": torch.tensor(25.0)}, vfs={}, temporal={})
    evaluator = Evaluator(context.frame, context)
    result = evaluator.settled(ast)

    assert torch.allclose(result, torch.tensor(-25.0))


def test_pipeline_with_logical_not():
    """Test pipeline with logical NOT."""
    parser = ExpressionParser()

    ast = parser.parse("not (health > 50)")
    schema = {"health": "float"}
    type_checker = TypeChecker(schema=schema)
    type_checker.check(ast)

    context = expression_context(Frame(1, ()), bars={"health": torch.tensor(30.0)}, vfs={}, temporal={})
    evaluator = Evaluator(context.frame, context)
    result = evaluator.settled(ast)

    assert result.item() is True


def test_pipeline_with_index_access():
    """A dynamic integer selects an element inside each world, including values above float precision."""
    parser = ExpressionParser()
    with pytest.raises(BracketIndexError, match="gather"):
        parser.parse("cells[cursor]")

    ast = parser.parse("gather(cells, cursor)")
    schema = {"cells": "vecNi", "cursor": "int"}
    assert TypeChecker(schema=schema).check(ast) == "int"
    values = {"cells": torch.tensor([[3, 2**53 + 1], [7, 11]]), "cursor": torch.tensor([1, 0])}
    context = expression_context(Frame(2, ()), bars={}, vfs=values, temporal={}, schema=schema)
    result = Evaluator(context.frame, context).settled(ast)
    assert result.dtype == torch.int64
    assert result.tolist() == [2**53 + 1, 7]


def test_pipeline_multiple_expressions():
    """Test pipeline with multiple different expression types."""
    parser = ExpressionParser()

    expressions = [
        ("5.0 + 3.0", {}, {}, 8.0, False),
        ("x * 2.0", {"x": 10.0}, {"x": "float"}, 20.0, False),
        ("a > b", {"a": 5.0, "b": 3.0}, {"a": "float", "b": "float"}, True, True),
        ("(a + b) / 2.0", {"a": 10.0, "b": 20.0}, {"a": "float", "b": "float"}, 15.0, False),
    ]

    for expr_str, bars, schema, expected, is_bool in expressions:
        ast = parser.parse(expr_str)
        type_checker = TypeChecker(schema=schema)
        type_checker.check(ast)

        context = expression_context(Frame(1, ()), bars={k: torch.tensor(v) for k, v in bars.items()}, vfs={}, temporal={})
        evaluator = Evaluator(context.frame, context)
        result = evaluator.settled(ast)

        if is_bool:
            assert result.item() is expected, f"Failed for expression: {expr_str}"
        else:
            assert torch.allclose(result, torch.tensor(expected)), f"Failed for expression: {expr_str}"
