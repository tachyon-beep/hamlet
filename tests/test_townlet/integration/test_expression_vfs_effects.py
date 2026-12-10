"""Integration tests for Expression → VFS → Effects flow.

Tests the expression evaluation pipeline:
  Expression String → Parse → Type Check → Evaluate → VFS → Effects
"""

import pytest
import torch

from tests.test_townlet.helpers.expression import expression_context
from tests.test_townlet.helpers.meter_registry import meter_registry
from townlet.effects.context import ExecutionContext as EffectsExecutionContext
from townlet.effects.executor import CommandExecutor
from townlet.effects.schema import CommandNode, CommandType
from townlet.vfs.registry import VariableRegistry
from townlet.vfs.schema import VariableDef, VariableScope
from townlet.world.expression.evaluator import Evaluator
from townlet.world.expression.frame import Frame
from townlet.world.expression.parser import ExpressionParser


@pytest.fixture
def expression_parser():
    """Expression parser instance."""
    return ExpressionParser()


@pytest.fixture
def vfs_registry():
    """VFS registry with test variables."""
    # Define variables list
    variables = [
        VariableDef(
            computed=False,
            bounds=None,
            id="computed_value",
            scope=VariableScope.AGENT,
            type="scalar",
            lifetime="episode",
            readable_by=["agent", "engine"],
            writable_by=["engine"],
            default=0.0,
        )
    ]

    # Create registry with variables
    registry = VariableRegistry(variables=variables, num_agents=2, device=torch.device("cpu"))

    return registry


class TestExpressionVFSEffectsFlow:
    """Test data flow through expression → VFS → Effects."""

    def test_expression_parses_and_evaluates(self, expression_parser):
        """Expression string parses to AST and evaluates."""
        # Parse expression
        expr_str = "0.5 + 0.3"
        ast = expression_parser.parse(expr_str)

        # Evaluate with context
        context = expression_context(Frame(1, ()), bars={}, vfs={}, temporal={}, device=torch.device("cpu"))
        evaluator = Evaluator(context.frame, context)
        result = evaluator.settled(ast)

        # Verify result
        assert isinstance(result, torch.Tensor)
        assert result.item() == pytest.approx(0.8)

    def test_expression_reads_from_bars(self, expression_parser):
        """Expression can read from bars dict."""
        # Parse expression referencing bar
        expr_str = "energy + 0.2"
        ast = expression_parser.parse(expr_str)

        # Setup context with bars
        bars = {"energy": torch.tensor([0.5, 0.6])}
        context = expression_context(Frame(2, ()), bars=bars, vfs={}, temporal={}, device=torch.device("cpu"))

        # Evaluate (context indexes into the batch for us)
        evaluator = Evaluator(context.frame, context)
        result = evaluator.settled(ast)

        # Verify: Returns full tensor [0.7, 0.8]
        assert result[0].item() == pytest.approx(0.7)
        assert result[1].item() == pytest.approx(0.8)

    def test_expression_reads_from_vfs(self, expression_parser, vfs_registry):
        """Expression can read from VFS registry."""
        # Set VFS value
        vfs_registry.set("computed_value", torch.tensor([1.0, 2.0]), writer="engine")

        # Parse expression referencing VFS
        expr_str = "computed_value * 2.0"
        ast = expression_parser.parse(expr_str)

        # Setup context with vfs dict
        vfs_dict = {"computed_value": torch.tensor([1.0, 2.0])}
        context = expression_context(Frame(2, ()), bars={}, vfs=vfs_dict, temporal={}, device=torch.device("cpu"))

        # Evaluate
        evaluator = Evaluator(context.frame, context)
        result = evaluator.settled(ast)

        # Verify: [1.0, 2.0] * 2.0 = [2.0, 4.0]
        assert result[0].item() == pytest.approx(2.0)
        assert result[1].item() == pytest.approx(4.0)

    def test_effects_execute_with_expressions(self, expression_parser):
        """Effects can execute commands with expression values."""
        # Setup execution context for effects system: the energy meter is registry state.
        meter_store, bars = meter_registry({"energy": torch.tensor([0.5, 0.6])})
        context = EffectsExecutionContext(vfs_registry=meter_store, self_index=None, target_index=0)

        # Create command executor
        executor = CommandExecutor()

        # Parse expression to get AST
        expr_str = "energy + 0.3"
        ast = expression_parser.parse(expr_str)

        # Create command with pre-compiled AST
        command = CommandNode(
            type=CommandType.MODIFY,
            path="energy",
            value_expr=expr_str,
            value_ast=ast,
        )

        # Execute command
        executor.execute(command, context)

        # Verify: energy[0] updated from 0.5 to 0.8
        assert bars["energy"][0].item() == pytest.approx(0.8)
