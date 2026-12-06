"""Lower level terminal declarations and evaluate their world-local decisions."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar, Literal

import torch

from townlet.config.bars_v2_config import MeterConfig
from townlet.config.terminals_config import TerminalOutcome
from townlet.universe.ast_codec import encode_ast
from townlet.universe.raw_configs_v21 import CurriculumLevel
from townlet.vfs import vtc_kernels
from townlet.vfs.namespace import TERMINAL_PREDICATE
from townlet.vfs.registry import VariableRegistry
from townlet.vfs.schema import VariableScope
from townlet.world.expression.ast_nodes import ASTNode, FunctionCall, IndexAccess, read_paths
from townlet.world.expression.checked import Expr
from townlet.world.expression.context import ExecutionContext
from townlet.world.expression.evaluator import Evaluator
from townlet.world.expression.type_checker import TypeChecker, TypeCheckError


class _TerminalTypeChecker(TypeChecker):
    """Enforce the terminal subset without changing the shared expression language."""

    def check(self, node: ASTNode) -> str:
        if isinstance(node, IndexAccess):
            raise TypeCheckError("bracket indexing is not allowed in terminal expressions")
        kind = super().check(node)
        if kind.startswith(("vec", "tensor")):
            raise TypeCheckError(f"subexpressions of type {kind} are not allowed in terminal expressions")
        if isinstance(node, FunctionCall) and node.function_name in {"perlin_noise", "simplex_noise"}:
            # These implementations turn the seed into one Python integer for the whole call.
            if len(node.arguments) == 3 and read_paths(node.arguments[2]):
                raise TypeCheckError(f"{node.function_name} requires a world-independent seed in terminal expressions")
        return kind

    def _child_type(self, node: ASTNode) -> str:
        return self.check(node)


def check_terminal_expression(expr: Expr) -> None:
    """Check each node of an already bound expression, not just its result type."""
    _TerminalTypeChecker({symbol.spelling: symbol.type for symbol in expr.reads}).check(expr.ast)


@dataclass(frozen=True)
class LethalBound:
    meter: str
    operator: Literal["<=", ">="]
    threshold: float

    def fired(self, bars: Mapping[str, torch.Tensor], active: torch.Tensor, empty: torch.Tensor) -> torch.Tensor:
        return vtc_kernels.apply_terminal_condition(bars[self.meter], empty, active, self.threshold, self.operator == "<=")


@dataclass(frozen=True)
class LoweredTerminal:
    id: str
    bound: LethalBound

    origin = "lowered"
    outcome: ClassVar[TerminalOutcome] = "failure"


@dataclass(frozen=True)
class AuthoredTerminal:
    id: str
    outcome: TerminalOutcome
    predicate: ASTNode
    reward: ASTNode

    origin = "authored"


@dataclass(frozen=True)
class TerminalDecision:
    winner: torch.Tensor
    fired_all: torch.Tensor
    reward: torch.Tensor


@dataclass(frozen=True)
class CompiledTerminals:
    entries: tuple[LoweredTerminal | AuthoredTerminal, ...]

    def apply(self, *, bars: dict[str, torch.Tensor], registry: VariableRegistry, active: torch.Tensor) -> TerminalDecision:
        winner = torch.full_like(active, -1, dtype=torch.int64)
        reward = torch.zeros_like(active, dtype=torch.float32)
        fired_all = torch.zeros((active.shape[0], len(self.entries)), dtype=torch.bool, device=active.device)
        evaluator = None
        empty = torch.zeros_like(active)
        for index, entry in enumerate(self.entries):
            if isinstance(entry, LoweredTerminal):
                fired = entry.bound.fired(bars, active, empty)
            else:
                if evaluator is None:
                    values = {
                        name: registry.get(name, reader="engine")
                        for name, variable in registry.variables.items()
                        if VariableScope(variable.scope) in TERMINAL_PREDICATE.variable_scopes
                    }
                    evaluator = Evaluator(ExecutionContext(bars=bars, vfs=values, temporal={}, device=active.device))
                fired = active & _row_value(evaluator, entry.predicate, active)
            fired_all[:, index] = fired
            wins = fired & (winner < 0)
            if isinstance(entry, AuthoredTerminal):
                assert evaluator is not None
                value = _row_value(evaluator, entry.reward, active).to(dtype=torch.float32)
                reward = torch.where(wins, value, reward)
            winner = torch.where(wins, index, winner)
        return TerminalDecision(winner, fired_all, reward)

    def to_plain(self) -> list[dict[str, object]]:
        entries: list[dict[str, object]] = []
        for entry in self.entries:
            identity = {"id": entry.id, "outcome": entry.outcome, "origin": entry.origin}
            if isinstance(entry, LoweredTerminal):
                bound = entry.bound
                entries.append({**identity, "bound": [bound.meter, bound.operator, bound.threshold]})
            else:
                entries.append({**identity, "predicate": encode_ast(entry.predicate), "reward": encode_ast(entry.reward)})
        return entries


def _row_value(evaluator: Evaluator, ast: ASTNode, active: torch.Tensor) -> torch.Tensor:
    value = evaluator.evaluate(ast)
    if value.ndim == 0 or value.shape == active.shape:
        return value
    raise ValueError(f"Terminal expression returned {tuple(value.shape)}, expected one value per world")


def lower_lethal_bounds(meters: Sequence[MeterConfig]) -> Iterator[LoweredTerminal]:
    for meter in meters:
        if meter.bounds.lethal_min:
            yield LoweredTerminal(f"{meter.name}_lethal_min", LethalBound(meter.name, "<=", meter.bounds.min))
        if meter.bounds.lethal_max:
            yield LoweredTerminal(f"{meter.name}_lethal_max", LethalBound(meter.name, ">=", meter.bounds.max))


def lower_terminals(level: CurriculumLevel, checked: Mapping[str, Expr]) -> CompiledTerminals:
    entries: list[LoweredTerminal | AuthoredTerminal] = list(lower_lethal_bounds(level.bars.meters))
    if level.terminals is not None:
        assert level.drive.terminal_rewards is not None
        prefix = f"levels/{level.name}/"
        rewards = {
            reward.terminal: checked[f"{prefix}drive:terminal_rewards[{index}].value"].ast
            for index, reward in enumerate(level.drive.terminal_rewards)
        }
        entries.extend(
            AuthoredTerminal(
                terminal.id,
                terminal.outcome,
                checked[f"{prefix}terminals:conditions[{index}].when"].ast,
                rewards[terminal.id],
            )
            for index, terminal in enumerate(level.terminals.terminals.conditions)
        )
    return CompiledTerminals(tuple(entries))
