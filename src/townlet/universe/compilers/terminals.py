"""Lower level terminal declarations and evaluate their world-local decisions."""

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from townlet.config.terminals_config import TerminalOutcome
from townlet.universe.ast_codec import encode_ast
from townlet.universe.parsed_pack import ParsedLevel
from townlet.vfs.namespace import TERMINAL_PREDICATE, Namespace, bind_reads
from townlet.vfs.registry import VariableRegistry
from townlet.vfs.schema import VariableScope
from townlet.world.expression.ast_nodes import ASTNode
from townlet.world.expression.checked import Expr
from townlet.world.expression.context import ExecutionContext
from townlet.world.expression.evaluator import BoundLiterals, Evaluator, FoldedEvaluator
from townlet.world.expression.frame import Frame


@dataclass(frozen=True)
class AuthoredTerminal:
    id: str
    outcome: TerminalOutcome
    predicate: ASTNode


@dataclass(frozen=True)
class TerminalDecision:
    winner: torch.Tensor
    fired_all: torch.Tensor


@dataclass(frozen=True)
class CompiledTerminals:
    entries: tuple[AuthoredTerminal, ...]

    def bind_literals(self, device: torch.device) -> BoundLiterals:
        """Every predicate's literals as tensors on ``device``, for ``apply``."""
        return BoundLiterals((entry.predicate for entry in self.entries), device=device)

    def apply(self, *, registry: VariableRegistry, active: torch.Tensor, literals: BoundLiterals) -> TerminalDecision:
        """Decide each world's winning terminal over the registry state.

        ``literals`` is ``bind_literals(device)``, made once by the caller.
        """
        winner = torch.full_like(active, -1, dtype=torch.int64)
        fired_all = torch.zeros((active.shape[0], len(self.entries)), dtype=torch.bool, device=active.device)
        if not self.entries:
            return TerminalDecision(winner, fired_all)
        values = {
            name: registry.get(name, reader="engine")
            for name, variable in registry.variables.items()
            if VariableScope(variable.scope) in TERMINAL_PREDICATE.variable_scopes
        }
        frame = Frame(active.shape[0], ())
        namespace = Namespace.of_registry(registry.variables.values(), item_profiles={})
        reads = bind_reads(frame, namespace.entries(TERMINAL_PREDICATE), values)
        evaluator = FoldedEvaluator(
            frame,
            ExecutionContext(
                frame,
                reads,
                active.device,
                None,
                None,
                None,
                None,
                None,
                substrate=None,
                variable_bounds=registry.variable_bounds,
                day_length=registry.day_length,
                interactions=None,
                collection_read=None,
            ),
            literals,
        )
        for index, entry in enumerate(self.entries):
            fired = active & _row_value(evaluator, entry.predicate, active, site=f"terminal {entry.id} predicate")
            fired_all[:, index] = fired
            winner = torch.where(fired & (winner < 0), index, winner)
        return TerminalDecision(winner, fired_all)

    def to_plain(self) -> list[dict[str, object]]:
        return [{"id": entry.id, "outcome": entry.outcome, "predicate": encode_ast(entry.predicate)} for entry in self.entries]


def _row_value(evaluator: Evaluator, ast: ASTNode, active: torch.Tensor, *, site: str) -> torch.Tensor:
    value = evaluator.settled_live(ast, site=site, live=active)
    if value.shape == active.shape:
        return value
    raise ValueError(f"Terminal expression returned {tuple(value.shape)}, expected one value per world")


def lower_terminals(level: ParsedLevel, checked: Mapping[str, Expr]) -> CompiledTerminals:
    entries: list[AuthoredTerminal] = []
    if level.terminals is not None:
        prefix = f"levels/{level.name}/"
        entries.extend(
            AuthoredTerminal(terminal.id, terminal.outcome, checked[f"{prefix}terminals:conditions[{index}].when"].ast)
            for index, terminal in enumerate(level.terminals.terminals.conditions)
        )
    return CompiledTerminals(tuple(entries))
