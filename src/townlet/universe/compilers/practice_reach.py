"""Prove that a practice transition can never happen, from the counts that its run can produce.

A proof covers every reading. The limits below hold for each decision that ``PracticeState.accept`` can ask
for, so a table may hold a reading that never comes and never lacks one that does. A condition is evaluated by
the rule evaluator that training uses. Whatever the check cannot decide, it treats as possible.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace

import torch

from townlet.curriculum.practice_program import PracticeProgram, record_values
from townlet.world.expression.ast_nodes import ASTNode, BinaryOp, OperatorType, UnaryOp, children, read_paths
from townlet.world.expression.checked import Expr
from townlet.world.expression.domain import ExpressionDomainError

MAX_READINGS = 1 << 20
"""The largest table the check builds. A condition that needs more is left undecided."""

WINDOW, BATCHES, SAMPLES = "window_count", "batches_at_stage", "samples_at_stage"
_LOGICAL = (OperatorType.AND, OperatorType.OR)


@dataclass(frozen=True)
class StageCounts:
    """The largest counts any decision at one stage can read. Each is at least 1, because a decision needs a sample."""

    stage: int
    batches: int
    samples: int
    window: int
    window_size: int
    worlds: int
    #: The window can hold samples from before the stage began.
    carried: bool

    def table(self, names: frozenset[str]) -> dict[str, torch.Tensor] | None:
        """Every joint reading of the counts in ``names``, one per row. None when there are too many."""
        limits = {WINDOW: self.window, BATCHES: self.batches, SAMPLES: self.samples}
        # The stage's own samples alone decide a window that started empty.
        follows = not self.carried and {WINDOW, SAMPLES} <= names
        axes = [name for name in limits if name in names and not (follows and name == WINDOW)]
        rows = math.prod(limits[name] for name in axes)
        if rows > MAX_READINGS:
            return None
        ranges = [torch.arange(1, limits[name] + 1, dtype=torch.int64, device="cpu") for name in axes]
        facts: dict[str, torch.Tensor] = {}
        if axes:
            facts.update((name, axis.reshape(-1)) for name, axis in zip(axes, torch.meshgrid(*ranges, indexing="ij"), strict=True))
        possible = torch.ones(rows, dtype=torch.bool, device="cpu")
        if BATCHES in facts:
            # No count in an admitted table passes MAX_READINGS, so more worlds than that change nothing.
            supplied = facts[BATCHES] * min(self.worlds, MAX_READINGS)
            if SAMPLES in facts:
                possible &= facts[SAMPLES] <= supplied
            if WINDOW in facts and not self.carried:
                possible &= facts[WINDOW] <= supplied
        if SAMPLES in facts:
            kept = facts[SAMPLES].clamp(max=self.window_size)
            if follows:
                facts[WINDOW] = kept
            elif WINDOW in facts:
                possible &= facts[WINDOW] >= kept
        facts["stage"] = torch.full((rows,), self.stage, dtype=torch.int64, device="cpu")
        return {name: value[possible] for name, value in facts.items()}


def changes_before(program: PracticeProgram, stage: int) -> int:
    """The fewest changes of stage that lead from the initial stage to ``stage``. Every stage can be reached."""
    distance = {program.initial_stage: 0}
    pending = [program.initial_stage]
    while stage not in distance:
        source = pending.pop(0)
        for transition in program.transitions:
            if transition.source == source and transition.target not in distance:
                distance[transition.target] = distance[source] + 1
                pending.append(transition.target)
    return distance[stage]


def stage_counts(program: PracticeProgram, stage: int, *, worlds: int, episodes: int) -> StageCounts | None:
    """What a decision at ``stage`` can read in a run of ``episodes``. None when no batch can practise the stage.

    Each batch adds at most one sample per world, and each change of stage takes at least one batch.
    """
    batches = episodes - changes_before(program, stage)
    if batches < 1:
        return None
    carried = not program.clear_on_change and any(transition.target == stage for transition in program.transitions)
    supplied = (episodes if carried else batches) * worlds
    return StageCounts(
        stage=stage,
        batches=batches,
        samples=batches * worlds,
        window=min(program.window_size, supplied),
        window_size=program.window_size,
        worlds=worlds,
        carried=carried,
    )


def never_holds(rule: Expr, counts: StageCounts) -> bool:
    """Whether ``rule`` is false for every reading at this stage, whatever ``window_sum`` is.

    False means only that this is not proved.
    """
    proved: dict[int, bool] = {}

    def visit(node: ASTNode) -> bool:
        if id(node) not in proved:
            proved[id(node)] = prove(node)
        return proved[id(node)]

    def prove(node: ASTNode) -> bool:
        if isinstance(node, BinaryOp) and node.op in _LOGICAL:
            sides = _sides(node)
            if node.op == OperatorType.OR:
                return all(visit(side) for side in sides)
            # One side can be impossible alone, where the counts of both together are too many to check.
            if any(visit(side) for side in sides):
                return True
        facts = counts.table(read_paths(node))
        return facts is not None and not bool(_possible(rule, node, facts)[0].any())

    return visit(rule.ast)


def _sides(node: BinaryOp) -> list[ASTNode]:
    """The operands of a chain of one logical operator, each once."""
    found: dict[int, ASTNode] = {}
    pending: list[ASTNode] = [node]
    seen: set[int] = set()
    while pending:
        part = pending.pop()
        if id(part) in seen:
            continue
        seen.add(id(part))
        if isinstance(part, BinaryOp) and part.op == node.op:
            pending.extend(children(part))
        else:
            found[id(part)] = part
    return list(found.values())


def _possible(rule: Expr, root: ASTNode, facts: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """For each row, whether ``root`` can be true and whether it can be false."""
    either = torch.ones_like(facts["stage"], dtype=torch.bool)
    done: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def visit(node: ASTNode) -> tuple[torch.Tensor, torch.Tensor]:
        if id(node) not in done:
            done[id(node)] = decide(node)
        return done[id(node)]

    def decide(node: ASTNode) -> tuple[torch.Tensor, torch.Tensor]:
        names = read_paths(node)
        if names <= facts.keys():
            part = replace(rule, ast=node, reads=frozenset(read for read in rule.reads if read.name in names))
            try:
                value = record_values(part, facts, live=None).expand_as(either)
            except ExpressionDomainError:
                return either, either  # At least one row has no value. Nothing is proved about any.
            return value, ~value
        if isinstance(node, UnaryOp) and node.op == OperatorType.NOT:
            true, false = visit(node.operand)
            return false, true
        if isinstance(node, BinaryOp) and node.op in _LOGICAL:
            (left_true, left_false), (right_true, right_false) = visit(node.left), visit(node.right)
            if node.op == OperatorType.AND:
                return left_true & right_true, left_false | right_false
            return left_true | right_true, left_false & right_false
        return either, either  # This part reads window_sum, which could be any number.

    return visit(root)
