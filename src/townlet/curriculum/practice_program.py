"""Compiled decisions about practice and training candidates.

Both programs are pure. They read numbers a training record already holds and answer
one question at a time. They keep no state, take no draws and never touch a world.

Numbers here are doubles, so a rule compares the same values the training record stores.
Functions documented as float32 in the expression reference keep that precision.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import torch

from townlet.universe.ast_codec import encode_ast
from townlet.world.expression.ast_nodes import BinaryOp, Constant, OperatorType
from townlet.world.expression.checked import Expr
from townlet.world.expression.context import ExecutionContext
from townlet.world.expression.domain import IndexTrace, Typed, nonfinite_rows, operand_traces, union_poison
from townlet.world.expression.evaluator import Evaluator, element_operands
from townlet.world.expression.frame import Frame
from townlet.world.expression.types import binary_type, element_rank


class _DoubleEvaluator(Evaluator):
    """Literals and quotients at the precision of the record they are compared with."""

    def visit_constant(self, node: Constant) -> Typed:
        if isinstance(node.value, float):
            value = torch.full((1,) * self.frame.lead, node.value, dtype=torch.float64, device=self.context.device)
            return Typed(value, "float", 0, None)
        return super().visit_constant(node)

    def visit_binary_op(self, node: BinaryOp) -> Typed:
        if node.op != OperatorType.DIV:
            return super().visit_binary_op(node)
        operands = self._evaluate(node.left), self._evaluate(node.right)
        kind = binary_type(node.op, operands[0].kind, operands[1].kind)
        rank = element_rank(kind, ())
        left, right = element_operands(*operands)
        value = left.double() / right.double()
        poison = union_poison((*(operand.poison for operand in operands), nonfinite_rows(value, rank)))
        trace = None
        if poison is not None:
            trace = IndexTrace(node, operand_traces(operands), poison, operands=operands)
        return Typed(value, kind, rank, poison, trace)


def record_values(rule: Expr, facts: Mapping[str, torch.Tensor], *, live: torch.Tensor | None) -> torch.Tensor:
    """Evaluate ``rule`` once per row of ``facts``. A row outside the rule's domain raises where ``live`` admits it."""
    first = next(iter(facts.values()))
    frame = Frame(first.shape[0], ())
    context = ExecutionContext(
        frame,
        {symbol.spelling: (symbol, facts[symbol.name]) for symbol in rule.reads},
        first.device,
        None,
        None,
        None,
        None,
        None,
        substrate=None,
        variable_bounds=None,
        interactions=None,
        day_length=None,
        collection_read=None,
    )
    return _DoubleEvaluator(frame, context).settled_live(rule.ast, site=f"{rule.origin.location} ({rule.origin.pointer})", live=live)


def _facts(**values: int | float) -> dict[str, torch.Tensor]:
    return {
        name: torch.tensor([value], dtype=torch.float64 if isinstance(value, float) else torch.int64, device="cpu")
        for name, value in values.items()
    }


def _count(value: int, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer, got {value!r}")
    return value


def _reading(value: float, name: str) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite float, got {value!r}")
    return value


@dataclass(frozen=True)
class PracticeSetting:
    """One world variable the plan controls, with its value in each stage."""

    variable: str
    type: str
    values: tuple[bool | int | float, ...]


@dataclass(frozen=True)
class PracticeTransition:
    source: int
    target: int
    order: int
    when: str
    location: str


@dataclass(frozen=True)
class PracticeProgram:
    stage_names: tuple[str, ...]
    initial_stage: int
    window_size: int
    clear_on_change: bool
    settings: tuple[PracticeSetting, ...]
    #: Ordered by source stage, then by authored order.
    transitions: tuple[PracticeTransition, ...]
    conditions: tuple[Expr, ...]
    """One per transition."""
    eligibility: tuple[tuple[bool, ...], ...]
    """``eligibility[active][collected]``."""
    priority_rule: Expr | None
    """None exactly when the learner's replay has no priorities."""
    kept_scales: tuple[tuple[bool | None, ...], ...] | None
    """``kept_scales[previous][active]``, None where no transition makes that change.
    The whole table is None exactly when the learner has no running reward scale."""

    def stage_index(self, name: str) -> int:
        if name not in self.stage_names:
            raise ValueError(f"Unknown practice stage {name!r}. Declared stages: {list(self.stage_names)}")
        return self.stage_names.index(name)

    def require_stage(self, stage: int) -> int:
        if type(stage) is not int or not 0 <= stage < len(self.stage_names):
            raise ValueError(f"Practice stage must be an integer in [0, {len(self.stage_names)}), got {stage!r}")
        return stage

    def next_stage(self, stage: int, *, window: Sequence[float], batches_at_stage: int, samples_at_stage: int) -> PracticeTransition | None:
        """The transition the evidence calls for, or None to stay.

        Call this only for a batch that added a sample. With no evidence in the window
        nothing changes, even where a condition would hold.
        """
        self.require_stage(stage)
        if len(window) > self.window_size:
            raise ValueError(f"The evidence window holds {len(window)} samples, more than its declared size {self.window_size}")
        if not window:
            return None
        facts = _facts(
            stage=stage,
            window_count=len(window),
            window_sum=math.fsum(_reading(value, "A window sample") for value in window),
            batches_at_stage=_count(batches_at_stage, "batches_at_stage"),
            samples_at_stage=_count(samples_at_stage, "samples_at_stage"),
        )
        for transition, condition in zip(self.transitions, self.conditions, strict=True):
            if transition.source == stage and bool(record_values(condition, facts, live=None).item()):
                return transition
        return None

    def eligible_stages(self, active_stage: int) -> tuple[bool, ...] | None:
        """Which collection stages may be sampled, or None when every one may."""
        row = self.eligibility[self.require_stage(active_stage)]
        return None if all(row) else row

    def remap_priorities(
        self, priority: torch.Tensor, collected_stage: torch.Tensor, *, max_priority: float, active_stage: int
    ) -> torch.Tensor:
        """Each example's priority after the change to ``active_stage``, in float64. Keeping ``priority`` changes no bit."""
        if self.priority_rule is None:
            raise ValueError("This plan declares no priority rule, because the learner's replay has no priorities")
        if priority.shape != collected_stage.shape:
            raise ValueError(f"Priorities {tuple(priority.shape)} and collection stages {tuple(collected_stage.shape)} differ in shape")
        self.require_stage(active_stage)
        current = priority.to(torch.float64).reshape(-1)
        if current.numel() == 0:
            return current.reshape(priority.shape)
        stages = collected_stage.to(torch.int64).reshape(-1)
        facts = {
            "priority": current,
            "max_priority": torch.full_like(current, _reading(max_priority, "max_priority")),
            "collected_stage": stages,
            "active_stage": torch.full_like(stages, active_stage),
        }
        return record_values(self.priority_rule, facts, live=None).to(torch.float64).clone().reshape(priority.shape)

    def keeps_reward_scale(self, previous_stage: int, active_stage: int) -> bool:
        """Whether the running reward scale survives this change of stage."""
        if self.kept_scales is None:
            raise ValueError("This plan declares no reward scale rule, because the learner has no running reward scale")
        kept = self.kept_scales[self.require_stage(previous_stage)][self.require_stage(active_stage)]
        if kept is None:
            raise ValueError(f"No transition leads from {self.stage_names[previous_stage]!r} to {self.stage_names[active_stage]!r}")
        return kept

    def to_plain(self) -> dict[str, object]:
        return {
            "stage_names": list(self.stage_names),
            "initial_stage": self.initial_stage,
            "window_size": self.window_size,
            "clear_on_change": self.clear_on_change,
            "settings": [{"variable": entry.variable, "type": entry.type, "values": list(entry.values)} for entry in self.settings],
            "transitions": [
                {"source": entry.source, "target": entry.target, "order": entry.order, "when": encode_ast(condition.ast)}
                for entry, condition in zip(self.transitions, self.conditions, strict=True)
            ],
            "eligibility": [list(row) for row in self.eligibility],
            "priority_rule": None if self.priority_rule is None else encode_ast(self.priority_rule.ast),
            "kept_scales": None if self.kept_scales is None else [list(row) for row in self.kept_scales],
        }


@dataclass(frozen=True)
class CandidateProgram:
    measure: str
    every: int
    compare_within: Literal["run", "stage"]
    min_samples: int
    rule: Expr

    def replaces(self, *, score: float, samples: int, stage: int, best_score: float, best_samples: int, best_stage: int) -> bool:
        """Whether a scored batch replaces the candidate already held. The first eligible score needs no comparison."""
        facts = _facts(
            score=_reading(score, "score"),
            samples=_count(samples, "samples"),
            stage=_count(stage, "stage"),
            best_score=_reading(best_score, "best_score"),
            best_samples=_count(best_samples, "best_samples"),
            best_stage=_count(best_stage, "best_stage"),
        )
        return bool(record_values(self.rule, facts, live=None).item())

    def to_plain(self) -> dict[str, object]:
        return {
            "measure": self.measure,
            "every": self.every,
            "compare_within": self.compare_within,
            "min_samples": self.min_samples,
            "rule": encode_ast(self.rule.ast),
        }
