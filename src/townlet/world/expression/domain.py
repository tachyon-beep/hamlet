"""Lane-local expression domain violations and eager-selection semantics."""

from __future__ import annotations

from collections.abc import Iterable
from typing import NamedTuple

import torch

from townlet.world.expression.ast_nodes import ASTNode, BinaryOp, FunctionCall, OperatorType, PathAccess, UnaryOp, Variable, children


class ExpressionDomainError(ValueError):
    """A run-time domain violation in a site's live worlds."""

    def __init__(self, site: str, worlds: tuple[int, ...], *details: str) -> None:
        self.site = site
        self.worlds = worlds
        self.details = details
        super().__init__("\n".join((f"Expression at {site} is outside its domain in worlds {worlds}", *details)))


type IndexedRead = tuple[torch.Tensor, int, torch.Tensor | None]


class IndexTrace(NamedTuple):
    """A checked calculation or its use. Keep existing masks, never sample or synchronise to explain a successful read."""

    operation: str | FunctionCall | BinaryOp | UnaryOp
    children: tuple[IndexTrace, ...]
    mask: torch.Tensor | None = None
    selected: bool = True
    indexed_read: IndexedRead | None = None
    operands: tuple[Typed, ...] = ()


def _origin(node: ASTNode) -> str:
    origin = node.origin
    if origin is None:
        return ""
    column = ""
    if origin.column is not None:
        column = f":{origin.column}"
    return f" at {origin.location}{column} ({origin.pointer})"


def expression_source(node: ASTNode) -> str:
    """Describe the original expression, including when a caller combines its result."""
    location = _origin(node)
    if node.source_text is None:
        return location
    return f"{location} in {node.source_text!r}"


def _operands(trace: IndexTrace, row: tuple[int, ...], shape: tuple[int, ...]) -> str:
    """Inspect the exact tensors supplied to this operation, including samples. Never evaluate an AST twice."""
    values: list[str] = []
    pending = [trace]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        node = current.operation
        if isinstance(node, str):
            continue
        args = children(node)
        for index, operand in enumerate(current.operands):
            value = operand.value
            reading: object = value
            if isinstance(value, torch.Tensor):
                reading = value.expand(*shape, *value.shape[len(shape) :])[row].tolist()
            if current is trace:
                label = f"arg{index}"
                if isinstance(node, BinaryOp) and node.op == OperatorType.DIV:
                    label = ("numerator", "denominator")[index]
                values.append(f"{label}={reading}")
            name = args[index]
            if isinstance(name, Variable):
                values.append(f"{name.name}={reading}")
            elif isinstance(name, PathAccess):
                values.append(f"{'.'.join(name.segments)}={reading}")
            elif isinstance(name, FunctionCall):
                values.append(f"{name.function_name}={reading}")
            elif isinstance(name, (BinaryOp, UnaryOp)) and operand.trace is not None:
                pending.append(operand.trace)
    return ", ".join(values)


def index_details(trace: IndexTrace | None, *, site: str, row: tuple[int, ...], shape: tuple[int, ...], world: int) -> tuple[str, ...]:
    """Trace selected uses in one failed row. A candidate row or command may be remapped to its owning world."""
    if trace is None:
        return ()
    lane = f"world {world}"
    if len(row) > 1:
        lane += f" row {row[1:]}"
    details: list[str] = []
    visited: set[int] = set()
    pending = [(trace, site)]
    while pending:
        current, parent = pending.pop()
        if id(current) in visited:
            continue
        visited.add(id(current))
        if current.mask is not None and bool(current.mask.expand(shape)[row]) != current.selected:
            continue
        operation = current.operation
        if isinstance(operation, FunctionCall):
            label = operation.function_name
        elif isinstance(operation, (BinaryOp, UnaryOp)):
            label = operation.op.value
        else:
            label = operation
        stack = f"{parent} -> {label}"
        pending.extend((child, stack) for child in reversed(current.children))
        if current.indexed_read is None:
            # If a child failed, report its actual operands instead of the placeholder
            # it supplied to this operation. Selected traces skip unused branches.
            if (
                current.mask is not None
                and current.operands
                and not isinstance(operation, str)
                and not any(arg.poison is not None and bool(arg.poison.expand(shape)[row]) for arg in current.operands)
            ):
                details.append(
                    f"{lane} operation {label}{expression_source(operation)}. "
                    f"{_operands(current, row, shape)}. Expression stack {stack}"
                )
            continue
        indices, width, index_poison = current.indexed_read
        # A failed operand can supply a clamped placeholder. Keep tracing its
        # cause, but only report indices the author actually computed.
        if index_poison is not None and bool(index_poison.expand(shape)[row]):
            continue
        index = int(indices.expand(shape)[row])
        if 0 <= index < width:
            continue
        assert isinstance(operation, FunctionCall)
        details.append(f"{lane} index {index} into width {width}{_origin(operation)}. Expression stack {stack}")
    return tuple(details)


class Typed(NamedTuple):
    value: torch.Tensor | str
    kind: str
    rank: int
    poison: torch.Tensor | None
    trace: IndexTrace | None = None


class KernelResult(NamedTuple):
    """A kernel whose poison is not simply the union of its operands' poison."""

    value: torch.Tensor
    poison: torch.Tensor | None
    traces: tuple[IndexTrace, ...] = ()
    indexed_read: IndexedRead | None = None


def operand_traces(operands: Iterable[Typed]) -> tuple[IndexTrace, ...]:
    return tuple(arg.trace for arg in operands if arg.trace is not None)


def selected_traces(condition: Typed, yes: Typed, no: Typed | None) -> tuple[IndexTrace, ...]:
    """Describe the same choice as select_poison without reading a device value on the host."""
    traces = operand_traces((condition,))
    assert isinstance(condition.value, torch.Tensor)
    if yes.trace is not None:
        traces += (IndexTrace("then", (yes.trace,), condition.value),)
    if no is not None and no.trace is not None:
        traces += (IndexTrace("else", (no.trace,), condition.value, False),)
    return traces


def union_poison(masks: Iterable[torch.Tensor | None]) -> torch.Tensor | None:
    result = None
    for mask in masks:
        if mask is not None:
            if result is None:
                result = mask
            else:
                result = result | mask
    return result


def select_poison(condition: Typed, yes: torch.Tensor | None, no: torch.Tensor | None) -> torch.Tensor | None:
    if yes is None and no is None:
        return condition.poison
    assert isinstance(condition.value, torch.Tensor)
    if yes is None:
        assert no is not None
        selected = ~condition.value & no
    elif no is None:
        selected = condition.value & yes
    else:
        selected = torch.where(condition.value, yes, no)
    return union_poison((condition.poison, selected))


def nonfinite_rows(value: torch.Tensor, rank: int) -> torch.Tensor | None:
    """The rows of a computed float value holding an infinity or a NaN, or None for an exact type.

    Arithmetic that overflows (``1e30 * 1e30``), divides by zero, or cancels infinities is
    outside the domain on that row, like an invalid index: the row is marked, and raises only
    when the value is used in a live world.
    """
    if not value.is_floating_point():
        return None
    bad = ~value.isfinite()
    if rank:
        bad = bad.flatten(start_dim=bad.ndim - rank).any(dim=-1)
    return bad


def require_written_in_domain(value: torch.Tensor, overflow: torch.Tensor | None, written: torch.Tensor, *, site: str) -> None:
    """Raise when a composed write leaves a value outside the domain in a written row.

    A write that composes into current state (``current + value``, ``current * value``,
    ``min``/``max``) computes outside the checked expression, so it follows the operator
    rule here: a float result that is infinite or NaN, or an integer result beyond int64
    (``overflow``, from the checked integer kernel), is outside the domain. Only the rows
    the write commits count (``written``, already in the target's shape, as both writers
    build it); the error names the writing site and the worlds.
    """
    bad = written.bool().expand_as(value)
    if value.is_floating_point():
        bad = bad & ~value.isfinite()
    elif overflow is not None:
        bad = bad & overflow
    else:
        return
    worlds = bad.reshape(bad.shape[0], -1).any(dim=1).nonzero().flatten().tolist()
    if worlds:
        raise ExpressionDomainError(site, tuple(worlds))
