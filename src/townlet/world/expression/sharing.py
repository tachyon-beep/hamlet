"""Build and write down an expression whose calculations are shared between several uses.

An authored function's argument or local can be used many times. The expansion holds one node for
it, so the tree a reader would write out can be far larger than the nodes that exist. Everything
here costs the nodes.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, fields
from fractions import Fraction
from typing import Any

from townlet.world.expression.ast_nodes import (
    ASTNode,
    BinaryOp,
    Constant,
    FunctionCall,
    IfThenElse,
    OperatorType,
    PathAccess,
    UnaryOp,
    Variable,
    WindowBound,
    children,
    rewrite,
    walk_nodes,
)
from townlet.world.expression.functions import FUNCTION_SPECS, REQUIRES_RANDOM, SHAPE_AGENT_REDUCTION, number_literal
from townlet.world.expression.references import COLLECTION_OPERANDS

DEPTH_REASON = "The compiler follows an expression by recursion. Bracket a long sum or product into groups to make it shallower"
MAX_EXPANSION_NODES = 1 << 14
"""Distinct calculations one expression may hold after its calls expand."""

MAX_WRITTEN_NODES = 1 << 16
"""An expression up to this size is identified by its tree, however its nodes are shared."""


class ExpansionLimitError(ValueError):
    """An expansion would pass a limit. Raised before it is built."""


def _is_draw(node: ASTNode) -> bool:
    if not isinstance(node, FunctionCall):
        return False
    spec = FUNCTION_SPECS.get(node.function_name)
    return spec is not None and REQUIRES_RANDOM in spec.requires


def _structure(node: ASTNode, reference: Mapping[int, int]) -> tuple[Any, ...]:
    """What makes two nodes one calculation, with each operand named by ``reference``."""

    def part(value: Any) -> Any:
        if isinstance(value, ASTNode):
            return ("node", reference[id(value)])
        if isinstance(value, tuple):
            return tuple(map(part, value))
        return (type(value), repr(value))  # 1, 1.0 and true stay apart, as do 0.0 and -0.0.

    return (type(node), *(part(getattr(node, field.name)) for field in fields(node) if not field.metadata.get("runtime")))


class SharedNodes:
    """The nodes of one expansion. An equal calculation from the same source text is one node."""

    def __init__(self, *, max_depth: int) -> None:
        self.max_depth = max_depth
        self._held: list[ASTNode] = []
        self._reference: dict[int, int] = {}
        self._depths: dict[int, int] = {}
        self._drawing: set[int] = set()
        self._interned: dict[tuple[Any, ...], ASTNode] = {}

    def add(self, node: ASTNode) -> ASTNode:
        """Hold ``node``, whose operands are already held. A random draw is never merged with another."""
        if id(node) in self._reference:
            return node
        operands = children(node)
        depth = 1 + max((0, *(self._depths[id(operand)] for operand in operands)))
        if depth > self.max_depth:
            raise ExpansionLimitError(f"exceeds the AST depth limit of {self.max_depth} after its function calls expand. {DEPTH_REASON}")
        drawing = any((_is_draw(node), *(id(operand) in self._drawing for operand in operands)))
        if not drawing:
            # Equal text from another place keeps its own node, so a failure names the right line.
            key = (node.origin, node.source_text, _structure(node, self._reference))
            if key in self._interned:
                return self._interned[key]
        if len(self._held) >= MAX_EXPANSION_NODES:
            raise ExpansionLimitError(
                f"holds more than {MAX_EXPANSION_NODES} calculations after its function calls expand. "
                "A helper that calls another twice doubles its work"
            )
        if not drawing:
            self._interned[key] = node
        self._reference[id(node)] = len(self._held)
        self._held.append(node)
        self._depths[id(node)] = depth
        if drawing:
            self._drawing.add(id(node))
        return node

    def substitute(self, root: ASTNode, values: Mapping[str, ASTNode]) -> ASTNode:
        """``root`` with each name in ``values`` replaced by its held node, all at once."""
        done: dict[int, ASTNode] = {}

        def visit(node: ASTNode) -> ASTNode:
            if id(node) not in done:
                if isinstance(node, Variable) and node.name in values:
                    done[id(node)] = values[node.name]
                else:
                    done[id(node)] = self.add(_with_window_bounds(rewrite(node, visit)))
            return done[id(node)]

        return visit(root)


def _with_window_bounds(node: ASTNode) -> ASTNode:
    """A decimal bound that arrives through a parameter is as exact as one written in the call."""
    if not isinstance(node, FunctionCall) or node.function_name != "time_in_window" or len(node.arguments) != 3:
        return node
    operands = list(node.arguments)
    for index in (1, 2):
        value = number_literal(operands[index])
        if isinstance(value, float) and not isinstance(operands[index], WindowBound):
            operands[index] = WindowBound(value=value, exact=str(Fraction(repr(value))), origin=operands[index].origin)
    return rewrite(node, lambda operand: operand, arguments=tuple(operands)) if tuple(operands) != node.arguments else node


def bind_reuse(root: ASTNode) -> ASTNode:
    """Record on each shared calculation how many further uses it has, so that it runs once."""
    incoming = Counter(id(child) for node in walk_nodes((root,)) for child in children(node))
    done: dict[int, ASTNode] = {}

    def visit(node: ASTNode) -> ASTNode:
        if id(node) not in done:
            uses = 0
            if children(node) or isinstance(node, FunctionCall):
                uses = max(incoming[id(node)] - 1, 0)
            if uses == node.reuse_count:
                done[id(node)] = rewrite(node, visit)
            else:
                done[id(node)] = rewrite(node, visit, reuse_count=uses)
        return done[id(node)]

    return visit(root)


@dataclass(frozen=True)
class SharedForm:
    """Each distinct calculation once, operands before their users and the result last."""

    entries: tuple[ASTNode, ...]
    position: Mapping[int, int]
    """The entry that stands for each node, by node id."""


def shared_form(root: ASTNode) -> SharedForm | None:
    """How to write ``root`` down when its tree cannot: it shares a draw, or the tree is too large.

    None means the tree says everything. Two equal draw-free nodes are one entry, so the form does
    not depend on which of them the compiler happened to share.
    """
    ordered: list[ASTNode] = []
    pending: list[tuple[ASTNode, bool]] = [(root, False)]
    started: set[int] = set()
    while pending:
        node, ready = pending.pop()
        if ready:
            ordered.append(node)
        elif id(node) not in started:
            started.add(id(node))
            pending.append((node, True))
            pending.extend((child, False) for child in reversed(children(node)))
    incoming = Counter(id(child) for node in ordered for child in children(node))
    sizes: dict[int, int] = {}
    drawing: set[int] = set()
    for node in ordered:
        operands = children(node)
        sizes[id(node)] = 1 + sum(sizes[id(operand)] for operand in operands)
        if _is_draw(node) or any(id(operand) in drawing for operand in operands):
            drawing.add(id(node))
    if sizes[id(root)] <= MAX_WRITTEN_NODES and not any(incoming[key] > 1 for key in drawing):
        return None
    entries: list[ASTNode] = []
    position: dict[int, int] = {}
    known: dict[tuple[Any, ...], int] = {}
    for node in ordered:
        if id(node) not in drawing:
            key = _structure(node, position)
            if key in known:
                position[id(node)] = known[key]
                continue
            known[key] = len(entries)
        position[id(node)] = len(entries)
        entries.append(node)
    return SharedForm(tuple(entries), position)


_BINDING = {
    OperatorType.OR: 1,
    OperatorType.AND: 2,
    **dict.fromkeys(
        (OperatorType.EQ, OperatorType.NEQ, OperatorType.LT, OperatorType.LTE, OperatorType.GT, OperatorType.GTE),
        3,
    ),
    OperatorType.ADD: 4,
    OperatorType.SUB: 4,
    OperatorType.MUL: 5,
    OperatorType.DIV: 5,
    OperatorType.MOD: 5,
    OperatorType.POW: 6,
}
_UNARY, _PRIMARY = 7, 8


def written_out(root: ASTNode) -> str | None:
    """``root`` as an author would type it: single spaces and no needless brackets.

    None when no text can say it: it shares a draw, stores an int as a float, or is too large.
    """
    if shared_form(root) is not None:
        return None
    if any(isinstance(node, UnaryOp) and node.op == OperatorType.STORAGE_FLOAT32 for node in walk_nodes((root,))):
        return None

    def within(node: ASTNode, strength: int) -> str:
        text, own = spell(node)
        return text if own >= strength else f"({text})"

    def spell(node: ASTNode) -> tuple[str, int]:
        if isinstance(node, BinaryOp):
            own = _BINDING[node.op]
            right_first = node.op == OperatorType.POW
            left, right = within(node.left, own + right_first), within(node.right, own + (not right_first))
            return f"{left} {node.op.value} {right}", own
        if isinstance(node, UnaryOp):
            return f"{'not ' if node.op == OperatorType.NOT else '-'}{within(node.operand, _UNARY)}", _UNARY
        if isinstance(node, IfThenElse):
            condition, yes, no = (within(part, 0) for part in children(node))
            return f"if {condition} then {yes} else {no}", 0
        if isinstance(node, FunctionCall):
            return f"{node.function_name}({', '.join(operands(node))})", _PRIMARY
        if isinstance(node, PathAccess):
            return ".".join(node.segments), _PRIMARY
        if isinstance(node, Variable):
            return node.name, _PRIMARY
        assert isinstance(node, Constant)
        if isinstance(node.value, bool):
            return ("true" if node.value else "false"), _PRIMARY
        if isinstance(node.value, str):
            quoted = node.value.replace("\\", "\\\\").replace('"', '\\"')
            return f'"{quoted}"', _PRIMARY
        return repr(node.value), _PRIMARY if node.value >= 0 else _UNARY

    def operands(call: FunctionCall) -> list[str]:
        if call.function_name in COLLECTION_OPERANDS:
            return [str(argument.value) for argument in call.arguments if isinstance(argument, Constant)]
        texts = [within(argument, 0) for argument in call.arguments]
        spec = FUNCTION_SPECS.get(call.function_name)
        if spec is not None and spec.shape == SHAPE_AGENT_REDUCTION:
            texts = [texts[0], f"where: {texts[1]}", f"empty: {texts[2]}"]
        return texts

    return spell(root)[0]
