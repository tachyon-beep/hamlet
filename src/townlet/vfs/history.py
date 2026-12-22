"""History requirements of VFS profile expressions: which keys keep a ring, and how deep.

The temporal operators (``lag``, ``delta``, ``moving_average``, ``ema``,
``rate_of_change``, ``rising_edge``, ``falling_edge``) read the past of a named value.
Their runtime contract lives in ``townlet.world.expression.history``; this module is the
compile side: it refuses a temporal call the runtime could not serve, with a
``TypeCheckError`` that stage 6 locates at the variables declaration, and derives the
ring depth every history key needs, from the global and the agent profile alike.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

from townlet.world.expression.ast_nodes import (
    ASTNode,
    Constant,
    FunctionCall,
    Variable,
    children,
    walk_nodes,
)
from townlet.world.expression.functions import TEMPORAL_FUNCTIONS
from townlet.world.expression.history import history_key

if TYPE_CHECKING:
    from townlet.vfs.profiles import CompiledGlobalProfile

__all__ = ["TEMPORAL_FUNCTIONS", "collect_history_requirements", "expression_history", "same_instant_refs", "walk"]


def walk(node: ASTNode) -> Iterator[ASTNode]:
    """Every distinct node of a profile expression, the root first."""
    yield from walk_nodes((node,))


def same_instant_refs(node: ASTNode) -> set[str]:
    """The bare names an expression reads at the current instant: its dependency edges.

    A ``lag(x, n)`` read is the one exception: it reads ``x``'s ring, which the engine
    commits after every variable has evaluated, never ``x``'s in-evaluation value. So
    it is not an edge, and ``t: where(e, 0.0, lag(t, 1) + 1.0)`` is no cycle. Every other
    temporal operator also reads its argument's current value, so its read is an edge.
    """
    found: set[str] = set()
    pending = [node]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, Variable):
            found.add(current.name)  # Item state (``item.x``) is a path, never a profile variable.
        elif isinstance(current, FunctionCall) and current.function_name == "lag":
            pending.extend(current.arguments[1:])
        else:
            pending.extend(children(current))
    return found


def _ring_depth(call: FunctionCall) -> int:
    """How many committed instants a checked temporal call reads."""
    if call.function_name in {"lag", "rate_of_change", "moving_average"}:
        argument = call.arguments[1]
        assert isinstance(argument, Constant) and type(argument.value) is int
        return max(argument.value - 1, 1) if call.function_name == "moving_average" else argument.value
    return 1


def expression_history(node: ASTNode) -> dict[str, int]:
    """The ring depth each history key read by one checked expression needs.

    A temporal operator reads the past of a NAMED value: a variable (``vfs.<id>``, the
    clock ``vfs.tick``). A computed argument has no ring to
    read, so it refuses with the fix: declare the computation as its own variable.
    """
    requirements: dict[str, int] = {}
    for found in walk(node):
        if not isinstance(found, FunctionCall) or found.function_name not in TEMPORAL_FUNCTIONS:
            continue
        key = history_key(found.arguments[0])
        assert key is not None, "temporal call was not checked"
        requirements[key] = max(requirements.get(key, 0), _ring_depth(found))
    return requirements


def collect_history_requirements(
    global_profile: CompiledGlobalProfile | None,
    agent_profile: CompiledGlobalProfile | None,
) -> dict[str, int]:
    """Every history key either profile reads, with the deepest ring any read needs.

    Keys are one namespace across both profiles (a variable id is unique in the
    registry; a variable or the clock read by both profiles shares one ring), and every
    key's rows are worlds, ``[N]``: a global is per world (S1) and a world holds one agent.
    """
    requirements: dict[str, int] = {}
    for profile in (global_profile, agent_profile):
        if profile is None:
            continue
        for variable in profile.variables:
            if variable.ast is None:
                continue
            for key, depth in expression_history(variable.ast).items():
                requirements[key] = max(requirements.get(key, 0), depth)
    return dict(sorted(requirements.items()))
