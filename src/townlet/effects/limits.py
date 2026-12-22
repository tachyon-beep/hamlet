"""The execution limits a pack declares, resolved for the runtime.

The scheduler and the command executor read every bound from here. There is no engine
value to fall back on: a pack with a command program and no limits does not compile.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, fields

from townlet.effects.schema import CommandNode, CommandType

__all__ = ["DeclaredLimit", "ExecutionLimits", "cascade_ceiling"]

# An immediate hook runs inside the command that caused it, so cascade depth is bounded by
# Python's own stack of 1000 nested calls. The remainder is left to the caller of the step
# and to the innermost expression.
_CASCADE_CALLS = 800
_CALLS_PER_HOOK = 8
_CALLS_PER_BLOCK = 5


@dataclass(frozen=True)
class DeclaredLimit:
    """One authored bound and where the author wrote it."""

    name: str
    value: int
    declared_at: str

    def __str__(self) -> str:
        return f"`execution_limits.{self.name}` {self.value} declared at {self.declared_at}"


@dataclass(frozen=True)
class ExecutionLimits:
    """What one world's command programs may spend, in the declaration's own names."""

    max_work_per_world_tick: DeclaredLimit
    max_pending_per_world: DeclaredLimit
    max_delay_ticks: DeclaredLimit
    max_cascade_depth: DeclaredLimit

    def __iter__(self) -> Iterator[DeclaredLimit]:
        return (getattr(self, field.name) for field in fields(self))


def _cascade_nesting(commands: Sequence[CommandNode], blocks: int) -> int:
    """The most blocks around any command here that starts another hook at once, or -1 without one.

    A ``delay`` body carries the cascade's depth but runs from the dispatcher, off this stack.
    """
    deepest = -1
    for command in commands:
        if command.type in (CommandType.SPAWN_EFFECT, CommandType.INTERRUPT_EFFECT):
            deepest = max(deepest, blocks)
        nested = (command.then_commands, command.else_commands, command.body, command.default_commands, command.parallel_commands)
        for block in (*nested, *(body for _, body in command.cases)):
            deepest = max(deepest, _cascade_nesting(block, blocks + 1))
    return deepest


def cascade_ceiling(hooks: Iterable[Sequence[CommandNode]]) -> int | None:
    """The deepest cascade these effect hooks can reach on the Python stack (None: none starts another at once)."""
    nesting = max([-1, *(_cascade_nesting(commands, 0) for commands in hooks)])
    if nesting < 0:
        return None
    return _CASCADE_CALLS // (_CALLS_PER_HOOK + _CALLS_PER_BLOCK * nesting)
