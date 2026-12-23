"""Effect system schema and AST node types."""

from __future__ import annotations

import enum
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from townlet.config.effects_config import EffectScope

__all__ = [
    "CommandType",
    "CommandNode",
    "EffectScope",
]


class CommandType(enum.Enum):
    """Type of command in effect pipeline."""

    MODIFY = "modify"
    LET = "let"
    SPAWN_EFFECT = "spawn_effect"
    INTERRUPT_EFFECT = "interrupt_effect"
    SPAWN_ITEM = "spawn_item"
    REMOVE_ITEM = "remove_item"
    INSERT = "insert"
    DISCARD = "discard"
    ATTACH = "attach"
    UNPLACE = "unplace"
    PLACE = "place"
    SAMPLE = "sample"
    IF = "if"
    FOR_EACH = "for_each"
    SWITCH = "switch"
    PARALLEL = "parallel"
    DELAY = "delay"


OBJECT_WRITES = frozenset(
    {CommandType.INSERT, CommandType.DISCARD, CommandType.ATTACH, CommandType.UNPLACE, CommandType.PLACE, CommandType.REMOVE_ITEM}
)


@dataclass(frozen=True)
class CommandNode:
    """AST node for a single command.

    Compiled representation with pre-compiled expression ASTs for runtime performance.
    """

    type: CommandType

    # modify and let command fields
    path: str | None = None  # modify: the target path (e.g., "energy"); let: the name it binds
    value_expr: str | None = None  # Expression string (for debugging/serialization)
    value_ast: Any | None = None  # ✅ Pre-compiled AST (from Phase 1 expression language)

    # Effect lifecycle commands select an effect and a subject.
    effect_id: str | None = None
    # "self" / "target"; an int is an engine-built row (authored integer literals are refused at compile, S1)
    target: str | int | None = None
    target_expr: str | None = None  # Expression string (for complex expressions)
    target_ast: Any | None = None  # ✅ Pre-compiled AST
    intensity: float | None = None  # Intensity multiplier
    which: Literal["all", "oldest", "newest"] | None = None
    if_absent: Literal["ignore", "error"] | None = None

    # spawn_item command fields
    item_type: str | None = None  # Item type ID (canonical)
    position: Any | None = None  # Simple position ("self", "target", or coordinates)
    position_expr: str | None = None  # Expression string (for complex expressions)
    position_ast: Any | None = None  # ✅ Pre-compiled AST
    quantity: int | None = None  # Items placed per execution (authored, required >= 1)
    # Item VFS overrides. Engine-built nodes only: YAML cannot author it (static write
    # authorization cannot see an override map); the executor authorizes it at runtime.
    initial_state: dict | None = None

    # sample command fields
    sample_distribution: str | None = None
    sample_params: dict[str, Any] | None = None  # Raw params (may contain expr strings)
    sample_param_asts: dict[str, Any] | None = None  # Pre-compiled param ASTs
    sample_store_path: str | None = None

    # if command fields
    condition_expr: str | None = None  # Boolean expression string
    condition_ast: Any | None = None  # ✅ Pre-compiled AST
    then_commands: Sequence[CommandNode] = ()
    else_commands: Sequence[CommandNode] = ()

    # for_each command fields
    collection: str | None = None  # Named resolver or collection member path
    slot: int | None = None  # insert into a fixed address, or the first free slot
    collection_expr: str | None = None  # Expression string (for complex expressions)
    collection_ast: Any | None = None  # ✅ Pre-compiled AST
    body: Sequence[CommandNode] = ()  # Body commands

    # switch command fields
    switch_expr: str | None = None
    switch_ast: Any | None = None
    cases: Sequence[tuple[str, Sequence[CommandNode]]] = ()
    case_asts: Sequence[tuple[Any, Sequence[CommandNode]]] | None = None
    default_commands: Sequence[CommandNode] = ()

    # parallel command fields
    parallel_commands: Sequence[CommandNode] = ()

    # delay command fields
    delay_ticks_expr: str | None = None
    delay_ticks_ast: Any | None = None
    delay_commands: Sequence[CommandNode] = ()

    # Runtime-only operand addresses. Rebuilt from the checked programs on cache load.
    draw_sites: Mapping[str, str] = field(default_factory=dict, metadata={"identity": False})
    # Where a delay was authored, so a failed chain can name it. Also rebuilt on cache load.
    delay_site: str | None = field(default=None, metadata={"identity": False, "runtime": True})
    # Where each sample parameter was authored, so a refused draw can name it. Also rebuilt on cache load.
    sample_sources: Mapping[str, str] = field(default_factory=dict, metadata={"identity": False, "runtime": True})
    # For each parallel branch, the VFS paths it reads that a sibling can write.
    # Reconstructed with the linked hook graph, never trusted from a saved artifact.
    parallel_reads: tuple[tuple[str, ...], ...] = field(default=(), metadata={"identity": False})

    def __post_init__(self) -> None:
        for name in ("then_commands", "else_commands", "body", "default_commands", "parallel_commands", "delay_commands"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, "cases", tuple((when, tuple(body)) for when, body in self.cases))
        if self.case_asts is not None:
            object.__setattr__(self, "case_asts", tuple((when, tuple(body)) for when, body in self.case_asts))

    def nested_lists(self) -> tuple[Sequence[CommandNode], ...]:
        """Each command list nested directly in this compiled command."""
        return (
            self.then_commands,
            self.else_commands,
            self.body,
            self.default_commands,
            self.parallel_commands,
            self.delay_commands,
            *(body for _, body in self.case_asts or ()),
        )
