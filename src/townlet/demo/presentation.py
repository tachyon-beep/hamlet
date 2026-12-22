"""The observer's presentation surface.

Two things the live-inference server forwards to a frontend so it can render a universe without
knowing what the game is:

- **Bar roster** — the variables drawn as bars, each with its agent state column and declared
  bounds (:func:`drawn_variables` states the rule). No variable is singled out by name here, and
  none may be downstream.
- **Presentation** — the pack's optional ``presentation`` declaration (``PresentationConfig``),
  carried on the compiled artifact as ``CompiledUniverse.presentation``. Absent is the honest
  default. The compiler resolves its meter and affordance references at compile time
  (``[UAC-RES-PRESENTATION]``), so nothing here re-reads a file or re-checks a name: there is
  one vocabulary, and the observer reads what the compiler emitted.

Presentation enters no compiled hash and no checkpoint gate.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from townlet.config.presentation_config import PresentationConfig
from townlet.universe.compiled import CompiledUniverse
from townlet.vfs.schema import VariableDef, VariableScope, agent_state_roster

__all__ = [
    "build_bar_roster",
    "drawn_variables",
    "is_drawable",
    "presentation_payload",
]


def drawn_variables(presentation: PresentationConfig | None, variables: Iterable[VariableDef]) -> tuple[VariableDef, ...]:
    """The variables the viewer draws as bars, in drawing order.

    With a ``presentation`` declaration, its ``meters`` in authored order. Without one, the
    declared fallback of the meters-as-variables design (section 2.3): every exposed, bounded
    agent-scope scalar, in declaration order. Nothing here knows what a variable is called.
    """
    by_id = {variable.id: variable for variable in variables}
    if presentation is not None:
        return tuple(by_id[name] for name in presentation.meters)
    return tuple(variable for variable in by_id.values() if is_drawable(variable) and variable.exposed_to)


def is_drawable(variable: VariableDef) -> bool:
    """A bar needs a range: a bounded agent-scope scalar. A bounded variable is stored (an
    expression variable cannot declare bounds), so it has a column in the agent state."""
    return VariableScope(variable.scope) == VariableScope.AGENT and variable.type == "scalar" and variable.bounds is not None


def build_bar_roster(universe: CompiledUniverse, level_name: str) -> list[dict[str, Any]]:
    """The viewer's bars for one level: ``name``, ``index`` and ``bounds{min,max}`` per row.

    ``index`` is the variable's column in the agent state roster (``agent_state()``), where the
    server reads the value it sends.

    A row says nothing about what changes the variable. The declared possibilities come from
    :func:`townlet.universe.inspection.possible_writers`, and what happened on a tick comes from
    that tick's own record.
    """
    level = universe.get_level(level_name)
    columns = {name: index for index, name in enumerate(agent_state_roster(level.vfs_variables))}
    rows: list[dict[str, Any]] = []
    for variable in drawn_variables(universe.presentation, level.vfs_variables):
        assert variable.bounds is not None
        low, high = variable.bounds
        rows.append({"name": variable.id, "index": columns[variable.id], "bounds": {"min": low, "max": high}})
    return rows


def presentation_payload(config: PresentationConfig | None) -> dict[str, Any] | None:
    """JSON-ready form of the compiled presentation, or ``None`` when the pack declares none."""
    if config is None:
        return None
    return {
        "meters": {name: entry.model_dump(mode="json") for name, entry in config.meters.items()},
        "affordances": {name: entry.model_dump(mode="json") for name, entry in config.affordances.items()},
    }
