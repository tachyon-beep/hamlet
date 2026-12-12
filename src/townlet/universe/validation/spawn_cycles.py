"""Refuse an effect spawn cycle that cannot stop.

An effect's ``on_spawn`` that runs ``spawn_effect`` unconditionally (at the top of the list, or in
a ``parallel`` branch) is an edge to the spawned effect. Re-applying an effect whose
``reapply_policy`` is ``stack`` or ``replace`` runs its ``on_spawn`` again; ``merge`` runs only
``on_interrupt`` and ``renew`` runs nothing. A cycle of such edges whose every member stacks or
replaces never stops by itself: it fills ``max_active_effects`` in one instant or raises at the
cascade depth limit, whichever its budget reaches first. Cycles through ``merge`` or ``renew``,
through ``delay``, or under a condition (``if``, ``switch``, ``for_each``) compile.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

from townlet.config.effects_config import CommandConfig, EffectsConfig
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationErrorCollector
from townlet.universe.source_map import SourceMap, locate
from townlet.universe.stages import CompilationStage

__all__ = ["validate_spawn_cycles"]

_RERUNS_ON_SPAWN = frozenset({"stack", "replace"})


def _unconditional_spawns(nodes: Sequence[CommandConfig], origin: str) -> Iterator[tuple[str, str]]:
    """Each ``spawn_effect`` ``nodes`` runs whenever the list runs: (effect id, its location key)."""
    for index, node in enumerate(nodes):
        here = f"{origin}[{index}]"
        if node.spawn_effect is not None:
            yield node.spawn_effect, f"{here}.spawn_effect"
        for branch_index, branch in enumerate(node.parallel or ()):
            yield from _unconditional_spawns((branch,), f"{here}.parallel[{branch_index}]")


def _cycle_from(start: str, edges: dict[str, list[tuple[str, str]]]) -> list[tuple[str, str]] | None:
    """The first cycle back to ``start``, as (effect, location of its edge) steps, by authored order."""
    stack: list[tuple[str, int]] = [(start, 0)]
    path: list[tuple[str, str]] = []
    seen = {start}
    while stack:
        node, position = stack[-1]
        if position >= len(edges[node]):
            stack.pop()
            if path:
                path.pop()
            continue
        stack[-1] = (node, position + 1)
        target, origin = edges[node][position]
        if target == start:
            return [*path, (node, origin)]
        if target in seen:
            continue
        seen.add(target)
        path.append((node, origin))
        stack.append((target, 0))
    return None


def validate_spawn_cycles(effects: EffectsConfig | None, source_map: SourceMap | None) -> None:
    """Refuse each unconditional on_spawn cycle whose every member stacks or replaces."""
    if effects is None:
        return
    definitions = effects.effect_definitions
    rerun = {definition.id for definition in definitions if definition.reapply_policy.value in _RERUNS_ON_SPAWN}
    edges: dict[str, list[tuple[str, str]]] = {}
    for index, definition in enumerate(definitions):
        if definition.id not in rerun:
            continue
        found = _unconditional_spawns(definition.on_spawn, f"effects:effect_definitions[{index}].on_spawn")
        edges[definition.id] = [(target, origin) for target, origin in found if target in rerun]
    errors = CompilationErrorCollector(stage=CompilationStage.RESOLVE.label)
    reported: set[str] = set()
    for definition in definitions:
        if definition.id not in edges or definition.id in reported:
            continue
        cycle = _cycle_from(definition.id, edges)
        if cycle is None:
            continue
        reported.update(member for member, _ in cycle)
        members = " -> ".join(f"`{member}`" for member in (*(member for member, _ in cycle), cycle[0][0]))
        errors.add(
            f"effects {members} spawn each other unconditionally in on_spawn, and every one of them runs "
            "on_spawn again when re-applied (reapply_policy stack or replace), so the cascade never stops: "
            "it fills max_active_effects in one instant or raises at the cascade depth limit. Delay an edge "
            "(`delay`), use reapply_policy merge or renew on a member, or put an edge under a condition (`if`).",
            code=ErrorCode.EFFECT_SPAWN_CYCLE,
            location=locate(source_map, cycle[0][1]),
        )
    errors.check_and_raise()
