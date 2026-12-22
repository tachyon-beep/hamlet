"""Reject unconditional same-tick cycles in the hooks run by spawns, reapplication and interruption.

The live instance of a merge owns its delays. A replaced or interrupted instance
is ending, so its interrupt hook can only run immediate commands.

``interrupt_effect`` runs a hook only when it finds a live instance. Its edge is
followed only where the preceding commands prove one is there.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Final

from townlet.config.effects_config import CommandConfig, EffectDefinitionConfig, EffectsConfig, EffectScope, ReapplyPolicy
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationErrorCollector
from townlet.universe.source_map import SourceMap, locate
from townlet.universe.stages import CompilationStage
from townlet.world.expression.checked import Expr
from townlet.world.expression.proofs import ConstantIndices

__all__ = ["validate_spawn_cycles"]

_REAPPLICATION_HOOKS: dict[str, tuple[str, ...]] = {
    "stack": ("on_spawn",),
    "renew": (),
    "merge": ("on_interrupt",),
    "replace": ("on_interrupt", "on_spawn"),
}
#: The interrupt hook of an instance that ``interrupt_effect`` has already retired. Its effect is
#: gone, so spawning it again is a fresh admission under every reapplication policy.
_INTERRUPTED: Final = "interrupted"
#: What the commands so far prove about an effect on the hook's own entity: live, or not there.
type _Known = dict[str, bool]
type _Hook = tuple[str, str]
type _Edge = tuple[_Hook, str]


def _unconditional_edges(
    nodes: Sequence[CommandConfig],
    origin: str,
    constants: Mapping[str, int],
    by_id: Mapping[str, EffectDefinitionConfig],
    known: _Known,
    *,
    delay_owner: str | None,
) -> Iterator[_Edge]:
    """Yield the next hook and the location key of each unconditional edge, in command order.

    ``known`` is updated as the list runs. Anything that might retire or admit an
    instance out of this analysis's sight clears it.
    """
    # An immediate sibling can cancel a queued job before it is delivered.
    if delay_owner is not None and any(node.interrupt_effect == delay_owner or node.remove_item for node in nodes):
        delay_owner = None
    for index, node in enumerate(nodes):
        here = f"{origin}[{index}]"
        if node.spawn_effect is not None:
            target = by_id.get(node.spawn_effect)
            was_live = known.get(node.spawn_effect)
            known.clear()  # The spawned effect's own hooks can retire or admit others.
            if target is None:
                continue  # Static access validation owns unknown effect names.
            if was_live is False:
                yield (target.id, "on_spawn"), f"{here}.spawn_effect"
            else:
                for hook in _REAPPLICATION_HOOKS[target.reapply_policy.value]:
                    # A dynamic item or offer index can pick a different instance
                    # on every call. A fresh admission skips the interrupt hook.
                    if hook == "on_interrupt" and target.scope in {EffectScope.ITEM, EffectScope.AFFORDANCE}:
                        if node.target not in {"self", "target"}:
                            continue
                    yield (target.id, hook), f"{here}.spawn_effect"
            if _same_entity(target, node):
                known[target.id] = True
        elif node.interrupt_effect is not None:
            target = by_id.get(node.interrupt_effect)
            if target is None or not known.get(target.id) or not _same_entity(target, node):
                known.clear()
                continue
            yield (target.id, _INTERRUPTED), f"{here}.interrupt_effect"
            if target.on_interrupt:
                known.clear()  # The hook can admit the effect again.
            else:
                known[target.id] = False
        elif node.parallel:
            yield from _unconditional_edges(node.parallel, f"{here}.parallel", constants, by_id, known, delay_owner=delay_owner)
        elif node.delay is not None:
            if delay_owner is not None and constants.get(f"{here}.delay") == 0:
                # Delivery requires a live owner and proves nothing else.
                yield from _unconditional_edges(node.delay_do, f"{here}.do", constants, by_id, {delay_owner: True}, delay_owner=delay_owner)
        elif node.if_condition is not None and (condition := constants.get(f"{here}.if")) is not None:
            if condition:
                yield from _unconditional_edges(node.then, f"{here}.then", constants, by_id, known, delay_owner=delay_owner)
            else:
                yield from _unconditional_edges(node.else_, f"{here}.else", constants, by_id, known, delay_owner=delay_owner)
        elif node.modify is None and node.let is None and node.sample is None:
            known.clear()


def _same_entity(effect: EffectDefinitionConfig, node: CommandConfig) -> bool:
    """Whether the command addresses one entity that every hook on a cycle shares."""
    if effect.scope is EffectScope.GLOBAL:
        return True
    return effect.scope is not EffectScope.AFFORDANCE and node.target in {"self", "target"}


def _cycle_from(start: _Hook, edges: dict[_Hook, list[_Edge]]) -> list[_Edge] | None:
    """The first cycle back to ``start``, as (hook, location of its edge) steps, by authored order."""
    stack: list[tuple[_Hook, int]] = [(start, 0)]
    path: list[_Edge] = []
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


def validate_spawn_cycles(
    effects: EffectsConfig | None, source_map: SourceMap | None, sites: Mapping[str, Expr], indices: ConstantIndices
) -> None:
    """Check the catalog at compile and reload using the already checked command operands."""
    if effects is None:
        return
    definitions = effects.effect_definitions
    constants = {
        key: value
        for key, expr in sites.items()
        if key.startswith("effects:")
        and ((key.endswith(".delay") and expr.type == "int") or (key.endswith(".if") and expr.type == "bool"))
        and (value := indices.value(expr.ast)) is not None
    }
    by_id = {definition.id: definition for definition in definitions}
    edges: dict[_Hook, list[_Edge]] = {}
    for index, definition in enumerate(definitions):
        merging = definition.reapply_policy is ReapplyPolicy.MERGE
        # Hook, the authored list it runs, what it proves on entry, and whether its owner stays live.
        for hook, field, known, owns_delays in (
            ("on_spawn", "on_spawn", {definition.id: True}, True),
            ("on_interrupt", "on_interrupt", {}, merging),
            (_INTERRUPTED, "on_interrupt", {definition.id: False}, False),
        ):
            edges[(definition.id, hook)] = list(
                _unconditional_edges(
                    getattr(definition, field),
                    f"effects:effect_definitions[{index}].{field}",
                    constants,
                    by_id,
                    known,
                    delay_owner=definition.id if owns_delays else None,
                )
            )
    errors = CompilationErrorCollector(stage=CompilationStage.RESOLVE.label)
    reported: set[_Hook] = set()
    for start in edges:
        if not edges[start] or start in reported:
            continue
        cycle = _cycle_from(start, edges)
        if cycle is None:
            continue
        reported.update(member for member, _ in cycle)
        members = " -> ".join(f"`{member[0]}`" for member, _ in [*cycle, cycle[0]])
        errors.add(
            f"effects {members} form an unconditional same-tick reapplication cycle through "
            f"{', '.join(origin for _, origin in cycle)}. Use a positive `delay`, a terminating condition, "
            "or a policy that breaks the cycle (merge or renew can stop on_spawn, but merge runs on_interrupt).",
            code=ErrorCode.EFFECT_SPAWN_CYCLE,
            location=locate(source_map, cycle[0][1]),
        )
    errors.check_and_raise()
