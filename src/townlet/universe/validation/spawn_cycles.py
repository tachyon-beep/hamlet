"""Reject unconditional same-tick cycles in the hooks run by reapplication.

The live instance of a merge owns its delays. A replacement's old instance
is ending, so its interrupt hook can only run immediate commands.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence

from townlet.config.effects_config import CommandConfig, EffectsConfig, EffectScope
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
type _Hook = tuple[str, str]
type _Edge = tuple[_Hook, str]


def _unconditional_spawns(
    nodes: Sequence[CommandConfig], origin: str, constants: Mapping[str, int], *, delay_owner: str | None
) -> Iterator[tuple[CommandConfig, str]]:
    """Yield a spawn command and its location key for each unconditional edge."""
    # An immediate sibling can cancel a queued job before it is delivered.
    if delay_owner is not None and any(node.interrupt_effect == delay_owner or node.remove_item for node in nodes):
        delay_owner = None
    for index, node in enumerate(nodes):
        here = f"{origin}[{index}]"
        if node.spawn_effect is not None:
            yield node, f"{here}.spawn_effect"
        elif node.parallel:
            yield from _unconditional_spawns(node.parallel, f"{here}.parallel", constants, delay_owner=delay_owner)
        elif delay_owner is not None and node.delay is not None and constants.get(f"{here}.delay") == 0:
            yield from _unconditional_spawns(node.delay_do, f"{here}.do", constants, delay_owner=delay_owner)
        elif node.if_condition is not None and (condition := constants.get(f"{here}.if")) is not None:
            if condition:
                yield from _unconditional_spawns(node.then, f"{here}.then", constants, delay_owner=delay_owner)
            else:
                yield from _unconditional_spawns(node.else_, f"{here}.else", constants, delay_owner=delay_owner)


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
        policy = definition.reapply_policy.value
        for hook in _REAPPLICATION_HOOKS[policy]:
            outgoing: list[_Edge] = []
            edges[(definition.id, hook)] = outgoing
            found = _unconditional_spawns(
                getattr(definition, hook),
                f"effects:effect_definitions[{index}].{hook}",
                constants,
                delay_owner=definition.id if hook == "on_spawn" or policy == "merge" else None,
            )
            for command, origin in found:
                assert command.spawn_effect is not None
                target = by_id.get(command.spawn_effect)
                if target is None:
                    continue  # Static access validation owns unknown effect names.
                for next_hook in _REAPPLICATION_HOOKS[target.reapply_policy.value]:
                    # A dynamic item or offer index can pick a different instance
                    # on every call. A fresh admission skips the interrupt hook.
                    if next_hook == "on_interrupt" and target.scope in {EffectScope.ITEM, EffectScope.AFFORDANCE}:
                        if command.target not in {"self", "target"}:
                            continue
                    outgoing.append(((target.id, next_hook), origin))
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
