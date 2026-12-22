"""Find the item types a level's commands can create and that can then leave the world."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

from townlet.config.effects_config import CommandConfig, EffectScope
from townlet.universe.parsed_pack import ParsedLevel, ParsedPack
from townlet.world.expression.references import ENTITY_NAMES, split_collection_path

type _Pipeline = tuple[Sequence[CommandConfig], str, frozenset[str], frozenset[str]]
"""Commands, their location key, the item types `item` can name there and those `self` or `target` can."""


def _bodies(
    node: CommandConfig, origin: str, bound: frozenset[str], entities: frozenset[str], holds: dict[str, frozenset[str]]
) -> Iterator[_Pipeline]:
    """Every nested command list. Whether its branch is ever taken is not judged here."""
    body = node.do
    if node.delay is not None:
        body = node.delay_do
    inside = bound
    if node.spawn_item is not None:
        inside = frozenset({node.spawn_item})
    elif node.for_each is not None:
        # An agent loop keeps the enclosing item. A member loop binds the member's element.
        _, path = split_collection_path(node.for_each)
        if path in holds:
            inside = holds[path]
    yield body, f"{origin}.do", inside, entities | inside
    for commands, alias in ((node.then, "then"), (node.else_, "else"), (node.default, "default"), (node.parallel or [], "parallel")):
        yield commands, f"{origin}.{alias}", bound, entities
    for index, case in enumerate(node.cases):
        yield case.do, f"{origin}.cases[{index}].do", bound, entities


def replaceable_creations(raw: ParsedPack, level: ParsedLevel) -> dict[str, str]:
    """Item types that a command in this level can create and that can then depart, by the creating command's key.

    Starts from the choices the level enables and follows the effects they spawn and the
    programs of the items that can exist. Predicates and conditions are assumed to hold, and a
    list is assumed to hold any type it admits, so a type missing from the result cannot give
    an empty appearance rule anything to replace.
    """
    if raw.items is None or level.items_appearance is None:
        return {}  # Reference validation owns a rule without a catalog.
    items = {item.id: (index, item) for index, item in enumerate(raw.items.item_types)}
    effects = {}
    if raw.effects is not None:
        effects = {effect.id: (index, effect) for index, effect in enumerate(raw.effects.effect_definitions)}
    # Several item groups can declare a list of the same name, and `item.<list>` can then be any of them.
    holds: dict[str, frozenset[str]] = {}
    for spec in raw.items.collections:
        if spec.path in holds:
            holds[spec.path] |= frozenset(spec.holds)
        else:
            holds[spec.path] = frozenset(spec.holds)

    customs = raw.actions.actions.custom_actions
    listed = level.settings.enabled_actions.custom
    # None enables every substrate and item action.
    complete = level.settings.enabled_actions.complete_set({action.name for action in customs})
    pending: list[_Pipeline] = [
        (action.commands, f"actions:custom_actions[{index}].commands", frozenset(), frozenset())
        for index, action in enumerate(customs)
        if action.name in listed
    ]
    if complete is None or "INTERACT" in complete:
        pending += [
            (commands, f"levels/{level.name}/affordances:affordances[{index}].interactions.{stage}", frozenset(), frozenset())
            for index, affordance in enumerate(level.affordances.affordances)
            if affordance.name in level.settings.enabled_affordances
            for stage, commands in affordance.interactions.items()
        ]

    programs = {
        (item, action.run)
        for action in raw.items.actions
        if complete is None or action.name in complete
        for item in raw.items.candidates(action)
    }
    present: set[str] = set()

    def appear(item: str) -> None:
        if item in present or item not in items:
            return  # Static access validation owns unknown item names.
        present.add(item)
        index, declared = items[item]
        for name, commands in declared.programs.items():
            if (item, name) in programs:
                pending.append((commands, f"items:item_types[{index}].programs.{name}", frozenset({item}), frozenset({item})))

    for rule in level.items_appearance.items:
        if rule.spawn_count or rule.placement.mode == "scripted":
            appear(rule.item_type)

    created: dict[str, str] = {}
    departing = {item for item, (_, declared) in items.items() if declared.duration is not None}
    carriers: dict[str, frozenset[str]] = {}  # The item types each started effect can be on.
    while pending:
        commands, origin, bound, entities = pending.pop(0)
        for position, node in enumerate(commands):
            here = f"{origin}[{position}]"
            if node.spawn_item is not None:
                if node.spawn_item not in created:
                    created[node.spawn_item] = f"{here}.spawn_item"
                appear(node.spawn_item)
            elif node.remove_item is not None:
                departing |= bound
            elif node.spawn_effect in effects:
                index, effect = effects[node.spawn_effect]
                carrier: frozenset[str] = frozenset()
                if effect.scope is EffectScope.ITEM and node.target in ENTITY_NAMES:
                    carrier = entities
                elif effect.scope is EffectScope.ITEM:
                    # An expression can name any item's row.
                    carrier = frozenset(items)
                known = carriers.get(node.spawn_effect)
                if known is None or not carrier <= known:
                    # Run the hooks again when the effect can be on another type.
                    carrier |= known or frozenset()
                    carriers[node.spawn_effect] = carrier
                    pending += [
                        (getattr(effect, hook), f"effects:effect_definitions[{index}].{hook}", carrier, carrier)
                        for hook in ("on_spawn", "on_tick", "on_despawn", "on_interrupt")
                    ]
            pending += [entry for entry in _bodies(node, here, bound, entities, holds) if entry[0]]
    return {item: origin for item, origin in created.items() if item in departing}
