"""Source-aware validation of authored writes and effect spawns."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Literal

from townlet.config.effects_config import CommandConfig, EffectDefinitionConfig, EffectScope
from townlet.config.variables_config import VariableDeclaration
from townlet.effects.command_context import bind_loop_source, loop_body_context
from townlet.effects.schema import CommandNode, CommandType
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationErrorCollector
from townlet.universe.parsed_pack import ParsedPack
from townlet.universe.source_map import SourceMap, locate, variable_location_key
from townlet.universe.stages import CompilationStage
from townlet.universe.validation.practice import practice_setting_sites
from townlet.vfs.namespace import (
    AFFORDANCE_PIPELINE,
    ANY_ITEM,
    EFFECT_PIPELINE,
    INTERACTION_PIPELINE,
    ItemBinding,
    Namespace,
    ReadContext,
)
from townlet.vfs.schema import VariableScope
from townlet.world.expression.references import ENTITY_SELF, ENTITY_TARGET, ReferenceKind, parse_reference

EntityKind = Literal["agent", "item"]

_SCOPE_KIND: dict[EffectScope, EntityKind] = {EffectScope.AGENT: "agent", EffectScope.ITEM: "item"}
"""Scopes supplying an entity binding inside an effect's hooks. Neither global nor
affordance hooks bind self or target to an agent or item."""

_REFERENCE_KIND: dict[str, EntityKind] = {"agent_ref": "agent", "item_ref": "item"}

_POSITION_ENTITY: dict[str, str] = {ENTITY_SELF: ENTITY_SELF, ENTITY_TARGET: ENTITY_TARGET, "random": ENTITY_SELF}
"""The entity a ``spawn_item`` position places from: ``random`` steps from self (``CommandExecutor._execute_spawn_item``)."""


@dataclass(frozen=True)
class EntityBindings:
    """What ``self`` and ``target`` name in one pipeline, mirroring the runtime's ``ExecutionContext``.

    A kind of None means the name binds no entity there. The description is how a refusal
    names the entity to the author. ``context`` carries the item groups that ``item`` and
    ``self`` can be, as the expression checks read them. ``ANY_ITEM`` is the item that
    ``effect`` is on. ``loop`` is the source of the collection loop that bound ``item``.
    """

    pipeline: str
    self_kind: EntityKind | None
    self_is: str
    target_kind: EntityKind | None
    target_is: str
    item_is_self: bool
    context: ReadContext
    effect: str | None
    loop: str | None

    def kind(self, name: str) -> EntityKind | None:
        return self.self_kind if name == ENTITY_SELF else self.target_kind

    def describe(self, name: str) -> str:
        return self.self_is if name == ENTITY_SELF else self.target_is

    def spelling_for(self, kind: EntityKind) -> str | None:
        """The entity name that binds ``kind`` here, if one does."""
        for name in (ENTITY_TARGET, ENTITY_SELF):
            if self.kind(name) == kind:
                return name
        return None

    def bound_name(self) -> str | None:
        """An entity name that binds anything here, if one does."""
        for name in (ENTITY_TARGET, ENTITY_SELF):
            if self.kind(name) is not None:
                return name
        return None

    def item_named(self, name: str) -> ItemBinding | None:
        """The item an entity name binds, if it binds one."""
        if self.kind(name) != "item":
            return None
        return self.context.self_item if name == ENTITY_SELF else self.context.item

    def with_item(self, context: ReadContext, *, loop: str | None) -> EntityBindings:
        """A collection loop or a ``spawn_item`` body rebinds target and ``item`` to its own item."""
        return replace(self, target_kind="item", target_is="the loop's item", item_is_self=False, context=context, loop=loop)

    def with_agent(self) -> EntityBindings:
        """An agent loop rebinds target. ``item`` stays the enclosing item."""
        return replace(self, target_kind="agent", target_is="the loop's agent")


_NO_ENTITY = "bound to no entity"


def _effect_bindings(effect: EffectDefinitionConfig) -> EntityBindings:
    scope = effect.scope
    kind = _SCOPE_KIND.get(scope)
    pipeline = f"{'an' if scope.value[0] in 'aeiou' else 'a'} {scope.value}-scoped effect"
    if kind is None:
        return EntityBindings(
            pipeline, None, _NO_ENTITY, None, _NO_ENTITY, item_is_self=False, context=EFFECT_PIPELINE, effect=None, loop=None
        )
    named = f"the effect's {kind}"
    bindings = EntityBindings(pipeline, kind, named, kind, named, item_is_self=False, context=EFFECT_PIPELINE, effect=None, loop=None)
    if kind == "item":
        return replace(bindings, item_is_self=True, context=EFFECT_PIPELINE.with_item(ANY_ITEM), effect=effect.id)
    return bindings


def _item_bindings(group: str) -> EntityBindings:
    context = INTERACTION_PIPELINE.with_item(ItemBinding.of_profile(group))
    return EntityBindings(
        "an item interaction", "item", "the item", "agent", "the acting agent", item_is_self=True, context=context, effect=None, loop=None
    )


AFFORDANCE_BINDINGS = EntityBindings(
    "an affordance interaction",
    None,
    _NO_ENTITY,
    "agent",
    "the interacting agent",
    item_is_self=False,
    context=AFFORDANCE_PIPELINE,
    effect=None,
    loop=None,
)
CUSTOM_ACTION_BINDINGS = EntityBindings(
    "a custom action",
    None,
    _NO_ENTITY,
    "agent",
    "the acting agent",
    item_is_self=False,
    context=INTERACTION_PIPELINE,
    effect=None,
    loop=None,
)


@dataclass(frozen=True)
class _ItemSpawn:
    """One command that puts an item effect on an item. ``by_name`` means its target is self or target."""

    effect: str
    origin: str
    by_name: bool


def _groups_reached(
    spawns: Iterable[tuple[_ItemSpawn, frozenset[str]]], passed_on: Mapping[str, Iterable[str]]
) -> dict[str, dict[str, _ItemSpawn]]:
    """Every item group each item effect can be on, with a command that brings the group in.

    ``spawns`` pairs a command with the groups its target can be. ``passed_on`` maps an effect to the
    effects its hooks spawn on its own item, which reach every group it reaches. Every authored
    command is assumed to run. An effect that no command spawns is missing: it is on no item.
    """
    reached: defaultdict[str, dict[str, _ItemSpawn]] = defaultdict(dict)
    pending = deque((spawn.effect, group, spawn) for spawn, groups in spawns for group in sorted(groups))
    while pending:
        effect, group, spawn = pending.popleft()
        if group in reached[effect]:
            continue
        reached[effect][group] = spawn
        if effect in passed_on:
            pending.extend((successor, group, spawn) for successor in passed_on[effect])
    return dict(reached)


def validate_static_write_targets(raw: ParsedPack, source_map: SourceMap | None, target_types: Mapping[str, str]) -> None:
    """Refuse known denied writes and wrong-entity references independent of runtime branch selection.

    Refusals cite the authored site: an undeclared effect id, a target that denies the
    engine write, or a target that carries an ``expression``. Profile evaluation
    recomputes an expression variable after every authored write, so a write to one
    would be silently discarded; the second refusal also names the declaration.

    ``self`` and ``target`` name what the pipeline binds (``EntityBindings``): in an item
    interaction ``self`` is the item and ``target`` the acting agent. A ``spawn_effect`` whose
    target names an entity of another kind than the effect's scope attaches (an agent-scoped
    effect on the item's arena row), or a ``spawn_item`` position
    naming an entity the pipeline does not bind, is refused at the command, naming the spelling
    that binds the right entity. ``target_types`` is the checked type of every expression spawn
    target by its authored key; an ``agent_ref`` or ``item_ref`` target is held to the same rule.

    A write to ``item.<x>`` is checked against every group the item can be: the program's own
    group, every group a loop's collection holds, or every group the item effect is spawned
    on (``_groups_reached``). The runtime checks the actual item again.
    """
    errors = CompilationErrorCollector(stage=CompilationStage.RESOLVE.label)
    registry = {v.id: v for v in raw.variables.declarations if v.scope != VariableScope.ITEM}
    item_groups = tuple(group.name for group in raw.groups.of_kind("item"))
    # Expression checking has resolved every collection path against this table.
    collections = Namespace(variables=(), item_profiles={}).with_collections(collections=raw.groups.collections, item_groups=item_groups)
    items = {(v.item_profile, v.id): v for v in raw.variables.declarations if v.scope == VariableScope.ITEM}
    effect_scopes: dict[str, EffectScope] = {}
    zero_capacity: set[str] = set()
    if raw.effects is not None:
        effect_scopes = {effect.id: effect.scope for effect in raw.effects.effect_definitions}
        if raw.effects.max_active_effects is not None:
            zero_capacity = {scope for scope, budget in raw.effects.max_active_effects.items() if budget == 0}

    def identity(variable: VariableDeclaration) -> str:
        return f"{variable.item_profile}:{variable.id}" if variable.item_profile is not None else variable.id

    item_spawns: list[tuple[_ItemSpawn, frozenset[str]]] = []
    passed_on: defaultdict[str, list[str]] = defaultdict(list)
    effect_writes: list[tuple[str, str, str]] = []

    def check(variable: VariableDeclaration | None, origin: str, advice: str) -> None:
        """``advice`` ends the refusal with how the write reaches the variable and what to change."""
        if variable is not None and "engine" not in variable.writable_by:
            errors.add(
                f"Variable '{identity(variable)}' denies engine write required by {origin}{advice}",
                code=ErrorCode.UAC_STATIC_WRITE,
                location=locate(source_map, origin),
            )

    pack_settings = practice_setting_sites(raw, None)
    level_settings = {name: practice_setting_sites(raw, name) for name in raw.levels}

    def check_authored(variable: VariableDeclaration | None, origin: str, advice: str) -> None:
        """An authored write (action, transition rule, command pipeline): authorized, and owned by no expression or practice plan."""
        check(variable, origin, advice)
        settings = pack_settings
        if origin.startswith("levels/"):
            settings = level_settings[origin.split("/", 2)[1]]
        if variable is not None and variable.item_profile is None and variable.id in settings:
            errors.add(
                f"{origin} writes '{variable.id}', which the practice plan sets at {locate(source_map, settings[variable.id])}. "
                "A stage holds its settings for the whole episode, so nothing in the world may write one. Write another variable.",
                code=ErrorCode.PRACTICE_SETTING_WRITE,
                location=locate(source_map, origin),
            )
        if variable is not None and variable.expression is not None:
            declared_at = locate(source_map, variable_location_key(variable.item_profile, variable.id))
            errors.add(
                f"{origin} writes variable '{identity(variable)}', which is computed by its expression "
                f"'{variable.expression}' (declared at {declared_at}). Profile evaluation recomputes it after every "
                f"write, so this write would be silently discarded. Write one of the expression's inputs, or declare "
                f"the variable without an expression.",
                code=ErrorCode.UAC_STATIC_WRITE,
                location=locate(source_map, origin),
            )

    def check_path(path: str, origin: str, bindings: EntityBindings) -> None:
        reference = parse_reference(path)
        if reference is None:
            return  # A non-spelling refuses when the pipeline compiles.
        if reference.kind == ReferenceKind.NAME:
            check_authored(registry.get(reference.name), origin, "")
            return
        binding = bindings.context.item
        if binding is None:
            return  # So does an item member where no item is bound.
        if binding.profiles is None:
            # The other pipelines can still spawn this effect, so its groups are not known yet.
            assert bindings.effect is not None
            effect_writes.append((bindings.effect, reference.name, origin))
            return
        for group in sorted(binding.profiles):
            advice = ""
            if bindings.loop is not None:
                advice = (
                    f". Here item can be from group '{group}', because the loop over '{bindings.loop}' visits every group that "
                    f"collection holds. Take '{group}' out of its holds, use a second collection without '{group}', or let the group "
                    "allow the write."
                )
            check_authored(items.get((group, reference.name)), origin, advice)

    def note_item_spawn(node: CommandConfig, origin: str, bindings: EntityBindings) -> None:
        """Record which items this command can put an item effect on."""
        if node.spawn_effect is None or node.target is None or effect_scopes.get(node.spawn_effect) is not EffectScope.ITEM:
            return
        by_name = node.target in (ENTITY_SELF, ENTITY_TARGET)
        spawn = _ItemSpawn(node.spawn_effect, origin, by_name)
        if not by_name:
            # An int or an item_ref can hold the row of any item in the world.
            item_spawns.append((spawn, frozenset(item_groups)))
            return
        binding = bindings.item_named(node.target)
        if binding is None:
            return  # check_effect_target refuses a target of another kind.
        if binding.profiles is None:
            assert bindings.effect is not None
            passed_on[bindings.effect].append(node.spawn_effect)
        else:
            item_spawns.append((spawn, binding.profiles))

    def check_effect_writes() -> None:
        reached = _groups_reached(item_spawns, passed_on)
        for effect_id, name, origin in effect_writes:
            if effect_id not in reached:
                continue  # Nothing spawns it, so it is on no item.
            for group, spawn in sorted(reached[effect_id].items()):
                advice = (
                    f". Effect '{effect_id}' can be on an item from group '{group}', because of the spawn_effect '{spawn.effect}' at "
                    f"{locate(source_map, f'{spawn.origin}.spawn_effect')}. "
                )
                if spawn.by_name:
                    advice += f"Spawn it only on groups that allow the write. In a loop, use a collection that does not hold '{group}'."
                else:
                    advice += (
                        "Its target is an expression, which can name an item from any group. Use self or target, for example in a loop "
                        f"over a collection that does not hold '{group}'."
                    )
                check_authored(items.get((group, name)), origin, f"{advice} Or let the group allow the write.")

    def refuse(origin: str, field: str, code: ErrorCode, message: str) -> None:
        errors.add(f"{origin}: {message}", code=code, location=locate(source_map, f"{origin}.{field}"))

    def check_effect_target(node: CommandConfig, origin: str, bindings: EntityBindings, operation: str, effect_id: str) -> None:
        target = node.target
        if target is None or effect_id not in effect_scopes:
            return
        scope = effect_scopes[effect_id]
        if scope is EffectScope.AFFORDANCE:
            # A lane or pooled item row is never a world-local offer index.
            if target in (ENTITY_SELF, ENTITY_TARGET) or target_types.get(f"{origin}.target") in _REFERENCE_KIND:
                refuse(
                    origin,
                    "target",
                    ErrorCode.EFFECT_SPAWN_TARGET,
                    f"{operation} {effect_id!r} is affordance-scoped. Target {target!r} cannot identify an affordance. "
                    "Use an int expression selecting a zero-based row in this level's affordance declaration order.",
                )
            return
        wanted = _SCOPE_KIND.get(scope)
        if target in (ENTITY_SELF, ENTITY_TARGET):
            bound = bindings.kind(target)
            if bound is None:
                described = f"target '{target}' names no entity in {bindings.pipeline}"
            elif wanted is None or bound == wanted:
                return
            else:
                described = f"target '{target}' is {bindings.describe(target)} in {bindings.pipeline}"
        else:
            bound_type = target_types.get(f"{origin}.target")
            if wanted is None or bound_type not in _REFERENCE_KIND or _REFERENCE_KIND[bound_type] == wanted:
                return
            described = f"target {target!r} is an {bound_type}"
        if wanted is None:
            attaches, spelling, needed = "lives in the spawning world", bindings.bound_name(), "an entity"
        else:
            attaches, spelling, needed = f"attaches to an {wanted}", bindings.spelling_for(wanted), f"an {wanted}"
        if operation == "interrupt_effect":
            remedy = f"Select {needed} for this interruption."
            if spelling is not None:
                remedy = f'Write target: "{spelling}" to interrupt it on {bindings.describe(spelling)}.'
        elif spelling is None:
            remedy = f"Nothing in {bindings.pipeline} names {needed} to spawn it on."
        else:
            remedy = f'Write target: "{spelling}" to spawn it on {bindings.describe(spelling)}.'
        refuse(
            origin,
            "target",
            ErrorCode.EFFECT_SPAWN_TARGET,
            f"{operation} {effect_id!r} is {scope.value}-scoped and {attaches}, but {described}. {remedy}",
        )

    def check_spawn_position(node: CommandConfig, origin: str, bindings: EntityBindings) -> None:
        if (node.spawn_item is None and node.place is None) or node.position not in _POSITION_ENTITY:
            return
        name = _POSITION_ENTITY[node.position]
        if bindings.kind(name) is not None:
            return
        spelling = bindings.bound_name()
        if spelling is None:
            remedy = f"Nothing in {bindings.pipeline} names an entity to place it from."
        else:
            remedy = f'Write position: "{spelling}" to spawn at {bindings.describe(spelling)}.'
        refuse(
            origin,
            "position",
            ErrorCode.COMMAND_ENTITY,
            f"{'spawn_item' if node.spawn_item is not None else 'place'} position {node.position!r} is placed from '{name}', "
            f"which names no entity in {bindings.pipeline}. {remedy}",
        )

    def commands(nodes: Iterable[CommandConfig], origin: str, bindings: EntityBindings) -> None:
        for index, node in enumerate(nodes):
            command_origin = f"{origin}[{index}]"
            if node.spawn_effect is not None or node.interrupt_effect is not None:
                operation, effect_id = "spawn_effect", node.spawn_effect
                if node.interrupt_effect is not None:
                    operation, effect_id = "interrupt_effect", node.interrupt_effect
                assert effect_id is not None
                if effect_id not in effect_scopes:
                    errors.add(
                        f"{command_origin}: {operation} references unknown id {effect_id!r}. "
                        f"Declared effect ids: {sorted(effect_scopes)}.",
                        code=ErrorCode.EFFECT_SPAWN_UNKNOWN,
                        location=locate(source_map, f"{command_origin}.{operation}"),
                    )
                elif node.spawn_effect is not None and (scope := effect_scopes[node.spawn_effect].value) in zero_capacity:
                    errors.add(
                        f"max_active_effects.{scope} is zero, so spawn_effect {node.spawn_effect!r} at "
                        f"{locate(source_map, f'{command_origin}.spawn_effect')} can never succeed.",
                        code=ErrorCode.EFFECT_SPAWN_CAPACITY,
                        location=locate(source_map, f"effects:max_active_effects.{scope}"),
                    )
                check_effect_target(node, command_origin, bindings, operation, effect_id)
                note_item_spawn(node, command_origin, bindings)
            if node.attach is not None and node.to is not None:
                anchor = bindings.kind(node.to)
                if anchor is None:
                    refuse(command_origin, "to", ErrorCode.COMMAND_ENTITY, f"attach to {node.to!r} names no entity in {bindings.pipeline}")
                elif anchor == "item" and (node.to == ENTITY_TARGET or bindings.item_is_self):
                    refuse(
                        command_origin,
                        "to",
                        ErrorCode.COMMAND_ENTITY,
                        f"Cannot attach an item to itself. Here {node.to!r} always denotes the same item. Choose a different anchor.",
                    )
            check_spawn_position(node, command_origin, bindings)
            for path in (node.modify, node.store_in):
                if path is not None:
                    check_path(path, command_origin, bindings)
            for field, alias in (("then", "then"), ("else_", "else"), ("default", "default"), ("parallel", "parallel")):
                children = getattr(node, field)
                if children:
                    commands(children, f"{command_origin}.{alias}", bindings)
            if node.spawn_item is not None:
                created = replace(bindings.context, item=ItemBinding.of_profile(node.spawn_item))
                commands(node.do, f"{command_origin}.do", bindings.with_item(created, loop=None))
            if node.for_each is not None:
                loop = bind_loop_source(CommandNode(CommandType.FOR_EACH, collection_expr=node.for_each), collections)
                body = bindings.with_agent()
                if loop.collection is not None:
                    body = bindings.with_item(loop_body_context(loop, bindings.context, collections), loop=node.for_each)
                commands(node.do, f"{command_origin}.do", body)
            if node.delay is not None:
                commands(node.delay_do, f"{command_origin}.do", bindings)
            for case_index, case in enumerate(node.cases):
                commands(case.do, f"{command_origin}.cases[{case_index}].do", bindings)

    for variable in raw.variables.declarations:
        if variable.expression is not None:
            check(variable, f"{variable_location_key(variable.item_profile, variable.id)}:expression", "")
    for action_index, action in enumerate(raw.actions.actions.custom_actions):
        for write_index, write in enumerate(action.writes):
            check_authored(registry.get(write.variable_id), f"actions:{action.name}:writes[{write_index}]", "")
        commands(action.commands, f"actions:custom_actions[{action_index}].commands", CUSTOM_ACTION_BINDINGS)
    for level in raw.levels.values():
        if level.rules is None:
            continue
        for rule in level.rules.rules:
            for write_index, rule_write in enumerate(rule.writes):
                check_authored(registry.get(rule_write.variable_id), f"levels/{level.name}/rules:{rule.id}:writes[{write_index}]", "")
    for level in raw.levels.values():
        for index, affordance in enumerate(level.affordances.affordances):
            for stage, pipeline in affordance.interactions.items():
                commands(pipeline, f"levels/{level.name}/affordances:affordances[{index}].interactions.{stage}", AFFORDANCE_BINDINGS)
    if raw.effects is not None:
        for index, effect in enumerate(raw.effects.effect_definitions):
            for stage in ("on_spawn", "on_tick", "on_despawn", "on_interrupt"):
                commands(getattr(effect, stage), f"effects:effect_definitions[{index}].{stage}", _effect_bindings(effect))
    if raw.items is not None:
        for index, item in enumerate(raw.items.item_types):
            for program_name, nodes in item.programs.items():
                commands(nodes, f"items:item_types[{index}].programs.{program_name}", _item_bindings(item.item_profile))
    check_effect_writes()
    errors.check_and_raise()
