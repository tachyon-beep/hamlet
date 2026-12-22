"""Source-aware validation of authored writes and effect spawns."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Literal

from townlet.config.effects_config import CommandConfig, EffectScope
from townlet.config.variables_config import VariableDeclaration
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationErrorCollector
from townlet.universe.parsed_pack import ParsedPack
from townlet.universe.source_map import SourceMap, locate, variable_location_key
from townlet.universe.stages import CompilationStage
from townlet.universe.validation.practice import practice_setting_sites
from townlet.vfs.schema import VariableScope
from townlet.world.expression.references import ENTITY_SELF, ENTITY_TARGET, ReferenceKind, parse_reference, split_collection_path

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
    names the entity to the author.
    """

    pipeline: str
    self_kind: EntityKind | None
    self_is: str
    target_kind: EntityKind | None
    target_is: str
    item_is_self: bool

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

    def in_loop(self, *, item: bool) -> EntityBindings:
        """A loop rebinds target to the declared element type."""
        if item:
            return replace(self, target_kind="item", target_is="the loop's item", item_is_self=False)
        return replace(self, target_kind="agent", target_is="the loop's agent")


_NO_ENTITY = "bound to no entity"


def _effect_bindings(scope: EffectScope) -> EntityBindings:
    kind = _SCOPE_KIND.get(scope)
    pipeline = f"{'an' if scope.value[0] in 'aeiou' else 'a'} {scope.value}-scoped effect"
    if kind is None:
        return EntityBindings(pipeline, None, _NO_ENTITY, None, _NO_ENTITY, item_is_self=False)
    return EntityBindings(pipeline, kind, f"the effect's {kind}", kind, f"the effect's {kind}", item_is_self=kind == "item")


AFFORDANCE_BINDINGS = EntityBindings("an affordance interaction", None, _NO_ENTITY, "agent", "the interacting agent", item_is_self=False)
ITEM_BINDINGS = EntityBindings("an item interaction", "item", "the item", "agent", "the acting agent", item_is_self=True)
CUSTOM_ACTION_BINDINGS = EntityBindings("a custom action", None, _NO_ENTITY, "agent", "the acting agent", item_is_self=False)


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

    An item hook's ``item.<x>`` targets have a known qualified profile. An item-scoped
    effect's or a collection loop's ``item.<x>`` is authorized by the runtime, because
    its item is selected dynamically.
    """
    errors = CompilationErrorCollector(stage=CompilationStage.RESOLVE.label)
    registry = {v.id: v for v in raw.variables.declarations if v.scope != VariableScope.ITEM}
    collection_paths = {member.path for member in raw.groups.collections}
    items = {(v.item_profile, v.id): v for v in raw.variables.declarations if v.scope == VariableScope.ITEM}
    effect_scopes: dict[str, EffectScope] = {}
    zero_capacity: set[str] = set()
    if raw.effects is not None:
        effect_scopes = {effect.id: effect.scope for effect in raw.effects.effect_definitions}
        if raw.effects.max_active_effects is not None:
            zero_capacity = {scope for scope, budget in raw.effects.max_active_effects.items() if budget == 0}

    def identity(variable: VariableDeclaration) -> str:
        return f"{variable.item_profile}:{variable.id}" if variable.item_profile is not None else variable.id

    def check(variable: VariableDeclaration | None, origin: str) -> None:
        if variable is not None and "engine" not in variable.writable_by:
            errors.add(
                f"Variable '{identity(variable)}' denies engine write required by {origin}",
                code=ErrorCode.UAC_STATIC_WRITE,
                location=locate(source_map, origin),
            )

    pack_settings = practice_setting_sites(raw, None)
    level_settings = {name: practice_setting_sites(raw, name) for name in raw.levels}

    def check_authored(variable: VariableDeclaration | None, origin: str) -> None:
        """An authored write (action, transition rule, command pipeline): authorized, and owned by no expression or practice plan."""
        check(variable, origin)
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

    def check_path(path: str, origin: str, item_profile: str | None, bindings: EntityBindings) -> None:
        reference = parse_reference(path)
        if reference is None:
            return  # A non-spelling refuses when the pipeline compiles.
        if reference.kind == ReferenceKind.NAME:
            check_authored(registry.get(reference.name), origin)
        elif item_profile is not None:
            check_authored(items.get((item_profile, reference.name)), origin)
        # Otherwise the bound item (an item-scoped effect's, a collection loop's) is selected dynamically.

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

    def commands(nodes: Iterable[CommandConfig], origin: str, item_profile: str | None, bindings: EntityBindings) -> None:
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
                    check_path(path, command_origin, item_profile, bindings)
            for field, alias in (("then", "then"), ("else_", "else"), ("default", "default"), ("parallel", "parallel")):
                children = getattr(node, field)
                if children:
                    commands(children, f"{command_origin}.{alias}", item_profile, bindings)
            if node.spawn_item is not None:
                commands(node.do, f"{command_origin}.do", node.spawn_item, bindings.in_loop(item=True))
            if node.for_each is not None:
                # A member loop rebinds target to the selected object.
                _, path = split_collection_path(node.for_each)
                member = path in collection_paths
                commands(node.do, f"{command_origin}.do", None if member else item_profile, bindings.in_loop(item=member))
            if node.delay is not None:
                commands(node.delay_do, f"{command_origin}.do", item_profile, bindings)
            for case_index, case in enumerate(node.cases):
                commands(case.do, f"{command_origin}.cases[{case_index}].do", item_profile, bindings)

    for variable in raw.variables.declarations:
        if variable.expression is not None:
            check(variable, f"{variable_location_key(variable.item_profile, variable.id)}:expression")
    for action_index, action in enumerate(raw.actions.actions.custom_actions):
        for write_index, write in enumerate(action.writes):
            check_authored(registry.get(write.variable_id), f"actions:{action.name}:writes[{write_index}]")
        commands(action.commands, f"actions:custom_actions[{action_index}].commands", None, CUSTOM_ACTION_BINDINGS)
    for level in raw.levels.values():
        if level.rules is None:
            continue
        for rule in level.rules.rules:
            for write_index, rule_write in enumerate(rule.writes):
                check_authored(registry.get(rule_write.variable_id), f"levels/{level.name}/rules:{rule.id}:writes[{write_index}]")
    for level in raw.levels.values():
        for index, affordance in enumerate(level.affordances.affordances):
            for stage, pipeline in affordance.interactions.items():
                commands(pipeline, f"levels/{level.name}/affordances:affordances[{index}].interactions.{stage}", None, AFFORDANCE_BINDINGS)
    if raw.effects is not None:
        for index, effect in enumerate(raw.effects.effect_definitions):
            for stage in ("on_spawn", "on_tick", "on_despawn", "on_interrupt"):
                commands(getattr(effect, stage), f"effects:effect_definitions[{index}].{stage}", None, _effect_bindings(effect.scope))
    if raw.items is not None:
        for index, item in enumerate(raw.items.item_types):
            for program_name, nodes in item.programs.items():
                commands(nodes, f"items:item_types[{index}].programs.{program_name}", item.item_profile, ITEM_BINDINGS)
    errors.check_and_raise()
