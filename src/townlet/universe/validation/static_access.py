"""Source-aware validation of authored writes and effect spawns."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Literal

from townlet.config.effects_config import CommandConfig, EffectScope
from townlet.config.variables_config import VariableDeclaration
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationErrorCollector
from townlet.universe.raw_configs_v21 import RawConfigsV21
from townlet.universe.source_map import SourceMap, locate, variable_location_key
from townlet.universe.stages import CompilationStage
from townlet.vfs.schema import VariableScope
from townlet.world.expression.references import ENTITY_SELF, ENTITY_TARGET, ReferenceKind, parse_reference

EntityKind = Literal["agent", "item"]

_SCOPE_KIND: dict[EffectScope, EntityKind] = {EffectScope.AGENT: "agent", EffectScope.ITEM: "item"}
"""The entity an effect of this scope attaches to. A global or affordance effect lives in the
spawning world, whichever bound entity its target names."""

_REFERENCE_KIND: dict[str, EntityKind] = {"agent_ref": "agent", "item_ref": "item"}

_POSITION_ENTITY: dict[str, str] = {ENTITY_SELF: ENTITY_SELF, ENTITY_TARGET: ENTITY_TARGET, "random": ENTITY_SELF}
"""The entity a ``spawn_item`` position places from: ``random`` steps from self (``CommandExecutor._execute_spawn_item``)."""

_SELF_INDEXED_COLLECTIONS = frozenset({"inventory_items"})
"""Collections resolved from ``self`` as an agent row (``effects/collections.py``)."""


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

    def in_loop(self, collection: str) -> EntityBindings:
        """A ``for_each`` body: ``target`` is the element (an item for ``inventory_items``, else an agent)."""
        if collection == "inventory_items":
            return replace(self, target_kind="item", target_is="the loop's item")
        return replace(self, target_kind="agent", target_is="the loop's agent")


_NO_ENTITY = "bound to no entity"


def _effect_bindings(scope: EffectScope) -> EntityBindings:
    kind = _SCOPE_KIND.get(scope)
    pipeline = f"{'an' if scope.value[0] in 'aeiou' else 'a'} {scope.value}-scoped effect"
    if kind is None:
        return EntityBindings(pipeline, None, _NO_ENTITY, None, _NO_ENTITY)
    return EntityBindings(pipeline, kind, f"the effect's {kind}", kind, f"the effect's {kind}")


AFFORDANCE_BINDINGS = EntityBindings("an affordance interaction", None, _NO_ENTITY, "agent", "the interacting agent")
ITEM_BINDINGS = EntityBindings("an item interaction", "item", "the item", "agent", "the acting agent")
CUSTOM_ACTION_BINDINGS = EntityBindings("a custom action", None, _NO_ENTITY, "agent", "the acting agent")


def validate_static_write_targets(raw: RawConfigsV21, source_map: SourceMap | None, target_types: Mapping[str, str]) -> None:
    """Refuse known denied writes and wrong-entity references independent of runtime branch selection.

    Refusals cite the authored site: an undeclared effect id, a target that denies the
    engine write, or a target that carries an ``expression``. Profile evaluation
    recomputes an expression variable after every authored write, so a write to one
    would be silently discarded; the second refusal also names the declaration.

    ``self`` and ``target`` name what the pipeline binds (``EntityBindings``): in an item
    interaction ``self`` is the item and ``target`` the acting agent. A ``spawn_effect`` whose
    target names an entity of another kind than the effect's scope attaches (an agent-scoped
    effect on the item's arena row), a ``spawn_item`` position or a self-indexed collection
    naming an entity the pipeline does not bind, is refused at the command, naming the spelling
    that binds the right entity. ``target_types`` is the checked type of every expression spawn
    target by its authored key; an ``agent_ref`` or ``item_ref`` target is held to the same rule.

    An item hook's ``item.<x>`` targets have a known qualified profile. An item-scoped
    effect's or an inventory loop's ``item.<x>`` is authorized by the runtime, because
    its item is selected dynamically.
    """
    errors = CompilationErrorCollector(stage=CompilationStage.RESOLVE.label)
    registry = {v.id: v for v in raw.variables.declarations if v.scope != VariableScope.ITEM}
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

    def check_authored(variable: VariableDeclaration | None, origin: str) -> None:
        """An authored write (action, transition rule, command pipeline): authorized, and not expression-owned."""
        check(variable, origin)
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
        elif item_profile is not None and bindings.target_kind != "item":
            check_authored(items.get((item_profile, reference.name)), origin)
        # Otherwise the bound item (an item-scoped effect's, an inventory loop's) is selected dynamically.

    def refuse(origin: str, field: str, code: ErrorCode, message: str) -> None:
        errors.add(f"{origin}: {message}", code=code, location=locate(source_map, f"{origin}.{field}"))

    def check_spawn_target(node: CommandConfig, origin: str, bindings: EntityBindings) -> None:
        effect_id, target = node.spawn_effect, node.target
        if effect_id is None or target is None or effect_id not in effect_scopes:
            return
        scope = effect_scopes[effect_id]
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
        if spelling is None:
            remedy = f"Nothing in {bindings.pipeline} names {needed} to spawn it on."
        else:
            remedy = f'Write target: "{spelling}" to spawn it on {bindings.describe(spelling)}.'
        refuse(
            origin,
            "target",
            ErrorCode.EFFECT_SPAWN_TARGET,
            f"spawn_effect {effect_id!r} is {scope.value}-scoped and {attaches}, but {described}. {remedy}",
        )

    def check_spawn_position(node: CommandConfig, origin: str, bindings: EntityBindings) -> None:
        if node.spawn_item is None or node.position not in _POSITION_ENTITY:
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
            f"spawn_item position {node.position!r} is placed from '{name}', which names no entity in {bindings.pipeline}. {remedy}",
        )

    def check_collection(node: CommandConfig, origin: str, bindings: EntityBindings) -> None:
        if node.for_each not in _SELF_INDEXED_COLLECTIONS or bindings.self_kind == "agent":
            return
        refuse(
            origin,
            "for_each",
            ErrorCode.COMMAND_ENTITY,
            f"for_each {node.for_each!r} is resolved from self as an agent, but self is {bindings.self_is} in " f"{bindings.pipeline}.",
        )

    def commands(nodes: Iterable[CommandConfig], origin: str, item_profile: str | None, bindings: EntityBindings) -> None:
        for index, node in enumerate(nodes):
            command_origin = f"{origin}[{index}]"
            if node.spawn_effect is not None:
                if node.spawn_effect not in effect_scopes:
                    errors.add(
                        f"{command_origin}: spawn_effect references unknown id {node.spawn_effect!r}. "
                        f"Declared effect ids: {sorted(effect_scopes)}.",
                        code=ErrorCode.EFFECT_SPAWN_UNKNOWN,
                        location=locate(source_map, f"{command_origin}.spawn_effect"),
                    )
                elif (scope := effect_scopes[node.spawn_effect].value) in zero_capacity:
                    errors.add(
                        f"max_active_effects.{scope} is zero, so spawn_effect {node.spawn_effect!r} at "
                        f"{locate(source_map, f'{command_origin}.spawn_effect')} can never succeed.",
                        code=ErrorCode.EFFECT_SPAWN_CAPACITY,
                        location=locate(source_map, f"effects:max_active_effects.{scope}"),
                    )
                check_spawn_target(node, command_origin, bindings)
            check_spawn_position(node, command_origin, bindings)
            check_collection(node, command_origin, bindings)
            for path in (node.modify, node.store_in):
                if path is not None:
                    check_path(path, command_origin, item_profile, bindings)
            for field, alias in (("then", "then"), ("else_", "else"), ("default", "default"), ("parallel", "parallel")):
                children = getattr(node, field)
                if children:
                    commands(children, f"{command_origin}.{alias}", item_profile, bindings)
            if node.for_each is not None:
                # The executor rebinds only target when entering a loop: inventory_items
                # elements are items (instance/profile resolved at runtime), every other
                # collection yields agents.
                commands(node.do, f"{command_origin}.do", item_profile, bindings.in_loop(node.for_each))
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
            prefix = f"items:item_types[{index}].interactions"
            for stage in ("on_pickup", "on_use", "on_drop"):
                nodes = [CommandConfig.model_validate(command) for command in getattr(item.interactions, stage)]
                commands(nodes, f"{prefix}.{stage}", item.item_profile, ITEM_BINDINGS)
            for stage in ("local_commands", "inventory_commands"):
                for verb_index, verb in enumerate(getattr(item.interactions, stage)):
                    nodes = [CommandConfig.model_validate(command) for command in verb.effects]
                    commands(nodes, f"{prefix}.{stage}[{verb_index}].effects", item.item_profile, ITEM_BINDINGS)
    errors.check_and_raise()
