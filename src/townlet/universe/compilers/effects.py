"""Effects-domain compiler boundary."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from pyparsing import ParseBaseException

from townlet.config.actions_config import CustomActionConfig
from townlet.config.affordances_config import AffordanceParamConfig
from townlet.config.effects_config import CommandConfig, EffectsConfig, EffectScope
from townlet.config.items_config import ItemsCatalogConfig
from townlet.config.variables_config import VariableDeclaration
from townlet.effects.catalog import CompiledEffect, EffectCatalog
from townlet.effects.compiler import CommandCompileError, CommandCompiler, link_parallel
from townlet.effects.programs import CompiledAffordance, CompiledItemType, CompiledObjectAction, ItemCatalogProgram, LevelInteractions
from townlet.effects.schema import CommandNode
from townlet.effects.sites import CommandSite
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError, CompilationMessage
from townlet.universe.source_map import SourceMap, locate
from townlet.universe.stages import CompilationStage
from townlet.vfs.collections import CollectionSpec
from townlet.vfs.namespace import (
    AFFORDANCE_PIPELINE,
    INTERACTION_PIPELINE,
    CommandSymbols,
    ExpressionSource,
    ItemBinding,
    Namespace,
    ReadContext,
)
from townlet.vfs.profiles import CompiledItemProfile
from townlet.vfs.schema import VariableDef
from townlet.world.expression.checked import Expr
from townlet.world.expression.type_checker import TypeCheckError

if TYPE_CHECKING:
    from townlet.universe.compiled import CompiledVFSProfiles


class EffectCompileError(Exception):
    """An effect definition failed to compile.

    ``effect_id`` names the effect; ``origin`` is the refused command's positional
    source-map key (``effects:effect_definitions[2].on_tick[1].then[0]``), so the
    diagnostic is located at the command, nested ones included.
    """

    def __init__(self, effect_id: str, origin: str, message: str) -> None:
        super().__init__(message)
        self.effect_id = effect_id
        self.origin = origin


EFFECT_HOOKS = ("on_spawn", "on_tick", "on_despawn", "on_interrupt")


def effect_key(position: int, hook: str) -> str:
    return f"effects:effect_definitions[{position}].{hook}"


def affordance_key(level: str, position: int, hook: str) -> str:
    return f"levels/{level}/affordances:affordances[{position}].interactions.{hook}"


def item_key(position: int, field: str) -> str:
    return f"items:item_types[{position}].programs.{field}"


def custom_action_key(name: str) -> str:
    """A custom action's list is keyed by the action's name, as its other operands are, so the
    actions family identity reads it where the action's ``when`` and ``writes`` are read."""
    return f"actions:{name}:commands"


def level_command_prefixes(level: str) -> tuple[str, ...]:
    """The command-tree key prefixes one level runs: its own affordances, and the pack's items
    and custom actions."""
    return ("items:", "actions:", f"levels/{level}/")


class EffectsCompiler:
    """Compile command pipelines (effects, affordance interactions, item interactions) against the one resolver."""

    def build_symbols(
        self,
        *,
        variables: Iterable[VariableDef | VariableDeclaration],
        collections: tuple[CollectionSpec, ...],
        compiled_vfs_profiles: CompiledVFSProfiles | None,
        expressions: Mapping[str, ExpressionSource],
        time_enabled: bool,
    ) -> CommandSymbols:
        """The namespace every command pipeline resolves against: a level's runtime roster, or the pack's declared roster."""
        item_profiles: Mapping[str, CompiledItemProfile] = {}
        if compiled_vfs_profiles is not None and compiled_vfs_profiles.item_profiles is not None:
            item_profiles = compiled_vfs_profiles.item_profiles
        return CommandSymbols(
            namespace=Namespace.of_registry(variables, item_profiles=item_profiles).with_collections(
                collections=collections, item_groups=tuple(item_profiles)
            ),
            expressions=expressions,
            time_enabled=time_enabled,
        )

    def effect_metadata(self, config: EffectsConfig | None) -> EffectCatalog | None:
        """Construct catalog metadata before lowering lifecycle commands."""
        if config is None:
            return None
        return EffectCatalog(
            effects={
                definition.id: CompiledEffect(
                    id=definition.id,
                    scope=definition.scope.value,
                    duration=definition.duration,
                    reapply_policy=definition.reapply_policy.value,
                    observable=definition.observable,
                    subject_disclosure=definition.subject_disclosure,
                    on_spawn=[],
                    on_tick=[],
                    on_despawn=[],
                    on_interrupt=[],
                )
                for definition in config.effect_definitions
            },
            max_active_effects=None if config.max_active_effects is None else dict(config.max_active_effects),
        )

    def lower_catalog(
        self,
        metadata: EffectCatalog | None,
        symbols: CommandSymbols,
        checked: Mapping[str, Expr],
        commands: Mapping[str, tuple[CommandNode, ...]],
    ) -> EffectCatalog | None:
        """Use the same lowering for a resolved declaration and its artifact."""
        if metadata is None:
            return None
        effects = {}
        for position, effect in enumerate(metadata.effects.values()):
            compiler = CommandCompiler.for_effect_scope(
                symbols.namespace, scope=EffectScope(effect.scope), time_enabled=symbols.time_enabled, expressions=symbols.expressions
            ).using_checked(checked)
            duration_program = None
            if isinstance(effect.duration, str):
                origin = effect_key(position, "duration")
                try:
                    duration_program = compiler.compile_duration(effect.duration, origin, effect.id)
                except (TypeCheckError, ValueError) as exc:
                    raise EffectCompileError(effect.id, origin, f"Effect {effect.id!r} duration: {exc}") from exc
            programs: dict[str, list[CommandNode]] = {}
            for hook in EFFECT_HOOKS:
                compiler.begin_pipeline("effect", effect.id, hook)
                lowered: list[CommandNode] = []
                programs[hook] = lowered
                key = effect_key(position, hook)
                binding = compiler.context
                for index, node in enumerate(commands[key]):
                    origin = f"{key}[{index}]"
                    try:
                        program = compiler.lower_at(node, origin, binding)
                        binding = compiler.binding_after(node, binding, origin)
                    except (TypeCheckError, ValueError) as exc:
                        suffix = exc.suffix if isinstance(exc, CommandCompileError) else ""
                        raise EffectCompileError(
                            effect.id, origin + suffix, f"Effect '{effect.id}' failed to compile at {hook}[{index}]{suffix}: {exc}"
                        ) from exc
                    lowered.append(program)
            effects[effect.id] = replace(
                effect,
                duration_program=duration_program,
                on_spawn=programs["on_spawn"],
                on_tick=programs["on_tick"],
                on_despawn=programs["on_despawn"],
                on_interrupt=programs["on_interrupt"],
            )
        catalog = EffectCatalog(effects=effects, max_active_effects=metadata.max_active_effects)
        # Resolve forward calls and conditional cycles only after every hook
        # and duration has a checked, inlined program.
        for position, effect in enumerate(effects.values()):
            for hook in EFFECT_HOOKS:
                commands_for_hook: list[CommandNode] = getattr(effect, hook)
                for index, node in enumerate(commands_for_hook):
                    try:
                        commands_for_hook[index] = link_parallel(
                            node, catalog, owner=effect.id, item_bound=effect.scope == EffectScope.ITEM.value
                        )
                    except CommandCompileError as exc:
                        origin = f"{effect_key(position, hook)}[{index}]{exc.suffix}"
                        raise EffectCompileError(effect.id, origin, f"Effect '{effect.id}' at {hook}[{index}]{exc.suffix}: {exc}") from exc
        return catalog

    def lower_interactions(
        self,
        level_name: str,
        affordances: Sequence[AffordanceParamConfig],
        items: ItemsCatalogConfig | None,
        custom_actions: Sequence[CustomActionConfig],
        symbols: CommandSymbols,
        *,
        source_map: SourceMap | None,
        checked: Mapping[str, Expr],
        commands: Mapping[str, tuple[CommandNode, ...]],
        catalog: EffectCatalog | None = None,
    ) -> LevelInteractions:
        """Lower every checked pipeline once and keep nested refusals at their authored positions."""
        programs: dict[str, list[CommandNode]] = {}
        issues: list[CompilationMessage] = []
        for pipeline in interaction_pipelines(level_name, affordances, items, custom_actions):
            compiler = CommandCompiler(
                symbols.namespace, context=pipeline.context, time_enabled=symbols.time_enabled, expressions=symbols.expressions
            )
            compiler.using_checked(checked)
            compiler.begin_pipeline(pipeline.label)
            lowered: list[CommandNode] = []
            programs[pipeline.location] = lowered
            binding = compiler.context
            for index, command in enumerate(commands[pipeline.location]):
                suffix = ""
                try:
                    node = compiler.lower_at(command, f"{pipeline.location}[{index}]", binding)
                    lowered.append(link_parallel(node, catalog, owner=None, item_bound=binding.item is not None))
                    binding = compiler.binding_after(command, binding, f"{pipeline.location}[{index}]")
                except CommandCompileError as exc:
                    suffix = exc.suffix
                    message = str(exc)
                except (TypeCheckError, ValueError, ParseBaseException) as exc:
                    message = str(exc)
                else:
                    continue
                issues.append(
                    CompilationMessage(
                        code=ErrorCode.EFFECT_COMPILE,
                        message=f"{pipeline.label}[{index}]{suffix}: {message}",
                        location=locate(source_map, f"{pipeline.location}[{index}]{suffix}"),
                    )
                )
        if issues:
            raise CompilationError(CompilationStage.LEVELS.label, issues)

        def affordance_hook(position: int, hook: str) -> list[CommandNode]:
            key = affordance_key(level_name, position, hook)
            return programs[key] if key in programs else []

        affordance_programs = {
            affordance.name: CompiledAffordance(
                on_start=affordance_hook(position, "on_start"),
                per_tick=affordance_hook(position, "per_tick"),
                on_completion=affordance_hook(position, "on_completion"),
            )
            for position, affordance in enumerate(affordances)
        }
        item_programs = []
        for position, item in enumerate(() if items is None else items.item_types):
            item_programs.append(
                CompiledItemType(
                    id=item.id,
                    item_profile=item.item_profile,
                    capacity=item.capacity,
                    duration=item.duration,
                    cooldown=item.cooldown,
                    name=item.name,
                    icon=item.icon,
                    programs={name: programs[item_key(position, name)] for name in item.programs},
                )
            )
        item_catalog = None
        if items is not None:
            item_catalog = ItemCatalogProgram(
                item_types=tuple(item_programs),
                max_items_in_world=items.max_items_in_world,
                arena_capacity=items.arena_capacity,
                collections=items.collections,
                projection=items.projection,
                actions=tuple(
                    CompiledObjectAction(action.name, action.source, checked[f"items:actions[{index}].where"], action.run)
                    for index, action in enumerate(items.actions)
                ),
            )
        custom_action_programs = {action.name: programs[custom_action_key(action.name)] for action in custom_actions}
        return LevelInteractions(affordance_programs, item_catalog, custom_action_programs)


@dataclass(frozen=True)
class InteractionPipeline:
    """One authored interaction pipeline: a readable label, its positional source-map key, its read context."""

    label: str
    location: str
    context: ReadContext
    commands: list[CommandConfig]
    site: CommandSite


def interaction_pipelines(
    level_name: str,
    affordances: Sequence[AffordanceParamConfig],
    items: ItemsCatalogConfig | None,
    custom_actions: Sequence[CustomActionConfig],
) -> list[InteractionPipeline]:
    """Every authored interaction pipeline of one level.

    An item interaction is bound to its item type's static profile (``item.<x>`` reads
    that profile's state only); an affordance interaction and a custom action's list are bound
    to no item. A custom action's list reads like an item's: the acting agent's world, no item.
    """
    pipelines: list[InteractionPipeline] = []
    for action in custom_actions:
        pipelines.append(
            InteractionPipeline(
                label=f"actions:{action.name}:commands",
                location=custom_action_key(action.name),
                context=INTERACTION_PIPELINE,
                commands=list(action.commands),
                site=CommandSite.CUSTOM_ACTION,
            )
        )
    for position, affordance in enumerate(affordances):
        for stage, commands in affordance.interactions.items():
            pipelines.append(
                InteractionPipeline(
                    label=f"levels/{level_name}/affordances:{affordance.name}:{stage}",
                    location=affordance_key(level_name, position, stage),
                    context=AFFORDANCE_PIPELINE,
                    commands=list(commands),
                    site=CommandSite.AFFORDANCE,
                )
            )
    if items is not None:
        for position, item in enumerate(items.item_types):
            context = INTERACTION_PIPELINE.with_item(ItemBinding.of_profile(item.item_profile))
            for name, program in item.programs.items():
                pipelines.append(
                    InteractionPipeline(
                        label=f"items:{item.id}:{name}",
                        location=item_key(position, name),
                        context=context,
                        commands=list(program),
                        site=CommandSite.ITEM,
                    )
                )
    return pipelines
