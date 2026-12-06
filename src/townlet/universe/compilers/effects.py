"""Effects-domain compiler boundary."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from pyparsing import ParseBaseException

from townlet.config.affordances_v2_config import AffordanceParamConfig
from townlet.config.effects_config import CommandConfig, EffectsConfig, EffectScope
from townlet.config.items_config import ItemsCatalogConfig
from townlet.effects.catalog import CompiledEffect, EffectCatalog
from townlet.effects.compiler import CommandCompileError, CommandCompiler
from townlet.effects.programs import CompiledAffordance, CompiledItemType, ItemCatalogProgram, LevelInteractions
from townlet.effects.schema import CommandNode
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError, CompilationMessage
from townlet.universe.source_map import SourceMap, locate
from townlet.vfs.namespace import INTERACTION_PIPELINE, CommandSymbols, ExpressionSource, ItemBinding, Namespace, ReadContext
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
ITEM_HOOKS = ("on_pickup", "on_use", "on_drop")


def effect_key(position: int, hook: str) -> str:
    return f"effects:effect_definitions[{position}].{hook}"


def affordance_key(level: str, position: int, hook: str) -> str:
    return f"levels/{level}/affordances:affordances[{position}].interactions.{hook}"


def item_key(position: int, field: str) -> str:
    return f"items:item_types[{position}].interactions.{field}"


class EffectsCompiler:
    """Compile command pipelines (effects, affordance interactions, item interactions) against the one resolver."""

    def build_symbols(
        self,
        *,
        variables: Iterable[VariableDef],
        meter_names: Iterable[str],
        compiled_vfs_profiles: CompiledVFSProfiles | None,
        expressions: Mapping[str, ExpressionSource],
        time_enabled: bool,
    ) -> CommandSymbols:
        """The namespace every command pipeline resolves against, built from the runtime roster."""
        item_profiles: Mapping[str, CompiledItemProfile] = {}
        if compiled_vfs_profiles is not None and compiled_vfs_profiles.item_profiles is not None:
            item_profiles = compiled_vfs_profiles.item_profiles
        return CommandSymbols(
            namespace=Namespace.of_registry(variables, meters=meter_names, item_profiles=item_profiles),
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
            programs: dict[str, list[CommandNode]] = {}
            for hook in EFFECT_HOOKS:
                lowered: list[CommandNode] = []
                programs[hook] = lowered
                key = effect_key(position, hook)
                for index, node in enumerate(commands[key]):
                    origin = f"{key}[{index}]"
                    try:
                        program = compiler.compile_at(node, origin)
                    except (TypeCheckError, ValueError) as exc:
                        suffix = exc.suffix if isinstance(exc, CommandCompileError) else ""
                        raise EffectCompileError(
                            effect.id, origin + suffix, f"Effect '{effect.id}' failed to compile at {hook}[{index}]{suffix}: {exc}"
                        ) from exc
                    lowered.append(program)
            effects[effect.id] = replace(
                effect,
                on_spawn=programs["on_spawn"],
                on_tick=programs["on_tick"],
                on_despawn=programs["on_despawn"],
                on_interrupt=programs["on_interrupt"],
            )
        return EffectCatalog(effects=effects, max_active_effects=metadata.max_active_effects)

    def lower_interactions(
        self,
        level_name: str,
        affordances: Sequence[AffordanceParamConfig],
        items: ItemsCatalogConfig | None,
        symbols: CommandSymbols,
        *,
        source_map: SourceMap | None,
        checked: Mapping[str, Expr],
        commands: Mapping[str, tuple[CommandNode, ...]],
    ) -> LevelInteractions:
        """Lower every checked pipeline once and keep nested refusals at their authored positions."""
        programs: dict[str, list[CommandNode]] = {}
        issues: list[CompilationMessage] = []
        for pipeline in interaction_pipelines(level_name, affordances, items):
            compiler = CommandCompiler(
                symbols.namespace, context=pipeline.context, time_enabled=symbols.time_enabled, expressions=symbols.expressions
            )
            compiler.using_checked(checked)
            lowered: list[CommandNode] = []
            programs[pipeline.location] = lowered
            for index, command in enumerate(commands[pipeline.location]):
                suffix = ""
                try:
                    lowered.append(compiler.compile_at(command, f"{pipeline.location}[{index}]"))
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
            raise CompilationError("Interaction pipelines", issues)

        def affordance_hook(position: int, hook: str) -> list[CommandNode]:
            key = affordance_key(level_name, position, hook)
            return programs[key] if key in programs else []

        affordance_programs = {
            affordance.name: CompiledAffordance(
                on_start=affordance_hook(position, "on_start"),
                per_tick=affordance_hook(position, "per_tick"),
                on_completion=affordance_hook(position, "on_completion"),
                on_early_exit=affordance_hook(position, "on_early_exit"),
                on_failure=affordance_hook(position, "on_failure"),
            )
            for position, affordance in enumerate(affordances)
        }
        item_programs = []
        for position, item in enumerate(() if items is None else items.item_types):
            item_programs.append(
                CompiledItemType(
                    id=item.id,
                    vfs_profile=item.vfs_profile,
                    duration=item.duration,
                    cooldown=item.cooldown,
                    name=item.name,
                    icon=item.icon,
                    tags=tuple(item.tags),
                    exclusive=item.exclusive,
                    compiled_on_pickup=programs[item_key(position, "on_pickup")],
                    compiled_on_use=programs[item_key(position, "on_use")],
                    compiled_on_drop=programs[item_key(position, "on_drop")],
                    compiled_local_commands={
                        verb.name: programs[item_key(position, f"local_commands[{index}].effects")]
                        for index, verb in enumerate(item.interactions.local_commands)
                    },
                    compiled_inventory_commands={
                        verb.name: programs[item_key(position, f"inventory_commands[{index}].effects")]
                        for index, verb in enumerate(item.interactions.inventory_commands)
                    },
                )
            )
        item_catalog = (
            None if items is None else ItemCatalogProgram(tuple(item_programs), items.max_items_in_world, items.max_items_per_agent)
        )
        return LevelInteractions(affordance_programs, item_catalog)


@dataclass(frozen=True)
class InteractionPipeline:
    """One authored interaction pipeline: a readable label, its positional source-map key, its read context."""

    label: str
    location: str
    context: ReadContext
    commands: list[CommandConfig]


def interaction_pipelines(
    level_name: str, affordances: Sequence[AffordanceParamConfig], items: ItemsCatalogConfig | None
) -> list[InteractionPipeline]:
    """Every authored interaction pipeline of one level.

    An item interaction is bound to its item type's static profile (``item.<x>`` reads
    that profile's state only); an affordance interaction is bound to no item.
    """
    pipelines: list[InteractionPipeline] = []
    for position, affordance in enumerate(affordances):
        for stage, commands in affordance.interactions.items():
            pipelines.append(
                InteractionPipeline(
                    label=f"levels/{level_name}/affordances:{affordance.name}:{stage}",
                    location=affordance_key(level_name, position, stage),
                    context=INTERACTION_PIPELINE,
                    commands=list(commands),
                )
            )
    if items is not None:
        for position, item in enumerate(items.item_types):
            context = INTERACTION_PIPELINE.with_item(ItemBinding.of_profile(item.vfs_profile))
            for stage in ITEM_HOOKS:
                pipelines.append(
                    InteractionPipeline(
                        label=f"items:{item.id}:{stage}",
                        location=item_key(position, stage),
                        context=context,
                        commands=[CommandConfig.model_validate(command) for command in getattr(item.interactions, stage)],
                    )
                )
            for stage in ("local_commands", "inventory_commands"):
                for verb_position, verb in enumerate(getattr(item.interactions, stage)):
                    pipelines.append(
                        InteractionPipeline(
                            label=f"items:{item.id}:{stage}:{verb.name}",
                            location=item_key(position, f"{stage}[{verb_position}].effects"),
                            context=context,
                            commands=[CommandConfig.model_validate(command) for command in verb.effects],
                        )
                    )
    return pipelines
