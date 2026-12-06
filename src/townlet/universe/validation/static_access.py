"""Source-aware validation of authored writes and effect spawns."""

from collections.abc import Iterable

from townlet.config.effects_config import CommandConfig, EffectScope
from townlet.config.variables_config import VariableDeclaration
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationErrorCollector
from townlet.universe.raw_configs_v21 import RawConfigsV21
from townlet.universe.source_map import SourceMap, locate, variable_location_key
from townlet.vfs.schema import VariableScope
from townlet.world.expression.references import ReferenceKind, parse_reference


def validate_static_write_targets(raw: RawConfigsV21, source_map: SourceMap | None) -> None:
    """Refuse known denied writes independent of runtime branch selection.

    Refusals cite the authored site: an undeclared effect id, a target that denies the
    engine write, or a target that carries an ``expression``. Profile evaluation
    recomputes an expression variable after every authored write, so a write to one
    would be silently discarded; the second refusal also names the declaration.

    An item hook's ``item.<x>`` targets have a known qualified profile. An item-scoped
    effect's or an inventory loop's ``item.<x>`` is authorized by the runtime, because
    its item is selected dynamically.
    """
    errors = CompilationErrorCollector(stage="Static write authorization")
    registry = {v.id: v for v in raw.variables.declarations if v.scope != VariableScope.ITEM}
    items = {(v.profile, v.id): v for v in raw.variables.declarations if v.scope == VariableScope.ITEM}
    effect_ids: set[str] = set()
    if raw.effects is not None:
        effect_ids = {effect.id for effect in raw.effects.effect_definitions}

    def identity(variable: VariableDeclaration) -> str:
        return f"{variable.profile}:{variable.id}" if variable.profile is not None else variable.id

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
            declared_at = locate(source_map, variable_location_key(variable.profile, variable.id))
            errors.add(
                f"{origin} writes variable '{identity(variable)}', which is computed by its expression "
                f"'{variable.expression}' (declared at {declared_at}). Profile evaluation recomputes it after every "
                f"write, so this write would be silently discarded. Write one of the expression's inputs, or declare "
                f"the variable without an expression.",
                code=ErrorCode.UAC_STATIC_WRITE,
                location=locate(source_map, origin),
            )

    def check_path(path: str, origin: str, item_profile: str | None, self_is_item: bool, target_is_item: bool) -> None:
        reference = parse_reference(path)
        if reference is None or reference.kind == ReferenceKind.METER:
            return  # A non-spelling refuses when the pipeline compiles; a meter is no registry variable.
        if reference.kind == ReferenceKind.NAME:
            check_authored(registry.get(reference.name), origin)
        elif item_profile is not None and not target_is_item:
            check_authored(items.get((item_profile, reference.name)), origin)
        # Otherwise the bound item (an item-scoped effect's, an inventory loop's) is selected dynamically.

    def commands(nodes: Iterable[CommandConfig], origin: str, item_profile: str | None, self_is_item: bool, target_is_item: bool) -> None:
        for index, node in enumerate(nodes):
            command_origin = f"{origin}[{index}]"
            if node.spawn_effect is not None:
                if node.spawn_effect not in effect_ids:
                    errors.add(
                        f"{command_origin}: spawn_effect references unknown id {node.spawn_effect!r}. "
                        f"Declared effect ids: {sorted(effect_ids)}.",
                        code=ErrorCode.EFFECT_SPAWN_UNKNOWN,
                        location=locate(source_map, f"{command_origin}.spawn_effect"),
                    )
            for path in (node.modify, node.store_in):
                if path is not None:
                    check_path(path, command_origin, item_profile, self_is_item, target_is_item)
            for field, alias in (("then", "then"), ("else_", "else"), ("default", "default"), ("parallel", "parallel")):
                children = getattr(node, field)
                if children:
                    commands(children, f"{command_origin}.{alias}", item_profile, self_is_item, target_is_item)
            if node.for_each is not None:
                # The executor changes only target_is_item when entering a loop.
                # inventory_items resolves instance/profile at runtime; all other
                # existing collection paths yield ordinary agent targets.
                commands(node.do, f"{command_origin}.do", item_profile, self_is_item, node.for_each == "inventory_items")
            if node.delay is not None:
                commands(node.delay_do, f"{command_origin}.do", item_profile, self_is_item, target_is_item)
            for case_index, case in enumerate(node.cases):
                commands(case.do, f"{command_origin}.cases[{case_index}].do", item_profile, self_is_item, target_is_item)

    for variable in raw.variables.declarations:
        if variable.expression is not None:
            check(variable, f"{variable_location_key(variable.profile, variable.id)}:expression")
    for action in raw.actions.actions.custom_actions:
        for write_index, write in enumerate(action.writes):
            check_authored(registry.get(write.variable_id), f"actions:{action.name}:writes[{write_index}]")
    for rule in raw.transition_rules:
        # These are lowered typed declarations, with explicit nulls removed by
        # RawConfigsV21. Validate the required projection instead of reparsing
        # it as an author DTO or inventing missing behavioral fields.
        writes = rule["writes"]
        if not isinstance(writes, tuple | list):
            raise TypeError("Lowered transition rule requires a write sequence")
        for write_index, rule_write in enumerate(writes):
            if not isinstance(rule_write, dict) or not isinstance(rule_write["variable_id"], str):
                raise TypeError("Lowered transition-rule write requires an explicit variable_id string")
            check_authored(registry.get(rule_write["variable_id"]), f"transition_rules:{rule['id']}:writes[{write_index}]")
    for level in raw.levels.values():
        for index, affordance in enumerate(level.affordances.affordances):
            for stage, pipeline in affordance.interactions.items():
                commands(pipeline, f"levels/{level.name}/affordances:affordances[{index}].interactions.{stage}", None, False, False)
    if raw.effects is not None:
        for index, effect in enumerate(raw.effects.effect_definitions):
            for stage in ("on_spawn", "on_tick", "on_despawn", "on_interrupt"):
                commands(
                    getattr(effect, stage),
                    f"effects:effect_definitions[{index}].{stage}",
                    None,
                    effect.scope == EffectScope.ITEM,
                    effect.scope == EffectScope.ITEM,
                )
    if raw.items is not None:
        for index, item in enumerate(raw.items.item_types):
            prefix = f"items:item_types[{index}].interactions"
            for stage in ("on_pickup", "on_use", "on_drop"):
                nodes = [CommandConfig.model_validate(command) for command in getattr(item.interactions, stage)]
                commands(nodes, f"{prefix}.{stage}", item.vfs_profile, True, False)
            for stage in ("local_commands", "inventory_commands"):
                for verb_index, verb in enumerate(getattr(item.interactions, stage)):
                    nodes = [CommandConfig.model_validate(command) for command in verb.effects]
                    commands(nodes, f"{prefix}.{stage}[{verb_index}].effects", item.vfs_profile, True, False)
    errors.check_and_raise()
