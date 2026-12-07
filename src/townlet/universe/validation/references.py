"""Symbol registration and reference-resolution passes."""

from __future__ import annotations

from pathlib import Path

from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError, CompilationErrorCollector, CompilationMessage
from townlet.universe.raw_configs_v21 import RawConfigsV21
from townlet.universe.source_map import SourceMap, locate, variable_location_key
from townlet.universe.stages import CompilationStage
from townlet.universe.symbol_table import UniverseSymbolTable


def build_symbol_table(raw: RawConfigsV21, source_map: SourceMap | None = None) -> UniverseSymbolTable:
    """Collect all named v2.1 entities into a symbol table."""
    errors = CompilationErrorCollector(stage=CompilationStage.SYMBOLS.label)
    table = UniverseSymbolTable()

    def _register(register_fn, payload, location_key: str | None = None) -> None:
        try:
            register_fn(payload)
        except CompilationError as exc:
            location = locate(source_map, location_key) if location_key else None
            errors.extend(
                issue if issue.location else CompilationMessage(code=issue.code, message=issue.message, location=location)
                for issue in exc.issues
            )

    env = raw.environment.environment
    for meter in env.meters:
        _register(table.register_meter, meter, f"environment:{meter.name}")

    for affordance in env.affordances:
        _register(table.register_affordance, affordance, f"environment:{affordance.name}")

    for variable in raw.variables.declarations:
        _register(table.register_variable, variable, variable_location_key(variable.profile, variable.id))

    for action in raw.actions.actions.custom_actions:
        _register(table.register_action, action, f"actions:{action.name}")

    if raw.items is not None:
        for item in raw.items.item_types:
            _register(table.register_item, item, f"items:{item.id}")

    _refuse_meter_variable_collisions(table, errors, source_map)

    errors.check_and_raise()
    return table


def _refuse_meter_variable_collisions(
    table: UniverseSymbolTable,
    errors: CompilationErrorCollector,
    source_map: SourceMap | None,
) -> None:
    """Refuse a non-item variable whose id is a meter name, citing both declarations.

    Meter bars and registry variables share one runtime state namespace: VTC
    programs merge ``bars_state`` into ``vfs_state`` by bare name, and a VFS
    expression ``energy`` reads the variable while a VTC expression ``energy``
    reads the bar. Item variables are profile-qualified and never enter that
    namespace, so ``register_variable`` keeps them apart and they are not checked.
    """
    for variable_id, variable in table.variables.items():
        if variable_id not in table.meters:
            continue
        meter_origin = locate(source_map, f"environment:{variable_id}")
        errors.add(
            CompilationMessage(
                code=ErrorCode.SYMBOL_METER_COLLISION,
                message=(
                    f"Variable '{variable_id}' ({variable.scope}) collides with the meter '{variable_id}' declared at "
                    f"{meter_origin}. Meter bars and variables share one state namespace; rename one of them."
                ),
                location=locate(source_map, variable_location_key(None, variable_id)),
            )
        )


def resolve_references(
    raw: RawConfigsV21,
    symbol_table: UniverseSymbolTable,
    experiment_dir: Path,
    source_map: SourceMap | None = None,
) -> None:
    """Resolve and validate symbolic references between loaded config DTOs."""
    errors = CompilationErrorCollector(stage=CompilationStage.RESOLVE.label)

    meter_names = set(symbol_table.meters.keys())
    item_ids = set(symbol_table.items.keys())

    if raw.items is not None:
        # An item type binds one declared item profile; the binding is a reference, resolved
        # here at the item type's `vfs_profile` line, not when stage 6 compiles the profiles.
        item_profiles = set(raw.variables.item_profiles)
        for position, item in enumerate(raw.items.item_types):
            if item.vfs_profile not in item_profiles:
                errors.add(
                    CompilationMessage(
                        code=ErrorCode.UAC_RES_ITEM,
                        message=(
                            f"Item type '{item.id}' binds vfs_profile '{item.vfs_profile}', which the pack's variables "
                            f"declaration does not declare (declared item profiles: {sorted(item_profiles)})."
                        ),
                        location=locate(source_map, f"items:item_types[{position}].vfs_profile", str(experiment_dir / "items")),
                    )
                )

    for level_name, level in raw.levels.items():
        level_dir = experiment_dir / "levels" / level_name

        for index, cascade in enumerate(level.bars.cascades):
            cascade_key = f"levels/{level_name}/bars:cascades[{index}]"
            if cascade.source not in meter_names:
                errors.add(
                    CompilationMessage(
                        code=ErrorCode.UAC_RES_CASCADE,
                        message=f"Cascade references unknown source meter '{cascade.source}'.",
                        location=locate(source_map, f"{cascade_key}.source", str(level_dir / "bars")),
                    )
                )
            if cascade.target not in meter_names:
                errors.add(
                    CompilationMessage(
                        code=ErrorCode.UAC_RES_CASCADE,
                        message=f"Cascade references unknown target meter '{cascade.target}'.",
                        location=locate(source_map, f"{cascade_key}.target", str(level_dir / "bars")),
                    )
                )

        # Interaction command paths resolve, or refuse naming the one spelling to write,
        # when stage 6 compiles every interaction pipeline (VFS round-2 S5).

        if level.items_appearance is not None:
            for rule in level.items_appearance.items:
                if rule.item_type not in item_ids:
                    errors.add(
                        CompilationMessage(
                            code=ErrorCode.UAC_RES_ITEM,
                            message=f"Item appearance references unknown item_type '{rule.item_type}'.",
                            location=locate(source_map, f"levels/{level_name}/items_appearance", str(level_dir / "items_appearance")),
                        )
                    )

    errors.check_and_raise()
