"""Symbol registration and reference-resolution passes."""

from __future__ import annotations

from pathlib import Path

from townlet.config.drive_as_code import DriveAsCodeConfig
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

    for cascade in env.cascade_graph:
        _register(table.register_cascade, cascade, f"environment:{cascade.source}->{cascade.target}")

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


def _locate_leaf(source_map: SourceMap | None, parent: str, leaf: str) -> str:
    """The exact child key that holds a refused reference (``parent.leaf``, or ``parent[i]`` for a
    ``[i]`` leaf), falling back to the parent key; a parent-only lookup points one line up
    whenever the reference is not the parent's first child."""
    if leaf.startswith("["):
        return locate(source_map, parent + leaf, locate(source_map, parent))
    return locate(source_map, f"{parent}.{leaf}", locate(source_map, parent))


def validate_dac_references(
    dac_config: DriveAsCodeConfig,
    symbol_table: UniverseSymbolTable,
    errors: CompilationErrorCollector,
    *,
    drive_location: str,
    deployed_affordances: frozenset[str],
    day_length: int | None,
    aspatial: bool,
    source_map: SourceMap | None = None,
) -> None:
    """Validate DAC references to bars, variables, and affordances.

    ``drive_location`` is the semantic identity of the level's drive declaration
    (e.g. ``levels/L1_full_observability/drive``), resolved through provenance.
    ``deployed_affordances`` is the level's ``curriculum.enabled_affordances`` and
    ``day_length`` the period of the level's running clock (None when it runs none),
    ``aspatial`` whether the substrate has no positions. A shaping term that could never
    pay (an undeployed affordance, an hour of a level without a clock or past its day, a
    diversity count above the deployed roster) is refused rather than compiled as a
    constant zero; so is an approach reward where there is no distance to close.
    """

    def validate_shaping_affordance(affordance: str, undefined_code: ErrorCode, bonus: str, parent: str, leaf: str) -> None:
        if affordance not in symbol_table.affordances:
            errors.add(
                CompilationMessage(
                    code=undefined_code,
                    message=f"Shaping bonus ({bonus}) references undefined affordance: {affordance}",
                    location=_locate_leaf(source_map, parent, leaf),
                )
            )
        elif affordance not in deployed_affordances:
            errors.add(
                CompilationMessage(
                    code=ErrorCode.DAC_REF_UNDEPLOYED_AFFORDANCE,
                    message=(
                        f"Shaping bonus ({bonus}) names affordance '{affordance}', which this level does not deploy "
                        f"(curriculum.enabled_affordances: {sorted(deployed_affordances)}), so the bonus could never be paid. "
                        "Deploy the affordance or remove the bonus."
                    ),
                    location=_locate_leaf(source_map, parent, leaf),
                )
            )

    def misspelt(path: str) -> str:
        """An undefined `variable` name, followed by the one spelling the field takes."""
        tail = path.rsplit(".", 1)[-1]
        if tail != path and tail in symbol_table.vfs_variables:
            return f"{path}. A drive `variable` field takes the registry variable's bare id: write '{tail}'."
        if tail in symbol_table.meters:
            return (
                f"{path}. '{tail}' is a meter, and a drive `variable` field reads registry variables only: declare a variable "
                f"with `expression: bar.{tail}` and name that variable here, or use a `bar` field."
            )
        declared = sorted(symbol_table.vfs_variables)
        return f"{path}. A drive `variable` field takes a registry variable's bare id (declared: {declared})."

    def validate_reward_variable(variable_id: str, consumer_parent: str) -> None:
        if variable_id not in symbol_table.vfs_variables:
            return  # The existing reference check reports undefined names separately.
        declaration = symbol_table.vfs_variables[variable_id]
        if declaration.scope not in {"global", "agent"} or declaration.type not in {"scalar", "bool"}:
            errors.add(
                CompilationMessage(
                    code=ErrorCode.UAC_RES_VFS,
                    message=f"Reward variable '{variable_id}' must use global/agent scalar or bool storage; "
                    f"'{declaration.scope}/{declaration.type}' has no ordinary reward reduction",
                    location=_locate_leaf(source_map, consumer_parent, "variable"),
                )
            )

    for mod_name, mod_config in dac_config.modifiers.items():
        bar_ref = getattr(mod_config, "bar", None)
        variable_ref = getattr(mod_config, "variable", None)
        if bar_ref:
            if bar_ref not in symbol_table.meters:
                errors.add(
                    CompilationMessage(
                        code=ErrorCode.DAC_REF_UNDEFINED_MODIFIER_BAR,
                        message=f"Modifier '{mod_name}' references undefined bar: {bar_ref}",
                        location=_locate_leaf(source_map, f"{drive_location}:modifiers.{mod_name}", "bar"),
                    )
                )
        elif variable_ref:
            validate_reward_variable(variable_ref, f"{drive_location}:modifiers.{mod_name}")
            if variable_ref not in symbol_table.vfs_variables:
                errors.add(
                    CompilationMessage(
                        code=ErrorCode.DAC_REF_UNDEFINED_MODIFIER_VARIABLE,
                        message=f"Modifier '{mod_name}' references undefined VFS variable: {misspelt(variable_ref)}",
                        location=_locate_leaf(source_map, f"{drive_location}:modifiers.{mod_name}", "variable"),
                    )
                )

    extrinsic_bars = getattr(dac_config.extrinsic, "bars", None)
    if extrinsic_bars:
        for bar_idx, bar in enumerate(extrinsic_bars):
            if bar not in symbol_table.meters:
                errors.add(
                    CompilationMessage(
                        code=ErrorCode.DAC_REF_UNDEFINED_EXTRINSIC_BAR,
                        message=f"Extrinsic strategy references undefined bar: {bar}",
                        location=_locate_leaf(source_map, f"{drive_location}:extrinsic.bars", f"[{bar_idx}]"),
                    )
                )

    for idx, bonus in enumerate(getattr(dac_config.extrinsic, "bar_bonuses", []) or []):
        bonus_bar = getattr(bonus, "bar", None)
        if bonus_bar and bonus_bar not in symbol_table.meters:
            errors.add(
                CompilationMessage(
                    code=ErrorCode.DAC_REF_UNDEFINED_BAR_BONUS_BAR,
                    message=f"Extrinsic bar bonus references undefined bar: {bonus_bar}",
                    location=_locate_leaf(source_map, f"{drive_location}:extrinsic.bar_bonuses[{idx}]", "bar"),
                )
            )

    for idx, var_bonus in enumerate(getattr(dac_config.extrinsic, "variable_bonuses", []) or []):
        var_ref = getattr(var_bonus, "variable", None)
        if var_ref:
            validate_reward_variable(var_ref, f"{drive_location}:extrinsic.variable_bonuses[{idx}]")
        if var_ref and var_ref not in symbol_table.vfs_variables:
            errors.add(
                CompilationMessage(
                    code=ErrorCode.DAC_REF_UNDEFINED_VARIABLE_BONUS,
                    message=f"Extrinsic variable bonus references undefined VFS variable: {misspelt(var_ref)}",
                    location=_locate_leaf(source_map, f"{drive_location}:extrinsic.variable_bonuses[{idx}]", "variable"),
                )
            )

    if dac_config.extrinsic.type == "vfs_variable":
        extrinsic_variable = dac_config.extrinsic.variable
        validate_reward_variable(extrinsic_variable, f"{drive_location}:extrinsic")
        if extrinsic_variable not in symbol_table.vfs_variables:
            errors.add(
                CompilationMessage(
                    code=ErrorCode.DAC_REF_UNDEFINED_EXTRINSIC_VARIABLE,
                    message=f"Extrinsic strategy (vfs_variable) references undefined VFS variable: {misspelt(extrinsic_variable)}",
                    location=_locate_leaf(source_map, f"{drive_location}:extrinsic", "variable"),
                )
            )

    for idx, shaping in enumerate(dac_config.shaping):
        parent = f"{drive_location}:shaping[{idx}]"
        if shaping.type == "approach_reward":
            if aspatial:
                errors.add(
                    CompilationMessage(
                        code=ErrorCode.DAC_REF_APPROACH_WITHOUT_SPACE,
                        message=(
                            "Shaping bonus (approach_reward) rewards closing the distance to an affordance, but the substrate "
                            "is aspatial: every distance is zero, so it would pay its full weight on every tick. Remove the "
                            "bonus or use a spatial substrate."
                        ),
                        location=_locate_leaf(source_map, parent, "type"),
                    )
                )
            validate_shaping_affordance(
                shaping.target_affordance,
                ErrorCode.DAC_REF_UNDEFINED_APPROACH_AFFORDANCE,
                "approach_reward",
                parent,
                "target_affordance",
            )
        elif shaping.type == "completion_bonus":
            validate_shaping_affordance(
                shaping.affordance, ErrorCode.DAC_REF_UNDEFINED_COMPLETION_AFFORDANCE, "completion_bonus", parent, "affordance"
            )
        elif shaping.type == "streak_bonus":
            validate_shaping_affordance(
                shaping.affordance, ErrorCode.DAC_REF_UNDEFINED_STREAK_AFFORDANCE, "streak_bonus", parent, "affordance"
            )
        elif shaping.type == "timing_bonus":
            if day_length is None:
                errors.add(
                    CompilationMessage(
                        code=ErrorCode.DAC_REF_TIMING_WITHOUT_CLOCK,
                        message=(
                            "Shaping bonus (timing_bonus) reads the hour of day, but this level has no active temporal "
                            "mechanics (stratum.temporal_support: enabled and curriculum.active_temporal: true), so the "
                            "bonus could never be paid. Activate the clock or remove the bonus."
                        ),
                        location=_locate_leaf(source_map, parent, "type"),
                    )
                )
            for time_range_idx, time_range in enumerate(shaping.time_ranges):
                for leaf in ("start_hour", "end_hour"):
                    hour = getattr(time_range, leaf)
                    if day_length is not None and hour >= day_length:
                        errors.add(
                            CompilationMessage(
                                code=ErrorCode.DAC_REF_TIMING_HOUR_OUTSIDE_DAY,
                                message=(
                                    f"Shaping bonus (timing_bonus) declares {leaf}: {hour}, but this level's day is "
                                    f"{day_length} ticks long (hours 0..{day_length - 1}), so that hour never comes."
                                ),
                                location=_locate_leaf(source_map, f"{parent}.time_ranges[{time_range_idx}]", leaf),
                            )
                        )
                validate_shaping_affordance(
                    time_range.affordance,
                    ErrorCode.DAC_REF_UNDEFINED_TIMING_AFFORDANCE,
                    "timing_bonus",
                    f"{parent}.time_ranges[{time_range_idx}]",
                    "affordance",
                )
        elif shaping.type == "diversity_bonus":
            if shaping.min_unique_affordances > len(deployed_affordances):
                errors.add(
                    CompilationMessage(
                        code=ErrorCode.DAC_REF_DIVERSITY_UNREACHABLE,
                        message=(
                            f"Shaping bonus (diversity_bonus) needs {shaping.min_unique_affordances} unique affordances, but "
                            f"this level deploys {len(deployed_affordances)} (curriculum.enabled_affordances), so the bonus "
                            "could never be paid."
                        ),
                        location=_locate_leaf(source_map, parent, "min_unique_affordances"),
                    )
                )
        elif shaping.type == "efficiency_bonus":
            bar_ref = getattr(shaping, "bar", None)
            if bar_ref and bar_ref not in symbol_table.meters:
                errors.add(
                    CompilationMessage(
                        code=ErrorCode.DAC_REF_UNDEFINED_EFFICIENCY_BAR,
                        message=f"Shaping bonus (efficiency_bonus) references undefined bar: {bar_ref}",
                        location=_locate_leaf(source_map, f"{drive_location}:shaping[{idx}]", "bar"),
                    )
                )
        elif shaping.type == "crisis_avoidance":
            bar_ref = getattr(shaping, "bar", None)
            if bar_ref and bar_ref not in symbol_table.meters:
                errors.add(
                    CompilationMessage(
                        code=ErrorCode.DAC_REF_UNDEFINED_CRISIS_BAR,
                        message=f"Shaping bonus (crisis_avoidance) references undefined bar: {bar_ref}",
                        location=_locate_leaf(source_map, f"{drive_location}:shaping[{idx}]", "bar"),
                    )
                )
        elif shaping.type == "economic_efficiency":
            money_bar = getattr(shaping, "money_bar", None)
            if money_bar and money_bar not in symbol_table.meters:
                errors.add(
                    CompilationMessage(
                        code=ErrorCode.DAC_REF_UNDEFINED_ECONOMIC_BAR,
                        message=f"Shaping bonus (economic_efficiency) references undefined bar: {money_bar}",
                        location=_locate_leaf(source_map, f"{drive_location}:shaping[{idx}]", "money_bar"),
                    )
                )
        elif shaping.type == "balance_bonus":
            for bar_idx, bar in enumerate(getattr(shaping, "bars", []) or []):
                if bar and bar not in symbol_table.meters:
                    errors.add(
                        CompilationMessage(
                            code=ErrorCode.DAC_REF_UNDEFINED_BALANCE_BAR,
                            message=f"Shaping bonus (balance_bonus) references undefined bar: {bar}",
                            location=_locate_leaf(source_map, f"{drive_location}:shaping[{idx}].bars", f"[{bar_idx}]"),
                        )
                    )
        elif shaping.type == "state_achievement":
            for condition_idx, condition in enumerate(getattr(shaping, "conditions", []) or []):
                condition_bar = getattr(condition, "bar", None)
                if condition_bar and condition_bar not in symbol_table.meters:
                    errors.add(
                        CompilationMessage(
                            code=ErrorCode.DAC_REF_UNDEFINED_ACHIEVEMENT_BAR,
                            message=f"Shaping bonus (state_achievement) references undefined bar: {condition_bar}",
                            location=_locate_leaf(source_map, f"{drive_location}:shaping[{idx}].conditions[{condition_idx}]", "bar"),
                        )
                    )
        elif shaping.type == "vfs_variable":
            var_ref = getattr(shaping, "variable", None)
            if var_ref:
                validate_reward_variable(var_ref, f"{drive_location}:shaping[{idx}]")
            if var_ref and var_ref not in symbol_table.vfs_variables:
                errors.add(
                    CompilationMessage(
                        code=ErrorCode.DAC_REF_UNDEFINED_VFS_VARIABLE,
                        message=f"Shaping bonus (vfs_variable) references undefined VFS variable: {misspelt(var_ref)}",
                        location=_locate_leaf(source_map, f"{drive_location}:shaping[{idx}]", "variable"),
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

    for level_name, level in raw.levels.items():
        if getattr(level, "drive", None):
            validate_dac_references(
                level.drive,
                symbol_table,
                errors,
                drive_location=f"levels/{level_name}/drive",
                deployed_affordances=frozenset(level.curriculum.curriculum.enabled_affordances),
                day_length=(
                    level.curriculum.curriculum.day_length
                    if raw.stratum.stratum.temporal_support == "enabled" and level.curriculum.curriculum.active_temporal
                    else None
                ),
                aspatial=raw.stratum.stratum.substrate.type == "aspatial",
                source_map=source_map,
            )

    errors.check_and_raise()
