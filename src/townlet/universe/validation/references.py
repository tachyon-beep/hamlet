"""Symbol registration and reference-resolution passes."""

from __future__ import annotations

from pathlib import Path

from townlet.config.measures_config import EpisodeLength, FinalVariable, TerminalRate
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
    for affordance in env.affordances:
        _register(table.register_affordance, affordance, f"environment:{affordance.name}")

    for variable in raw.variables.declarations:
        _register(table.register_variable, variable, variable_location_key(variable.item_profile, variable.id))

    for action in raw.actions.actions.custom_actions:
        _register(table.register_action, action, f"actions:{action.name}")

    if raw.items is not None:
        for item in raw.items.item_types:
            _register(table.register_item, item, f"items:{item.id}")

    errors.check_and_raise()
    return table


def validate_measure_sources(raw: RawConfigsV21, source_map: SourceMap | None, errors: CompilationErrorCollector) -> None:
    """Check each effective declaration against the terminals and per-world values it will actually read."""
    scalars = {
        variable.id for variable in raw.variables.declarations if variable.scope in ("agent", "global") and variable.type == "scalar"
    }
    for level in raw.levels.values():
        selected = level.settings.progress_measure
        if selected is None and level.learner.intrinsic.strategy == "adaptive_rnd":
            errors.add(
                f"Level '{level.name}': adaptive_rnd requires a named level.progress_measure.",
                code=ErrorCode.UAC_RES_MEASURE,
                location=locate(source_map, f"levels/{level.name}/level:progress_measure"),
            )
        if selected is not None and (level.measures is None or selected not in level.measures.measures):
            errors.add(
                f"Level '{level.name}': progress_measure '{selected}' must name a declared measure on this level.",
                code=ErrorCode.UAC_RES_MEASURE,
                location=locate(source_map, f"levels/{level.name}/level:progress_measure"),
            )
        if level.measures is None:
            continue
        terminals = {}
        if level.terminals is not None:
            terminals = {condition.id: condition.outcome for condition in level.terminals.terminals.conditions}
        for name, measure in level.measures.measures.items():
            source = measure.source
            if isinstance(source, EpisodeLength):
                continue
            if isinstance(source, FinalVariable):
                if source.variable in scalars:
                    continue
                field = "variable"
                problem = f"'{source.variable}' must name a declared global or agent scalar"
            elif isinstance(source, TerminalRate):
                if source.terminal in terminals:
                    continue
                field = "terminal"
                problem = f"unknown terminal '{source.terminal}' (declared: {sorted(terminals)})"
            else:
                if source.outcome in terminals.values():
                    continue
                field = "outcome"
                problem = f"no terminal declares outcome '{source.outcome}'"
            errors.add(
                f"Level '{level.name}', measure '{name}': {problem}.",
                code=ErrorCode.UAC_RES_MEASURE,
                location=locate(source_map, f"levels/{level.name}/measures:{name}.source.{field}"),
            )


def item_profile_error(raw: RawConfigsV21, position: int, source_map: SourceMap | None) -> CompilationMessage | None:
    """Resolve a type's profile at its authored binding, including during editor queries."""
    assert raw.items is not None
    item = raw.items.item_types[position]
    if item.item_profile in raw.variables.item_profiles:
        return None
    return CompilationMessage(
        code=ErrorCode.UAC_RES_ITEM,
        message=(
            f"Item type '{item.id}' binds item_profile '{item.item_profile}', which the pack's variables "
            f"declaration does not declare (declared item profiles: {sorted(raw.variables.item_profiles)})."
        ),
        location=locate(source_map, f"items:item_types[{position}].item_profile", f"items_catalog:item_types[{position}].item_profile"),
    )


def validate_item_profiles(raw: RawConfigsV21, source_map: SourceMap | None, errors: CompilationErrorCollector) -> None:
    """Resolve catalog profiles before expression binding, including on cache decode."""
    if raw.items is not None:
        for position in range(len(raw.items.item_types)):
            if problem := item_profile_error(raw, position, source_map):
                errors.add(problem)


def resolve_references(
    raw: RawConfigsV21,
    symbol_table: UniverseSymbolTable,
    experiment_dir: Path,
    source_map: SourceMap | None = None,
) -> None:
    """Resolve and validate symbolic references between loaded config DTOs."""
    errors = CompilationErrorCollector(stage=CompilationStage.RESOLVE.label)

    validate_measure_sources(raw, source_map, errors)
    for index, action in enumerate(raw.actions.actions.custom_actions):
        if action.source_affordance is not None and action.source_affordance not in symbol_table.affordances:
            errors.add(
                f"Action '{action.name}' references unknown source_affordance '{action.source_affordance}'. "
                f"Declared affordances: {sorted(symbol_table.affordances)}.",
                code=ErrorCode.UAC_RES_AFFORDANCE,
                location=locate(source_map, f"actions:custom_actions[{index}].source_affordance"),
            )
    item_ids = set(symbol_table.items.keys())

    validate_item_profiles(raw, source_map, errors)

    for level_name, level in raw.levels.items():
        level_dir = experiment_dir / "levels" / level_name

        # Interaction command paths resolve, or refuse naming the one spelling to write,
        # when stage 6 compiles every interaction pipeline.

        if level.items_appearance is not None:
            for index, rule in enumerate(level.items_appearance.items):
                if rule.item_type not in item_ids:
                    errors.add(
                        CompilationMessage(
                            code=ErrorCode.UAC_RES_ITEM,
                            message=f"Item appearance references unknown item_type '{rule.item_type}'.",
                            location=locate(
                                source_map,
                                f"levels/{level_name}/items_appearance:items[{index}].item_type",
                                str(level_dir / "items_appearance"),
                            ),
                        )
                    )

    errors.check_and_raise()
