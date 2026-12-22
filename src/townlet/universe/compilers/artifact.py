"""Bind stored lifecycle products to the compiler's declaration resolution."""

from __future__ import annotations

from collections.abc import Mapping
from math import copysign
from pathlib import Path
from typing import TYPE_CHECKING, Any

from townlet.config.arena_config import GridArena
from townlet.config.variables_config import VariableDeclaration
from townlet.effects.schema import CommandNode
from townlet.substrate.base import SpatialSubstrate
from townlet.universe.ast_codec import decode_expr, encode_commands, encode_expr
from townlet.universe.compilers.expressions import CheckedExpressions, resolve_expressions
from townlet.universe.compilers.movement import refuse_aspatial_movement, validate_movement
from townlet.universe.compilers.vfs import VFSCompiler
from townlet.universe.errors import CompilationError, CompilationErrorCollector
from townlet.universe.parsed_pack import ParsedPack
from townlet.universe.validation.limits import validate_pack_limits
from townlet.universe.validation.practice import validate_practice
from townlet.universe.validation.references import validate_item_profiles, validate_measure_sources
from townlet.universe.validation.semantics import (
    validate_arena_placement,
    validate_evaluation_inputs,
    validate_item_placements,
    validate_level_actions,
)
from townlet.universe.validation.static_access import validate_static_write_targets
from townlet.vfs.profiles import CircularDependencyError
from townlet.vfs.schema import VariableScope
from townlet.world.expression.checked import Expr
from townlet.world.expression.type_checker import TypeCheckError

if TYPE_CHECKING:
    from townlet.universe.compiled import CompiledVFSProfiles


def recheck_declarations(raw: ParsedPack, substrates: Mapping[str, SpatialSubstrate]) -> CheckedExpressions:
    arena_errors = CompilationErrorCollector(stage="Compiled universe arena placement")
    try:
        validate_pack_limits(raw, raw.experiment_dir, None)
    except CompilationError as exc:
        raise ValueError(str(exc)) from exc
    # Item cells are checked against the stored arena too, so a stored item never lands on a wall.
    validate_item_placements(raw, raw.experiment_dir, None, arena_errors)
    for name, level in raw.levels.items():
        validate_arena_placement(level, f"all_levels.{name}.arena", arena_errors, source_map=None)
        appearance = level.items_appearance
        if appearance is None:
            continue
        for index, rule in enumerate(appearance.items):
            if "when_ast" in rule.model_fields_set:
                field_name = f"all_levels.{name}.items_appearance:items[{index}].when_ast"
                raise ValueError(f"Compiled universe cache field '{field_name}' cannot carry a predicate AST inside the declaration")
    try:
        arena_errors.check_and_raise()
        for name, level in raw.levels.items():
            location = f"all_levels.{name}.arena"
            if level.arena is not None and isinstance(arena := level.arena.arena, GridArena) and arena != arena.lower_zones():
                raise ValueError(f"Compiled universe cache field '{location}' must carry canonical free-cell zones")
            validate_level_actions(level, substrates[name], raw, location, arena_errors)
        refuse_aspatial_movement(raw, arena_errors)
        arena_errors.check_and_raise()
        reference_errors = CompilationErrorCollector(stage="Compiled universe references")
        validate_evaluation_inputs(raw, None, reference_errors)
        validate_measure_sources(raw, None, reference_errors)
        validate_practice(raw, raw.source_map, reference_errors)
        validate_item_profiles(raw, None, reference_errors)
        reference_errors.check_and_raise()
        checked = resolve_expressions(raw, raw.source_map)
        validate_static_write_targets(raw, raw.source_map, checked.target_types())
        validate_movement(raw, substrates, reference_errors)
        reference_errors.check_and_raise()
    except CompilationError as exc:
        raise ValueError(str(exc)) from exc
    return checked


def _same_value(stored: Any, expected: Any) -> bool:
    """Compare transport values without conflating bool, int and float AST literals."""
    if type(stored) is not type(expected):
        return False
    if isinstance(expected, (list, tuple)):
        return len(stored) == len(expected) and all(_same_value(a, b) for a, b in zip(stored, expected, strict=True))
    if isinstance(expected, dict):
        return stored.keys() == expected.keys() and all(_same_value(stored[key], value) for key, value in expected.items())
    if isinstance(expected, float) and expected == 0.0:
        return stored == expected and copysign(1.0, stored) == copysign(1.0, expected)
    return bool(stored == expected)


def _require_sites(stored: Mapping[str, Any], expected: Mapping[str, Any], field_name: str) -> None:
    for key in stored:
        if key not in expected:
            raise ValueError(f"Compiled universe cache field '{field_name}.{key}' has no declared site")
    for key in expected:
        if key not in stored:
            raise ValueError(f"Compiled universe cache field '{field_name}.{key}' is missing for its declared site")


def bind_stored_expressions(
    stored: Mapping[str, Any], expected: Mapping[str, Expr], *, field_name: str, root: Path | None
) -> dict[str, Expr]:
    _require_sites(stored, expected, field_name)
    bound = {}
    for key, wire in stored.items():
        field = f"{field_name}.{key}"
        expr = decode_expr(wire, root=root, field_name=field)
        proof = encode_expr(expected[key], root=root)
        for component, actual, want in zip(("AST", "type", "rows", "reads", "context", "origin"), wire, proof, strict=True):
            if not _same_value(actual, want):
                raise ValueError(
                    f"Compiled universe cache field '{field}' at {expr.origin.location}: {component} disagrees with its checked declaration"
                )
        # Keep the checked tree, including diagnostics reconstructed from the source map.
        bound[key] = expected[key]
    return bound


def validate_stored_commands(
    stored: Mapping[str, tuple[CommandNode, ...]], expected: Mapping[str, tuple[CommandNode, ...]], *, field_name: str
) -> None:
    _require_sites(stored, expected, field_name)
    for key, commands in stored.items():
        if not _same_value(encode_commands(commands), encode_commands(expected[key])):
            raise ValueError(f"Compiled universe cache command tree '{field_name}.{key}' disagrees with its declaration")


def rebuild_profiles(raw: ParsedPack, sites: Mapping[str, Expr]) -> CompiledVFSProfiles:
    try:
        return VFSCompiler().compile_profiles(raw.variables, sites)
    except (CircularDependencyError, TypeCheckError) as exc:
        raise ValueError(f"Compiled universe cache field 'compiled_vfs_profiles': {exc}") from exc


def pack_registry_variables(raw: ParsedPack) -> tuple[VariableDeclaration, ...]:
    """The registry roster pack-scope commands resolve against: every non-item declaration.

    A level's runtime roster differs from it only in per-level initial values, which a
    command namespace never reads.
    """
    return tuple(variable for variable in raw.variables.declarations if variable.scope != VariableScope.ITEM)


def require_product(stored: Any, expected: Any, *, field_name: str) -> None:
    """Compare a wire product with fresh lowering. Product maps serve as lookup tables."""
    _compare(stored, expected, field_name=field_name, ordered_maps=False)


def require_declaration(stored: Any, expected: Any, *, field_name: str) -> None:
    """Compare authored mappings, including semantic iteration order such as presentation.meters."""
    _compare(stored, expected, field_name=field_name, ordered_maps=True)


def _compare(stored: Any, expected: Any, *, field_name: str, ordered_maps: bool) -> None:
    if type(stored) is type(expected):
        if isinstance(expected, dict):
            for key in expected:
                if key not in stored:
                    raise ValueError(f"Compiled universe cache is missing required field '{field_name}.{key}'")
            for key in stored:
                if key not in expected:
                    raise ValueError(f"Compiled universe cache field '{field_name}.{key}' has no declared site")
            # Pydantic preserves the order of authored maps such as presentation.meters.
            # A product map may instead be a lookup table with no ordering contract.
            if ordered_maps and not _same_value(tuple(stored), tuple(expected)):
                raise ValueError(f"Compiled universe cache field '{field_name}' has different keys or key order")
            for key, value in expected.items():
                _compare(stored[key], value, field_name=f"{field_name}.{key}", ordered_maps=ordered_maps)
            return
        if isinstance(expected, list) and len(stored) == len(expected):
            for index, (actual, want) in enumerate(zip(stored, expected, strict=True)):
                _compare(actual, want, field_name=f"{field_name}[{index}]", ordered_maps=ordered_maps)
            return
    if not _same_value(stored, expected):
        raise ValueError(f"Compiled universe cache field '{field_name}' disagrees with its declaration (rebuilt product)")
