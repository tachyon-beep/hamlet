"""Resolve the pack's declared execution limits and refuse command programs without them."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from townlet.config.effects_config import EXECUTION_LIMITS_REFERENCE, EffectsConfig
from townlet.effects.limits import DeclaredLimit, ExecutionLimits, cascade_ceiling
from townlet.effects.schema import CommandNode
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationErrorCollector
from townlet.universe.source_map import SourceMap, locate
from townlet.universe.stages import CompilationStage

__all__ = ["resolve_execution_limits"]

_FIELD = "effects:execution_limits"


def resolve_execution_limits(
    effects: EffectsConfig | None, programs: Mapping[str, Sequence[CommandNode]], source_map: SourceMap | None
) -> ExecutionLimits | None:
    """The declared limits with their sites, or None for a pack with no command program and no limits.

    ``programs`` holds every authored command list by its declaration key, so an affordance,
    item or custom action needs the limits as much as an effect hook does.
    """
    errors = CompilationErrorCollector(stage=CompilationStage.RESOLVE.label)
    if effects is not None and (declared := effects.execution_limits) is not None:
        limits = ExecutionLimits(
            **{name: DeclaredLimit(name, value, locate(source_map, f"{_FIELD}.{name}")) for name, value in declared.model_dump().items()}
        )
        depth = limits.max_cascade_depth
        ceiling = cascade_ceiling(commands for key, commands in programs.items() if key.startswith("effects:"))
        if ceiling is not None and depth.value > ceiling:
            errors.add(
                f"max_cascade_depth must be from 1 to {ceiling} for this pack, got {depth.value}. A hook runs inside the command "
                "that started it, and Python cannot nest more calls than that around this pack's most deeply nested "
                f"`spawn_effect` or `interrupt_effect`. See {EXECUTION_LIMITS_REFERENCE}",
                code=ErrorCode.EXECUTION_LIMITS,
                location=depth.declared_at,
            )
            errors.check_and_raise()
        return limits
    program = next((key for key, commands in programs.items() if commands), None)
    if program is None:
        return None
    if effects is None:
        site = program
        place = "add an `effects` declaration with `execution_limits`"
    else:
        site = "effects"
        place = "add `execution_limits` to the `effects` declaration"
    errors.add(
        f"The pack runs commands ({program} at {locate(source_map, program)}) but declares no `execution_limits`. "
        f"The engine supplies no value: {place}. Copy the documented starting values from {EXECUTION_LIMITS_REFERENCE}",
        code=ErrorCode.EXECUTION_LIMITS,
        location=locate(source_map, site),
    )
    errors.check_and_raise()
    return None
