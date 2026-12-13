"""Compiler safety limits for config-pack validation."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

from townlet.config.arena_config import grid_axis_sizes
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationErrorCollector
from townlet.universe.source_map import SourceMap, locate
from townlet.universe.stages import CompilationStage

if TYPE_CHECKING:
    from townlet.universe.raw_configs_v21 import RawConfigsV21

MAX_AFFORDANCES = 100
MAX_ACTIONS = 300
MAX_VARIABLES = 200
MAX_GRID_CELLS = 10_000
MAX_CACHE_FILE_SIZE = 10 * 1024 * 1024
MAX_ITEM_TYPES = 200
MAX_VFS_PROFILES = 200
# Concurrent effects one scope entity may carry. The `effect` token capacity is each scope's
# budget times its entity count, so the budget sizes the observation directly.
MAX_ACTIVE_EFFECTS_PER_SCOPE = 64


def validate_v21_limits(raw: RawConfigsV21, experiment_dir: Path, source_map: SourceMap | None) -> None:
    """Validate hard config-pack size and resource limits over loaded DTOs."""
    errors = CompilationErrorCollector(stage=CompilationStage.LIMITS.label)
    experiment_dir = Path(experiment_dir)

    env_affordance_names = {aff.name for aff in raw.environment.environment.affordances}
    env_variables = raw.variables.declarations

    checks = [
        (len(env_affordance_names), MAX_AFFORDANCES, "environment", "affordances"),
        (len(raw.actions.actions.custom_actions), MAX_ACTIONS, "actions", "actions"),
        (len(env_variables), MAX_VARIABLES, "variables", "declarations"),
    ]

    for count, limit, family, label in checks:
        if count > limit:
            errors.add(
                (
                    f"Too many {label}: found {count} (max {limit}). "
                    "This may indicate config injection, duplication, or an unsafe configuration size."
                ),
                code=ErrorCode.CONFIG_LIMIT_EXCEEDED,
                location=locate(source_map, family, str(experiment_dir / family)),
            )

    if raw.items is not None:
        item_count = len(raw.items.item_types)
        if item_count > MAX_ITEM_TYPES:
            errors.add(
                f"Item catalog item_types exceeds safety limit for v2.1 configs: found {item_count} (max {MAX_ITEM_TYPES}).",
                code=ErrorCode.ITEM_TYPES_LIMIT_EXCEEDED,
                location=locate(source_map, "items", str(experiment_dir / "items")),
            )

    profile_count = len(raw.variables.item_profiles) + sum(
        any(variable.scope == scope for variable in raw.variables.declarations) for scope in ("global", "agent")
    )
    if profile_count > MAX_VFS_PROFILES:
        errors.add(
            f"Variables item profile count exceeds safety limit: {profile_count} (max {MAX_VFS_PROFILES}).",
            code=ErrorCode.CONFIG_LIMIT_EXCEEDED,
            location=locate(source_map, "variables", f"{experiment_dir}:1"),
        )

    if raw.effects is not None and raw.effects.max_active_effects is not None:
        for scope, count in sorted(raw.effects.max_active_effects.items()):
            if count > MAX_ACTIVE_EFFECTS_PER_SCOPE:
                errors.add(
                    (
                        f"Effects max_active_effects exceeds safety limit: {scope}: {count} (max {MAX_ACTIVE_EFFECTS_PER_SCOPE}). "
                        "Each scope entity reserves that many effect tokens in every observation."
                    ),
                    code=ErrorCode.CONFIG_LIMIT_EXCEEDED,
                    location=locate(source_map, "effects", str(experiment_dir / "effects.yaml")),
                )

    for level_name, level in raw.levels.items():
        axes = grid_axis_sizes(level.arena)
        if axes is not None and (grid_capacity := math.prod(axes)) > MAX_GRID_CELLS:
            errors.add(
                f"Substrate grid size exceeds safety limit for v2.1 configs: {grid_capacity} cells (max {MAX_GRID_CELLS}).",
                code=ErrorCode.GRID_SIZE_LIMIT_EXCEEDED,
                location=locate(source_map, f"levels/{level_name}/arena", str(experiment_dir / "levels" / level_name / "arena.yaml")),
            )
    errors.check_and_raise()
