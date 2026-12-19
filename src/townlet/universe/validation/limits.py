"""Compiler safety limits for config-pack validation."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

from townlet.config.arena_config import grid_axis_sizes
from townlet.config.groups_config import Collection
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationErrorCollector
from townlet.universe.source_map import SourceMap, locate, variable_location_key
from townlet.universe.stages import CompilationStage
from townlet.vfs.collections import CollectionLayout

if TYPE_CHECKING:
    from townlet.universe.parsed_pack import ParsedPack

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


def validate_pack_limits(raw: ParsedPack, experiment_dir: Path, source_map: SourceMap | None) -> None:
    """Validate hard config-pack size and resource limits over loaded DTOs."""
    errors = CompilationErrorCollector(stage=CompilationStage.LIMITS.label)
    experiment_dir = Path(experiment_dir)

    env_affordance_names = {aff.name for aff in raw.groups.affordances}
    env_variables = raw.variables.declarations
    if len(env_affordance_names) > MAX_AFFORDANCES:
        errors.add(
            f"Too many affordances: found {len(env_affordance_names)} (max {MAX_AFFORDANCES}). "
            "This may indicate config injection, duplication, or an unsafe configuration size.",
            code=ErrorCode.CONFIG_LIMIT_EXCEEDED,
            location=locate(source_map, "groups", str(experiment_dir / "groups")),
        )

    custom_count = len(raw.actions.actions.custom_actions)
    action_count = custom_count
    if raw.items is not None:
        action_count += len(raw.items.actions)
    if action_count > MAX_ACTIONS:
        if custom_count > MAX_ACTIONS:
            location = locate(source_map, "actions", str(experiment_dir / "actions"))
        else:
            key = f"items:actions[{MAX_ACTIONS - custom_count}].name"
            location = locate(source_map, key, str(experiment_dir / "items"))
        errors.add(
            f"Too many actions: found {action_count} (max {MAX_ACTIONS}). "
            f"This includes {custom_count} custom actions and {action_count - custom_count} object actions.",
            code=ErrorCode.CONFIG_LIMIT_EXCEEDED,
            location=location,
        )

    collection_sites = [
        f"groups:groups[{index}].members[{position}].id"
        for index, group in enumerate(raw.groups.groups)
        for position, member in enumerate(group.members)
        if isinstance(member, Collection)
    ]
    declarations = len(env_variables) + len(collection_sites)
    if declarations > MAX_VARIABLES:
        if len(env_variables) > MAX_VARIABLES:
            variable = env_variables[MAX_VARIABLES]
            family = "groups"
            if variable.scope == "global":
                family = "variables"
            location = locate(source_map, family, str(experiment_dir / family))
            if (
                source_map is not None
                and (found := source_map.exact(variable_location_key(variable.item_profile, variable.id))) is not None
            ):
                location = found
        else:
            key = collection_sites[MAX_VARIABLES - len(env_variables)]
            location = locate(source_map, key, str(experiment_dir / "groups"))
        errors.add(
            f"Too many declarations: found {declarations} (max {MAX_VARIABLES}). "
            f"This includes {len(env_variables)} variables and {len(collection_sites)} collection members.",
            code=ErrorCode.CONFIG_LIMIT_EXCEEDED,
            location=location,
        )

    if raw.items is not None:
        item_count = len(raw.items.item_types)
        if item_count > MAX_ITEM_TYPES:
            errors.add(
                f"Item catalog item_types exceeds safety limit: found {item_count} (max {MAX_ITEM_TYPES}).",
                code=ErrorCode.ITEM_TYPES_LIMIT_EXCEEDED,
                location=locate(source_map, "items", str(experiment_dir / "items")),
            )
        if raw.items.collections:
            layout = CollectionLayout(raw.items.collections)
            for name, level in raw.levels.items():
                try:
                    layout.shape(worlds=level.run.identity.worlds, arena_capacity=raw.items.arena_capacity)
                except ValueError as exc:
                    errors.add(
                        f"Level {name!r}: {exc}",
                        code=ErrorCode.CONFIG_LIMIT_EXCEEDED,
                        location=locate(
                            source_map, f"levels/{name}/run:identity.worlds", str(experiment_dir / "levels" / name / "run.yaml")
                        ),
                    )

    profile_count = len(raw.variables.item_profiles) + sum(
        any(variable.scope == scope for variable in raw.variables.declarations) for scope in ("global", "agent")
    )
    if profile_count > MAX_VFS_PROFILES:
        errors.add(
            f"Variable storage profile count exceeds safety limit: {profile_count} (max {MAX_VFS_PROFILES}).",
            code=ErrorCode.CONFIG_LIMIT_EXCEEDED,
            location=locate(source_map, "groups", f"{experiment_dir}:1"),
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
                f"Substrate grid size exceeds safety limit: {grid_capacity} cells (max {MAX_GRID_CELLS}).",
                code=ErrorCode.GRID_SIZE_LIMIT_EXCEEDED,
                location=locate(source_map, f"levels/{level_name}/arena", str(experiment_dir / "levels" / level_name / "arena.yaml")),
            )
    errors.check_and_raise()
