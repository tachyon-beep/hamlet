"""Compiler safety limits for config-pack validation."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

from townlet.config.arena_config import GridArena
from townlet.config.groups_config import Collection
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationErrorCollector
from townlet.universe.source_map import SourceMap, locate, variable_location_key
from townlet.universe.stages import CompilationStage
from townlet.vfs.collections import CollectionLayout
from townlet.vfs.limits import MAX_INDEX_ENTRIES, MAX_TENSOR_ELEMENTS
from townlet.vfs.schema import variable_element_shape

if TYPE_CHECKING:
    from townlet.universe.parsed_pack import ParsedPack

MAX_GRID_AXIS = 2**63 - 1
MAX_CACHE_FILE_SIZE = 10 * 1024 * 1024


def _validate_runtime_storage(
    raw: ParsedPack, experiment_dir: Path, source_map: SourceMap | None, errors: CompilationErrorCollector
) -> None:
    """Charge actual batched tensors before expanding actions, positions or token slots."""
    substrate = raw.stratum.stratum.substrate
    rank = substrate.rank
    moves = 2 * rank
    if substrate.grid is not None and substrate.grid.diagonals:
        moves += 4
    if substrate.continuous is not None and (polar := substrate.continuous.action_discretization) is not None:
        moves = polar.num_directions * (polar.num_magnitudes - 1)
    custom = len(raw.actions.actions.custom_actions)
    objects = item_rows = 0
    if raw.items is not None:
        objects = len(raw.items.actions)
        item_rows = raw.items.arena_capacity
    actions = moves + 1 + custom + objects  # INTERACT remains in the table even when disabled.
    action_family = max(((moves, "stratum"), (custom, "actions"), (objects, "items")))[1]
    action_site = locate(source_map, action_family, str(experiment_dir / f"{action_family}.yaml"))

    def budget(operation: str, shape: tuple[int, ...], location: str) -> None:
        elements = math.prod(shape)
        if elements > MAX_TENSOR_ELEMENTS:
            errors.add(
                f"{operation} needs {' × '.join(map(str, shape))} = {elements} elements "
                f"(simulation tensor budget {MAX_TENSOR_ELEMENTS}). Reduce the declared shape or batch width.",
                code=ErrorCode.CONFIG_LIMIT_EXCEEDED,
                location=location,
            )

    budget(f"Movement table ({moves} moves, {actions} actions, {rank} axes)", (actions, rank), action_site)
    effect_rows = 0
    effect_width = 6  # presence, catalog index, remaining, intensity, owner and applicability
    if raw.effects is not None and raw.effects.max_active_effects is not None:
        counts = raw.effects.max_active_effects
        owners = {
            "global": 1,
            "agent": raw.groups.agent.capacity,
            "item": item_rows,
            "affordance": sum(group.capacity for group in raw.groups.affordances),
        }
        effect_rows = sum(owners[scope] * slots for scope, slots in counts.items())
        effect_width += int(any(isinstance(effect.duration, str) for effect in raw.effects.effect_definitions))

    # Every item type shares the arena. Only the widest profile sets its row width.
    item_width = 0
    for group in raw.groups.of_kind("item"):
        item_width = max(item_width, len(group.variables))
    for name, level in raw.levels.items():
        worlds = level.run.identity.worlds
        budget(f"Level {name!r} legal action mask ({moves} moves, {actions} actions)", (worlds, actions), action_site)
        offers = len(level.affordances.affordances)
        budget(
            f"Level {name!r} affordance positions",
            (worlds, offers, rank),
            locate(source_map, f"levels/{name}/affordances", str(experiment_dir / "groups")),
        )
        budget(
            f"Level {name!r} pooled item state",
            (worlds, item_rows, item_width),
            locate(source_map, "items", str(experiment_dir / "items")),
        )
        for variable in raw.variables.declarations:
            if variable.scope == "item":
                continue
            prefix: tuple[int, ...] = (worlds,)
            if variable.scope == "affordance":
                prefix += (offers,)
            shape = (*prefix, *variable_element_shape(variable))
            if math.prod(shape) > MAX_TENSOR_ELEMENTS:
                budget(
                    f"Level {name!r} state for {variable.id!r}",
                    shape,
                    locate(source_map, variable_location_key(variable.item_profile, variable.id), str(experiment_dir / "groups")),
                )
        if effect_rows:
            budget(
                f"Level {name!r} effects.max_active_effects publication",
                (worlds, effect_rows, effect_width),
                locate(source_map, "effects", str(experiment_dir / "effects.yaml")),
            )
        if level.arena is None or not isinstance(grid := level.arena.arena, GridArena):
            continue
        location = locate(source_map, f"levels/{name}/arena", str(experiment_dir / "levels" / name / "arena.yaml"))
        for i, size in enumerate(grid.sizes):
            if size > MAX_GRID_AXIS:
                errors.add(
                    f"Grid axis {i} has {size} cells. The int64 position and boundary tensors can represent sizes up to {MAX_GRID_AXIS}.",
                    code=ErrorCode.GRID_SIZE_LIMIT_EXCEEDED,
                    location=location,
                )
        if grid.structure_disclosure == "local":
            budget(f"Level {name!r} local structure publication", (worlds, grid.max_structure_regions, 4 * rank + 2), location)


def validate_pack_limits(raw: ParsedPack, experiment_dir: Path, source_map: SourceMap | None) -> None:
    """Validate hard config-pack size and resource limits over loaded DTOs."""
    errors = CompilationErrorCollector(stage=CompilationStage.LIMITS.label)
    experiment_dir = Path(experiment_dir)

    offer_count = len(raw.groups.affordances)
    env_variables = raw.variables.declarations
    if offer_count > MAX_INDEX_ENTRIES:
        excess = raw.groups.groups.index(raw.groups.affordances[MAX_INDEX_ENTRIES])
        errors.add(
            f"Affordance name index needs {offer_count} entries (index budget {MAX_INDEX_ENTRIES}).",
            code=ErrorCode.CONFIG_LIMIT_EXCEEDED,
            location=locate(source_map, f"groups:groups[{excess}].name", str(experiment_dir / "groups")),
        )

    _validate_runtime_storage(raw, experiment_dir, source_map, errors)

    collection_sites = [
        f"groups:groups[{index}].members[{position}].id"
        for index, group in enumerate(raw.groups.groups)
        for position, member in enumerate(group.members)
        if isinstance(member, Collection)
    ]
    declarations = len(env_variables) + len(collection_sites)
    if declarations > MAX_INDEX_ENTRIES:
        if len(env_variables) > MAX_INDEX_ENTRIES:
            variable = env_variables[MAX_INDEX_ENTRIES]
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
            key = collection_sites[MAX_INDEX_ENTRIES - len(env_variables)]
            location = locate(source_map, key, str(experiment_dir / "groups"))
        errors.add(
            f"VFS declaration index needs {declarations} entries (index budget {MAX_INDEX_ENTRIES}). "
            f"This includes {len(env_variables)} variables and {len(collection_sites)} collection members.",
            code=ErrorCode.CONFIG_LIMIT_EXCEEDED,
            location=location,
        )

    if raw.items is not None:
        item_count = len(raw.items.item_types)
        if item_count > MAX_INDEX_ENTRIES:
            errors.add(
                f"Item catalog index needs {item_count} entries (index budget {MAX_INDEX_ENTRIES}).",
                code=ErrorCode.ITEM_TYPES_LIMIT_EXCEEDED,
                location=locate(source_map, f"items:item_types[{MAX_INDEX_ENTRIES}].id", str(experiment_dir / "items")),
            )
        if raw.items.collections:
            layout = CollectionLayout(
                raw.items.collections,
                capacities={item.id: item.capacity for item in raw.items.item_types},
                arena_capacity=raw.items.arena_capacity,
            )
            for name, level in raw.levels.items():
                try:
                    layout.shape(worlds=level.run.identity.worlds)
                except ValueError as exc:
                    errors.add(
                        f"Level {name!r}: {exc}",
                        code=ErrorCode.CONFIG_LIMIT_EXCEEDED,
                        location=locate(
                            source_map, f"levels/{name}/run:identity.worlds", str(experiment_dir / "levels" / name / "run.yaml")
                        ),
                    )

    profile_count = raw.variables.storage_profile_count
    if profile_count > MAX_INDEX_ENTRIES:
        errors.add(
            f"Storage profile index needs {profile_count} entries (index budget {MAX_INDEX_ENTRIES}).",
            code=ErrorCode.CONFIG_LIMIT_EXCEEDED,
            location=locate(source_map, "groups", f"{experiment_dir}:1"),
        )

    errors.check_and_raise()
