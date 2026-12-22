"""Refuse a pack too large to write down, before the compiler builds any of it.

Everything here is a property of the compiled form, so a pack gets the same answer on every
machine. How much memory a level needs, and whether a device has it, belongs to
``townlet.universe.storage``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

from townlet.config.arena_config import GridArena
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationErrorCollector
from townlet.universe.source_map import SourceMap, locate, variable_location_key
from townlet.universe.stages import CompilationStage
from townlet.vfs.schema import variable_element_shape

if TYPE_CHECKING:
    from townlet.universe.parsed_pack import ParsedPack

MAX_GRID_AXIS = 2**63 - 1

MAX_COMPILED_ROWS = 2**20
"""Observation slots and actions one level may compile. Each becomes a record of its own in the
artifact, built and loaded one at a time at roughly 1 to 4 KB, so a mistyped count would otherwise
fill the compiling machine's memory. Rows an author writes out by hand never come near it."""


def _pack_rows(raw: ParsedPack, experiment_dir: Path, source_map: SourceMap | None) -> list[tuple[int, str, str]]:
    """What every level compiles: ``(rows, what they are, where the count is declared)``."""
    substrate = raw.stratum.stratum.substrate
    moves = 2 * substrate.rank
    if substrate.grid is not None and substrate.grid.diagonals:
        moves += 4
    if substrate.continuous is not None and (polar := substrate.continuous.action_discretization) is not None:
        moves = polar.num_directions * (polar.num_magnitudes - 1)
    rows = [
        (moves, f"{moves} movement actions", locate(source_map, "stratum", str(experiment_dir / "stratum.yaml"))),
        (
            len(raw.actions.actions.custom_actions),
            f"{len(raw.actions.actions.custom_actions)} custom actions",
            locate(source_map, "actions", str(experiment_dir / "actions.yaml")),
        ),
    ]
    arena = 0
    if raw.items is not None:
        arena = raw.items.arena_capacity
        rows.append(
            (arena, f"{arena} item rows", locate(source_map, "items:arena_capacity", str(experiment_dir / "items.yaml"))),
        )
        actions = len(raw.items.actions)
        rows.append((actions, f"{actions} item actions", locate(source_map, "items:actions", str(experiment_dir / "items.yaml"))))
    offers = len(raw.groups.affordances)
    rows.append((offers, f"{offers} affordances", locate(source_map, "groups", str(experiment_dir / "groups.yaml"))))
    owners = {"global": 1, "agent": raw.groups.agent.capacity, "item": arena, "affordance": offers}
    if raw.effects is not None and raw.effects.max_active_effects is not None:
        for scope, slots in raw.effects.max_active_effects.items():
            rows.append(
                (
                    owners[scope] * slots,
                    f"{owners[scope]} × {slots} {scope} effect slots",
                    locate(source_map, f"effects:max_active_effects.{scope}", str(experiment_dir / "effects.yaml")),
                )
            )
    for variable in raw.variables.declarations:
        if variable.exposed_to:
            shape = (owners[variable.scope], *variable_element_shape(variable))
            rows.append(
                (
                    math.prod(shape),
                    f"{' × '.join(map(str, shape))} exposed values of {variable.id!r}",
                    locate(source_map, variable_location_key(variable.item_profile, variable.id), str(experiment_dir / "groups")),
                )
            )
    return rows


def validate_pack_limits(raw: ParsedPack, experiment_dir: Path, source_map: SourceMap | None) -> None:
    """Count what each level compiles, from the loaded declarations alone."""
    errors = CompilationErrorCollector(stage=CompilationStage.LIMITS.label)
    experiment_dir = Path(experiment_dir)
    shared = _pack_rows(raw, experiment_dir, source_map)
    for name, level in raw.levels.items():
        rows = shared
        if level.arena is not None and isinstance(grid := level.arena.arena, GridArena):
            location = locate(source_map, f"levels/{name}/arena", str(experiment_dir / "levels" / name / "arena.yaml"))
            for i, size in enumerate(grid.sizes):
                if size > MAX_GRID_AXIS:
                    errors.add(
                        f"Grid axis {i} has {size} cells. Positions are int64, which can represent sizes up to {MAX_GRID_AXIS}.",
                        code=ErrorCode.GRID_SIZE_LIMIT_EXCEEDED,
                        location=location,
                    )
            if grid.structure_disclosure == "local":
                regions = grid.max_structure_regions
                rows = [*shared, (regions, f"{regions} structure regions", location)]
        total = sum(count for count, _, _ in rows)
        if total > MAX_COMPILED_ROWS:
            _, largest, location = max(rows, key=lambda row: row[0])
            errors.add(
                f"Level {name!r} compiles {total} observation slots and actions, including {largest}. "
                f"The compiled pack holds a separate record for each, and stops at {MAX_COMPILED_ROWS}. Reduce this count.",
                code=ErrorCode.CONFIG_LIMIT_EXCEEDED,
                location=location,
            )
    errors.check_and_raise()
