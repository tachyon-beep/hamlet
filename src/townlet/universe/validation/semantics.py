"""Strict semantic helpers for v2.1 universe compilation."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import torch

from townlet.config.arena_config import (
    BoxZone,
    ContinuousArena,
    FixedPlacement,
    GridArena,
    GridBox,
    GridCell,
    RandomSpawn,
    grid_axis_sizes,
)
from townlet.config.bars_v2_config import meter_problems
from townlet.config.brain_config import BrainConfig
from townlet.numeric import require_float32
from townlet.substrate.base import SpatialSubstrate
from townlet.substrate.grid_geometry import DiscreteGridSubstrate
from townlet.training.per_sampling import SUCCESSIVE
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationErrorCollector
from townlet.universe.raw_configs_v21 import CurriculumLevel, RawConfigsV21
from townlet.universe.source_map import SourceMap, locate, variable_location_key
from townlet.universe.stages import CompilationStage


def select_primary_level(levels: Mapping[str, Any], requested: str | None) -> str:
    """Resolve the primary level, rejecting unknown explicit names."""
    if requested is None:
        raise ValueError("select_primary_level requires an explicit primary_level; implicit level selection is not allowed.")
    if requested not in levels:
        raise ValueError(f"Primary level '{requested}' not found. Available: {list(levels.keys())}")
    return requested


def _detect_cycles(graph: Mapping[str, Iterable[str]]) -> list[list[str]]:
    cycles: list[list[str]] = []
    visited: set[str] = set()
    stack: set[str] = set()

    def dfs(node: str, path: list[str]) -> None:
        visited.add(node)
        stack.add(node)
        path.append(node)
        if node in graph:
            neighbors = graph[node]
        else:
            neighbors = ()
        for neighbor in neighbors:
            if neighbor not in visited:
                dfs(neighbor, path.copy())
            elif neighbor in stack:
                try:
                    start = path.index(neighbor)
                    cycles.append(path[start:])
                except ValueError:
                    cycles.append([neighbor])
        stack.remove(node)

    for node in graph:
        if node not in visited:
            dfs(node, [])

    return cycles


def validate_item_placements(
    raw: RawConfigsV21,
    experiment_dir: Path,
    source_map: SourceMap | None,
    errors: CompilationErrorCollector,
) -> None:
    """Item placement modes against the substrate they place on.

    `random` asks the substrate's own position initialization and works everywhere.
    `fixed`, `grid` and `scripted` name grid cells, so they need a discrete grid (any
    rank), and every authored cell must have the grid's rank and lie inside it.
    """
    substrate = raw.stratum.stratum.substrate
    for level_name, level in raw.levels.items():
        axes = grid_axis_sizes(level.arena)
        if level.items_appearance is None:
            continue
        declaration = f"levels/{level_name}/items_appearance"
        location = locate(source_map, declaration, str(experiment_dir / "levels" / level_name / "items_appearance"))
        for rule in level.items_appearance.items:
            placement = rule.placement
            if placement.mode == "random":
                continue
            if axes is None:
                errors.add(
                    f"Item '{rule.item_type}' uses placement mode '{placement.mode}', which names grid cells, but the "
                    f"substrate is '{substrate.type}'. Use placement mode 'random' (the substrate's own position "
                    "initialization) or a grid substrate.",
                    code=ErrorCode.ITEM_PLACEMENT_SUBSTRATE,
                    location=location,
                )
                continue
            cells: list[tuple[Any, ...]] = []
            if placement.mode == "fixed":
                cells = [tuple(cell) for cell in placement.fixed_positions]
            elif placement.mode == "scripted":
                cells = [tuple(event.position) for event in placement.script]
            walls: set[tuple[int, ...]] = set()
            if level.arena is not None and isinstance(level.arena.arena, GridArena):
                walls.update(level.arena.arena.blocked)
            for cell in cells:
                in_grid = len(cell) == len(axes) and all(
                    isinstance(c, int) and not isinstance(c, bool) and 0 <= c < size for c, size in zip(cell, axes, strict=True)
                )
                if in_grid and tuple(cell) in walls:
                    errors.add(
                        f"Item '{rule.item_type}' {placement.mode} placement cell {list(cell)} is a blocked cell of the arena.",
                        code=ErrorCode.ITEM_PLACEMENT_SUBSTRATE,
                        location=location,
                    )
                if not in_grid:
                    errors.add(
                        f"Item '{rule.item_type}' {placement.mode} placement cell {list(cell)} is not a cell of the "
                        f"{'x'.join(str(size) for size in axes)} grid (a cell has {len(axes)} integer coordinates, "
                        "each in [0, size)).",
                        code=ErrorCode.ITEM_PLACEMENT_SUBSTRATE,
                        location=location,
                    )


def _validate_item_arena(raw: RawConfigsV21, source_map: SourceMap | None, errors: CompilationErrorCollector) -> None:
    """An item arena needs catalog entries and a profile to store its rows in."""
    items = raw.items
    if items is None or not items.has_arena:
        return
    if items.max_items_in_world > 0:
        arena_size = "max_items_in_world"
    else:
        arena_size = "max_items_per_agent"
    location = locate(source_map, f"items:{arena_size}", locate(source_map, "items"))
    if not items.item_types:
        errors.add(
            f"items.{arena_size} is positive but item_types is empty. Declare an item type, set both arena sizes to 0, "
            "or omit the item catalog.",
            code=ErrorCode.ITEM_ARENA_CATALOG_EMPTY,
            location=location,
        )
    if not raw.variables.item_profiles:
        errors.add(
            f"The item catalog declares an item arena (max_items_in_world={items.max_items_in_world}, "
            f"max_items_per_agent={items.max_items_per_agent}) but variables.item_profiles is empty; item rows have no "
            "profile to store their state in. Declare at least one item profile, or set both arena sizes to 0.",
            code=ErrorCode.ITEM_ARENA_PROFILE_MISSING,
            location=location,
        )


def _fixed_position_error(arena: GridArena | ContinuousArena, placement: FixedPlacement) -> str | None:
    position = placement.at
    if isinstance(arena, GridArena):
        rank = len(arena.axes)
    else:
        rank = len(arena.bounds)
    if len(position) != rank:
        return f"has {len(position)} coordinate(s), but the arena has rank {rank}"
    if isinstance(arena, GridArena):
        if any(not isinstance(coordinate, int) for coordinate in position):
            return "must use integer coordinates on a grid"
        if any(not 0 <= coordinate < axis.size for coordinate, axis in zip(position, arena.axes, strict=True)):
            return "lies outside the grid"
        if tuple(position) in arena.blocked:
            return "is blocked"
    else:
        # The runtime stores positions as float32, so check the value it will actually hold.
        try:
            stored = [require_float32(coordinate, field="fixed coordinate") for coordinate in position]
        except ValueError as exc:
            return f"has no float32 runtime value ({exc})"
        if any(
            not require_float32(low, field="bound") <= coordinate <= require_float32(high, field="bound")
            for coordinate, (low, high) in zip(stored, arena.bounds, strict=True)
        ):
            return "lies outside the continuous bounds"
    return None


def _grid_zone_error(arena: GridArena, box: GridBox) -> str | None:
    low, high = box
    sizes = arena.sizes
    if len(low) != len(sizes) or len(high) != len(sizes):
        return f"must have rank {len(sizes)} at both corners"
    if any(not (0 <= lo < size and 0 <= hi < size) for lo, hi, size in zip(low, high, sizes, strict=True)):
        return "has a corner outside the grid"
    if any(lo > hi for lo, hi in zip(low, high, strict=True)):
        return "has inverted corners"
    return None


def _grid_cell_error(cell: GridCell, sizes: GridCell) -> str | None:
    if len(cell) != len(sizes):
        return f"must have rank {len(sizes)}"
    if any(not 0 <= coordinate < size for coordinate, size in zip(cell, sizes, strict=True)):
        return "lies outside the grid"
    return None


def _zone_label(zone: str | None) -> str:
    if zone is None:
        return "zone: null"
    return f"zone '{zone}'"


def _validate_grid_capacity(
    arena: GridArena, draws: list[str | None], fixed_cells: set[GridCell], location: str, errors: CompilationErrorCollector
) -> None:
    """Bound how many cells earlier draws could consume in each draw's zone."""
    free_cells = {zone: arena.zone_cells(zone).difference(fixed_cells) for zone in dict.fromkeys(draws)}
    # The last draw in a zone has at least as many competitors as any earlier draw there.
    prior: Counter[str | None] = Counter()
    required: dict[str | None, int] = {}
    for zone in draws:
        prior[zone] += 1
        required[zone] = sum(count for other, count in prior.items() if other == zone or not free_cells[zone].isdisjoint(free_cells[other]))
    for zone, count in required.items():
        free = len(free_cells[zone])
        if count > free:
            if zone is None:
                label = "the whole arena (zone: null)"
            else:
                label = _zone_label(zone)
            errors.add(
                f"Grid capacity exceeded in {label}: {free} cell(s) free after walls and fixed affordances, "
                f"but up to {count} distinct cells are needed including earlier draws in overlapping zones.",
                code=ErrorCode.GRID_CAPACITY_EXCEEDED,
                location=location,
            )


def validate_arena_placement(level: CurriculumLevel, location: str, errors: CompilationErrorCollector) -> None:
    """Check the arena against the level roster and its own geometry."""
    if level.arena is None:
        return
    arena = level.arena.arena
    entries = arena.placement.affordances
    enabled = set(level.curriculum.curriculum.enabled_affordances)
    declared = {affordance.name for affordance in level.affordances.affordances}
    for names, description in (
        (enabled - entries.keys(), "missing enabled affordances"),
        (entries.keys() - declared, "undeclared affordances"),
        ((entries.keys() & declared) - enabled, "affordances not enabled"),
    ):
        if names:
            errors.add(f"Arena placement {description}: {sorted(names)}.", code=ErrorCode.ARENA_PLACEMENT_ROSTER, location=location)

    grid_valid = True
    if isinstance(arena, GridArena):
        for cell in arena.blocked:
            if message := _grid_cell_error(cell, arena.sizes):
                errors.add(f"Blocked cell {list(cell)} {message}.", code=ErrorCode.ARENA_INVALID, location=location)
                grid_valid = False
        for zone, declaration in arena.zones.items():
            if isinstance(declaration, BoxZone):
                if message := _grid_zone_error(arena, declaration.box):
                    errors.add(f"Grid zone {zone} {message}.", code=ErrorCode.ARENA_INVALID, location=location)
                    grid_valid = False
            else:
                for cell in declaration.cells:
                    if message := _grid_cell_error(cell, arena.sizes):
                        errors.add(f"Grid zone {zone} cell {list(cell)} {message}.", code=ErrorCode.ARENA_INVALID, location=location)
                        grid_valid = False
    else:
        for axis, bound in enumerate(arena.bounds):
            try:
                for value in bound:
                    require_float32(value, field=f"bounds[{axis}]")
            except ValueError as exc:
                # Positions are float32 at runtime; a bound with no float32 value cannot place anything.
                errors.add(f"Continuous arena {exc}.", code=ErrorCode.ARENA_INVALID, location=location)
                return
        if arena.zones:
            errors.add("A continuous arena requires zones: {}.", code=ErrorCode.ARENA_INVALID, location=location)
        if isinstance(arena.spawn, RandomSpawn) and arena.spawn.avoid_affordances:
            errors.add("A continuous arena cannot avoid affordances at spawn.", code=ErrorCode.ARENA_INVALID, location=location)

    # Affordance declaration order is compiled token slot order, not the order of the placement mapping.
    ordered = [
        (f"Affordance '{name}'", entries[name], False)
        for name in dict.fromkeys(a.name for a in level.affordances.affordances)
        if name in entries
    ]
    ordered.append(("Spawn", arena.spawn, True))
    fixed_cells: set[GridCell] = set()
    draws: list[str | None] = []
    for subject, entry, is_spawn in ordered:
        if isinstance(entry, FixedPlacement):
            if message := _fixed_position_error(arena, entry):
                code = ErrorCode.AFFORDANCE_POSITION_SUBSTRATE
                if is_spawn:
                    code = ErrorCode.ARENA_INVALID
                errors.add(f"{subject} fixed position {entry.at} {message}.", code=code, location=location)
                grid_valid = False
            elif isinstance(arena, GridArena) and not is_spawn:
                fixed_cells.add(tuple(int(c) for c in entry.at))
        elif entry.zone is not None and entry.zone not in arena.zones:
            errors.add(f"{subject} names unknown zone '{entry.zone}'.", code=ErrorCode.ARENA_INVALID, location=location)
            grid_valid = False
        elif not isinstance(entry, RandomSpawn) or entry.avoid_affordances:
            draws.append(entry.zone)

    if isinstance(arena, GridArena) and grid_valid:
        _validate_grid_capacity(arena, draws, fixed_cells, location, errors)
        spawn = arena.spawn
        if isinstance(spawn, RandomSpawn) and not spawn.avoid_affordances and not arena.zone_cells(spawn.zone):
            errors.add(
                f"Grid capacity exceeded: Spawn {_zone_label(spawn.zone)} has no unblocked cells.",
                code=ErrorCode.GRID_CAPACITY_EXCEEDED,
                location=location,
            )


def validate_arena_reachability(
    level: CurriculumLevel,
    substrate: SpatialSubstrate,
    custom_action_names: set[str],
    location: str,
    errors: CompilationErrorCollector,
) -> None:
    """Check the spawn's two-way component over the level's enabled moves."""
    if level.arena is None or not isinstance(level.arena.arena, GridArena):
        return
    arena = level.arena.arena
    assert isinstance(substrate, DiscreteGridSubstrate)

    enabled_actions = level.curriculum.curriculum.enabled_actions
    enabled = None
    if enabled_actions is not None:
        enabled = enabled_actions.complete_set(custom_action_names)
    full_movement = [action for action in substrate.get_default_actions() if action.type == "movement"]
    moves = [action.delta for action in full_movement if enabled is None or action.name in enabled]
    if not arena.blocked and len(moves) == len(full_movement):
        return

    # Use exactly the transitions that the action mask and executor allow.
    free = sorted(arena.zone_cells(None))
    positions = torch.tensor(free, dtype=torch.long, device="cpu")
    deltas = torch.tensor(moves, dtype=torch.long, device="cpu").reshape(len(moves), substrate.position_dim)
    legal = torch.ones((len(free), len(deltas)), dtype=torch.bool, device="cpu")
    substrate.mask_blocked_moves(legal, positions, deltas)
    targets = substrate.apply_movement(positions[:, None, :], deltas).tolist()
    neighbors = {
        cell: [tuple(target) for target, allowed in zip(row, mask, strict=True) if allowed]
        for cell, row, mask in zip(free, targets, legal.tolist(), strict=True)
    }

    def closure(start: GridCell, edges: dict[GridCell, list[GridCell]]) -> set[GridCell]:
        seen, pending = {start}, [start]
        while pending:
            for cell in edges[pending.pop()]:
                if cell not in seen:
                    seen.add(cell)
                    pending.append(cell)
        return seen

    sources: dict[GridCell, list[GridCell]] = {cell: [] for cell in free}
    for cell, cell_targets in neighbors.items():
        for target in cell_targets:
            sources[target].append(cell)

    # The spawn's strongly connected component: cells an agent can reach from spawn and come back from.
    # Every spawn and placement cell must lie in it, so any world reaches every affordance from any spawn.
    zones: dict[str | None, frozenset[GridCell]] = {None: frozenset(free)}
    entries = [("Spawn", arena.spawn), *((f"Affordance '{name}'", entry) for name, entry in arena.placement.affordances.items())]
    reachable: set[GridCell] = set()
    connected: set[GridCell] = set()
    for subject, entry in entries:
        if isinstance(entry, FixedPlacement):
            cells = frozenset({tuple(int(c) for c in entry.at)})
            label = f"fixed position {entry.at}"
        else:
            if entry.zone not in zones:
                zones[entry.zone] = arena.zone_cells(entry.zone)
            cells = zones[entry.zone]
            label = _zone_label(entry.zone)
        if subject == "Spawn":
            anchor = min(cells)
            reachable = closure(anchor, neighbors)
            connected = reachable & closure(anchor, sources)
        if not cells <= connected:
            first = list(min(cells - connected))
            if subject == "Spawn":
                problem = f"is not connected: cells {list(anchor)} and {first} cannot both reach each other"
            elif tuple(first) in reachable:
                problem = f"cannot be left back to spawn cell {list(anchor)} (e.g. cell {first})"
            else:
                problem = f"is unreachable from spawn cell {list(anchor)} (e.g. cell {first})"
            errors.add(
                f"{subject} {label} {problem} over the level's enabled moves.",
                code=ErrorCode.ARENA_INVALID,
                location=location,
            )
            return
    if not neighbors[anchor]:
        errors.add(
            f"Spawn cell {list(anchor)} has no legal move over the level's enabled moves, so an agent there has no "
            "movement action at all. Open a neighbouring cell or enable a move into one.",
            code=ErrorCode.ARENA_INVALID,
            location=location,
        )
        return
    trap = reachable - connected
    if trap:
        errors.add(
            f"Free cell {list(min(trap))} can be entered from spawn cell {list(anchor)} but never left back to it over "
            "the level's enabled moves. Mark it blocked, open a way back, or enable the moves.",
            code=ErrorCode.ARENA_INVALID,
            location=location,
        )
        return
    # Authored item cells must be in the spawn's component, as fixed affordances are.
    appearance = level.items_appearance
    rules = []
    if appearance is not None:
        rules = appearance.items
    free_set = frozenset(free)
    for rule in rules:
        placement = rule.placement
        raw_cells: list[Any] = []
        if placement.mode == "fixed":
            raw_cells = list(placement.fixed_positions)
        elif placement.mode == "scripted":
            raw_cells = [event.position for event in placement.script]
        for raw_cell in raw_cells:
            cell = tuple(int(c) for c in raw_cell)
            if cell in free_set and cell not in connected:
                errors.add(
                    f"Item '{rule.item_type}' {placement.mode} placement cell {list(cell)} is not connected both ways to "
                    f"spawn cell {list(anchor)} over the level's enabled moves.",
                    code=ErrorCode.ARENA_INVALID,
                    location=location,
                )
                return
    # Random items can use any free cell; grid items can only use their spacing lattice.
    pocket = free_set - reachable
    for rule in rules:
        placement = rule.placement
        if placement.mode == "random":
            eligible = pocket
        elif placement.mode == "grid":
            eligible = frozenset(cell for cell in pocket if placement.matches_grid_spacing(cell))
        else:
            continue
        if eligible:
            errors.add(
                f"Free cell {list(min(eligible))} is unreachable from spawn cell {list(anchor)}, and random or grid item "
                "placement may put an item there. Mark the enclosed cells blocked or open a path to them.",
                code=ErrorCode.ARENA_INVALID,
                location=location,
            )
            return


def _validate_opening_hours(
    raw: RawConfigsV21,
    experiment_dir: Path,
    source_map: SourceMap | None,
    errors: CompilationErrorCollector,
) -> None:
    """Opening hours require active temporal mechanics and a 24-tick day.

    The affordance gate compiles `time_in_window` over hours 0-23 and the affordance token
    carries one open-hour lane per hour of a 24-tick day (`OPENING_HOURS_FEATURES`), so a
    level whose resolved day clock period is not 24 would read its schedule against the
    wrong clock. With no active clock, the gate does not enforce the schedule at all.
    """
    temporal_supported = raw.stratum.stratum.temporal_support == "enabled"
    for level_name, level in raw.levels.items():
        curriculum = level.curriculum.curriculum
        day_length = curriculum.day_length
        temporal_active = temporal_supported and curriculum.active_temporal
        fallback = str(experiment_dir / "levels" / level_name / "affordances")
        for index, affordance in enumerate(level.affordances.affordances):
            if not affordance.opening_hours.enabled:
                continue
            affordance_location = locate(source_map, f"levels/{level_name}/affordances:{affordance.name}", fallback)
            if not temporal_active:
                errors.add(
                    f"Affordance '{affordance.name}' enables opening_hours, but level '{level_name}' has no active clock. "
                    "Set opening_hours.enabled=false or enable temporal mechanics in both the stratum and curriculum.",
                    code=ErrorCode.AFFORDANCE_OPENING_HOURS_WITHOUT_CLOCK,
                    location=affordance_location,
                )
                continue
            if day_length is None or day_length == 24:
                continue
            key = f"levels/{level_name}/affordances:affordances[{index}].opening_hours"
            errors.add(
                f"Affordance '{affordance.name}' declares opening_hours, but level '{level_name}' has a day clock period of "
                f"{day_length}; opening hours currently require a 24-tick day period.",
                code=ErrorCode.AFFORDANCE_OPENING_HOURS_DAY_PERIOD,
                location=locate(source_map, key, affordance_location),
            )


def _validate_per_affordance_initial_values(raw: RawConfigsV21, source_map: SourceMap | None, errors: CompilationErrorCollector) -> None:
    """A per-affordance initial value names affordances the pack declares, and covers every one a level deploys.

    Keyed by affordance name, the mapping is pack scope while the rows are a level's: each
    level lowers it onto its own affordance slots. A row the level does not deploy and the
    mapping does not name is padding."""
    declared = {affordance.name for level in raw.levels.values() for affordance in level.affordances.affordances}
    for variable in raw.variables.declarations:
        initial = variable.initial_value
        if not isinstance(initial, dict):
            continue
        location = locate(source_map, variable_location_key(None, variable.id))
        unknown = sorted(set(initial) - declared)
        if unknown:
            errors.add(
                f"Variable '{variable.id}' declares an initial value for {unknown}, which no level of this pack declares "
                f"as an affordance. Declared affordances: {sorted(declared)}.",
                code=ErrorCode.VARIABLE_AFFORDANCE_INITIAL,
                location=location,
            )
        for level_name, level in raw.levels.items():
            missing = [name for name in level.curriculum.curriculum.enabled_affordances if name not in initial]
            if missing:
                errors.add(
                    f"Variable '{variable.id}' declares a per-affordance initial value, but level '{level_name}' deploys "
                    f"{missing} and the mapping names no value for them. Add a key for each affordance the level deploys.",
                    code=ErrorCode.VARIABLE_AFFORDANCE_INITIAL,
                    location=location,
                )


def _learner_cross_checks(
    level: CurriculumLevel,
    *,
    brain: BrainConfig,
    directory: Path,
    source_map: SourceMap | None,
    errors: CompilationErrorCollector,
) -> None:
    """Refuse geometry that cannot reach an update, even at the declared time limit."""
    prefix = f"levels/{level.name}"

    def at(path: str) -> str:
        family, _, field = path.partition(".")
        if family == "brain" and level.brain is None:
            return locate(source_map, f"brain:{field}", str(directory / "brain.yaml"))
        return locate(source_map, f"{prefix}/{family}:{field}", str(directory / prefix / f"{family}.yaml"))

    def label(path: str, value: object) -> str:
        return f"{path} ({value}) at {at(path)}"

    def refuse(code: ErrorCode, path: str, problem: str) -> None:
        errors.add(f"Level '{level.name}': {problem}", code=code, location=at(path))

    identity, learner = level.run.identity, level.learner
    worlds = identity.worlds
    limit = level.curriculum.curriculum.episode.time_limit
    update, replay = learner.update, learner.replay
    recurrent = brain.memory.type == "lstm"
    sequential = replay.type in ("sequential_uniform", "sequential_prioritized")

    if level.evaluation.seed == identity.seed:
        refuse(
            ErrorCode.EVALUATION_TRAINING_SEED_COLLISION,
            "evaluation.seed",
            f"{label('evaluation.seed', level.evaluation.seed)} must differ from {label('run.identity.seed', identity.seed)}.",
        )
    if recurrent != sequential:
        refuse(
            ErrorCode.REPLAY_KIND_INCOMPATIBLE,
            "learner.replay.type",
            f"{label('learner.replay.type', replay.type)} does not match {label('brain.memory.type', brain.memory.type)}. "
            "Sequential replay requires LSTM memory, and LSTM memory requires sequential replay.",
        )
    if (update.sequence_length is not None) != recurrent:
        refuse(
            ErrorCode.REPLAY_KIND_INCOMPATIBLE,
            "learner.update.sequence_length",
            f"{label('learner.update.sequence_length', update.sequence_length)} requires a positive length for LSTM memory "
            f"and null otherwise, but {label('brain.memory.type', brain.memory.type)}.",
        )
    if not sequential and replay.capacity < worlds:
        refuse(
            ErrorCode.FLAT_REPLAY_CAPACITY_BELOW_POPULATION,
            "learner.replay.capacity",
            f"{label('learner.replay.capacity', replay.capacity)} must be >= "
            f"{label('run.identity.worlds', worlds)} to retain every lane in a vector tick.",
        )

    horizon = label("run.identity.episodes", identity.episodes)
    time_limit = label("curriculum.episode.time_limit", limit)
    cadence = label("learner.update.train_frequency", update.train_frequency)
    max_ticks = identity.episodes * limit
    last_tick = max_ticks - max_ticks % update.train_frequency
    if sequential:
        code = ErrorCode.RECURRENT_REPLAY_UNTRAINABLE
    else:
        code = ErrorCode.FLAT_REPLAY_UNTRAINABLE
    if last_tick == 0:
        refuse(code, "learner.update.train_frequency", f"{horizon} x {time_limit} cannot reach {cadence}, the first training opportunity.")
        return

    if replay.type == "uniform" or replay.type == "prioritized":
        admitted = worlds * last_tick
        rows = min(admitted, replay.capacity)
    else:
        # Learner service precedes completed-lane admission on the update tick.
        prior_ticks = last_tick - 1
        earlier_ticks = min(prior_ticks, (identity.episodes - 1) * limit)
        admitted = earlier_ticks * worlds + (prior_ticks - earlier_ticks) * (worlds - 1)
        rows = min(admitted, replay.capacity)

    budget = (
        f"{horizon}, {time_limit}, {label('run.identity.worlds', worlds)}, and {cadence} allow "
        f"{rows} retained transitions at most through the last usable learner tick"
    )
    if sequential:
        budget += " (on that tick, recurrent replay only admits completed lanes after learning)"
    if rows < replay.min_size:
        refuse(code, "learner.replay.min_size", f"{budget}, fewer than {label('learner.replay.min_size', replay.min_size)}.")

    units = rows
    if replay.type == "sequential_uniform" or replay.type == "sequential_prioritized":
        window = update.sequence_length
        if window is None:
            return  # diagnosed by the memory check above
        if replay.sequence_mode == "fixed_full":
            sequence = label("learner.update.sequence_length", window)
            for path, value in (("learner.replay.capacity", replay.capacity), ("curriculum.episode.time_limit", limit)):
                if window > value:
                    refuse(
                        code,
                        "learner.update.sequence_length",
                        f"{sequence} exceeds {label(path, value)}: in fixed_full mode no full window can ever be stored.",
                    )
            if prior_ticks < window <= min(limit, replay.capacity):
                refuse(
                    code,
                    "learner.update.sequence_length",
                    f"{sequence} leaves no full window before the last training tick under {horizon}, {time_limit} and {cadence}.",
                )
            # A qualifying fragment spends at least one full window of the
            # retained row budget, and cannot contribute more than one episode.
            eligible = min(rows, (rows // window) * min(limit, prior_ticks))
            if window <= min(limit, replay.capacity, prior_ticks) and eligible < replay.min_size <= rows:
                refuse(
                    code,
                    "learner.replay.min_size",
                    f"{budget}, with {eligible} eligible transitions at most in fragments qualifying for "
                    f"{sequence} under {label('learner.replay.capacity', replay.capacity)}, fewer than "
                    f"{label('learner.replay.min_size', replay.min_size)}.",
                )
            units = max(0, rows - window + 1)

    successive = replay.type == "uniform"
    if replay.type in ("prioritized", "sequential_prioritized"):
        successive = replay.sampling_mode == SUCCESSIVE
    if successive and units < replay.batch_size:
        refuse(
            code,
            "learner.replay.batch_size",
            f"{budget}, at most {units} sampleable units, fewer than "
            f"{label('learner.replay.batch_size', replay.batch_size)} without replacement.",
        )


def validate_v21_semantics(raw: RawConfigsV21, experiment_dir: Path, source_map: SourceMap | None) -> None:
    """Validate v2.1 semantic constraints after typed config loading.

    ``source_map`` upgrades declaration identities to their actual file:line
    origins. Filesystem discovery and scope validation belong to the frontend.
    """
    errors = CompilationErrorCollector(stage=CompilationStage.SEMANTICS.label)

    temporal_supported = raw.stratum.stratum.temporal_support == "enabled"
    for level_name, level in raw.levels.items():
        day_length = level.curriculum.curriculum.day_length
        if temporal_supported and level.curriculum.curriculum.active_temporal:
            if day_length is None or day_length <= 0:
                errors.add(
                    "curriculum.day_length must be >0 when temporal_support is enabled and active_temporal=true.",
                    code=ErrorCode.TEMPORAL_DAY_LENGTH_MISSING,
                    location=locate(
                        source_map, f"levels/{level_name}/curriculum", str(experiment_dir / "levels" / level_name / "curriculum")
                    ),
                )

    # A multi_tick affordance needs a tick schedule to progress through. Without
    # active temporal mechanics its interaction can be started and never completes,
    # which is a config error the compiler should refuse rather than a runtime
    # behaviour to debug. The closed vocabulary has no hybrid fallback: every
    # multi_tick declaration requires active temporal mechanics.
    for level_name, level in raw.levels.items():
        temporal_active = temporal_supported and level.curriculum.curriculum.active_temporal
        if temporal_active:
            continue
        for affordance in level.affordances.affordances:
            if affordance.interaction_type == "multi_tick":
                errors.add(
                    (
                        f"Affordance '{affordance.name}' is interaction_type: multi_tick, but level "
                        f"'{level_name}' has no active temporal mechanics "
                        "(stratum.temporal_support='enabled' and curriculum.active_temporal=true). "
                        "A multi-tick interaction cannot progress without a tick schedule."
                    ),
                    code=ErrorCode.MULTI_TICK_REQUIRES_TEMPORAL,
                    location=locate(
                        source_map,
                        f"levels/{level_name}/affordances:{affordance.name}",
                        str(experiment_dir / "levels" / level_name / "affordances"),
                    ),
                )

    if raw.stratum.stratum.substrate.type == "aspatial":
        for level_name, level in raw.levels.items():
            if level.curriculum.curriculum.active_vision == "partial":
                errors.add(
                    "curriculum.active_vision 'partial' has nothing to filter on an aspatial substrate; "
                    "declare active_vision: global with vision_range: null.",
                    code=ErrorCode.VISION_INCOMPATIBLE,
                    location=locate(
                        source_map, f"levels/{level_name}/curriculum", str(experiment_dir / "levels" / level_name / "curriculum")
                    ),
                )

    for level in raw.levels.values():
        _learner_cross_checks(
            level,
            brain=raw.brain_for_level(level),
            directory=experiment_dir,
            source_map=source_map,
            errors=errors,
        )

    environment_location = locate(source_map, "environment", str(experiment_dir / "environment"))
    variables_location = locate(source_map, "variables", str(experiment_dir / "variables"))
    env_affordance_names = {a.name for a in raw.environment.environment.affordances}

    validate_item_placements(raw, experiment_dir, source_map, errors)
    _validate_item_arena(raw, source_map, errors)
    _validate_opening_hours(raw, experiment_dir, source_map, errors)
    _validate_per_affordance_initial_values(raw, source_map, errors)

    # A variable problem is one fix at one declaration, however many levels' bars name it: report
    # it once, naming those levels.
    variable_problems: dict[tuple[str, str], list[str]] = {}
    for level_name, level in raw.levels.items():
        for problem in meter_problems(level.bars, raw.variables.declarations):
            if problem.on_variable:
                problem_key = (problem.meter, problem.message)
                if problem_key not in variable_problems:
                    variable_problems[problem_key] = []
                variable_problems[problem_key].append(level_name)
    for (meter, message), levels in variable_problems.items():
        errors.add(
            f"{message} (bars of {', '.join(repr(name) for name in levels)}).",
            code=ErrorCode.METER_VARIABLE,
            location=locate(source_map, variable_location_key(None, meter), variables_location),
        )

    for level_name, level in raw.levels.items():
        level_dir = experiment_dir / "levels" / level_name

        level_affordance_names = {aff.name for aff in level.affordances.affordances}
        level_meter_names = {meter.name for meter in level.bars.meters}

        for problem in meter_problems(level.bars, raw.variables.declarations):
            if not problem.on_variable:
                errors.add(
                    f"Level bars do not resolve onto the pack's variables declaration at {variables_location}: {problem.message}.",
                    code=ErrorCode.METER_VOCAB_MISMATCH,
                    location=locate(
                        source_map,
                        f"levels/{level_name}/bars:{problem.meter}",
                        locate(source_map, f"levels/{level_name}/bars", str(level_dir / "bars")),
                    ),
                )

        if level_affordance_names != env_affordance_names:
            missing = env_affordance_names - level_affordance_names
            extra = level_affordance_names - env_affordance_names
            errors.add(
                f"Affordance vocabulary mismatch with environment declaration at {environment_location}.",
                code=ErrorCode.AFFORDANCE_VOCAB_MISMATCH,
                location=locate(source_map, f"levels/{level_name}/affordances", str(level_dir / "affordances")),
            )
            if missing:
                errors.add_hint(f"Missing affordances: {sorted(missing)}")
            if extra:
                errors.add_hint(f"Unexpected affordances: {sorted(extra)}")

        cascade_edges: dict[str, list[str]] = {}
        cascade_indices: dict[tuple[str, str], int] = {}
        for index, cascade in enumerate(level.bars.cascades):
            if cascade.source not in cascade_edges:
                cascade_edges[cascade.source] = []
            cascade_edges[cascade.source].append(cascade.target)
            cascade_indices[cascade.source, cascade.target] = index
        for cycle in _detect_cycles(cascade_edges):
            formatted = " -> ".join([*cycle, cycle[0]])
            index = cascade_indices[cycle[-1], cycle[0]]
            errors.add(
                f"Level bars contain a circular cascade: {formatted}",
                code=ErrorCode.CASCADE_CYCLE,
                location=locate(source_map, f"levels/{level_name}/bars:cascades[{index}]", str(level_dir / "bars")),
            )

        for index, modulation in enumerate(level.affordances.modulations):
            key = f"levels/{level_name}/affordances:modulations[{index}]"
            if modulation.bar not in level_meter_names:
                errors.add(
                    f"Modulation references unknown meter '{modulation.bar}'.",
                    code=ErrorCode.MODULATION_INVALID_REFERENCE,
                    location=locate(source_map, f"{key}.bar", str(level_dir / "affordances")),
                )
            for position, name in enumerate(modulation.affordances):
                if name not in level_affordance_names:
                    errors.add(
                        f"Modulation references unknown affordance '{name}'.",
                        code=ErrorCode.MODULATION_INVALID_REFERENCE,
                        location=locate(source_map, f"{key}.affordances[{position}]", str(level_dir / "affordances")),
                    )

        for aff in level.affordances.affordances:
            if getattr(aff, "opening_hours", None) is None:
                errors.add(
                    f"Affordance '{aff.name}' missing opening_hours.",
                    code=ErrorCode.AFFORDANCE_OPENING_HOURS_MISSING,
                    location=locate(source_map, f"levels/{level_name}/affordances:{aff.name}", str(level_dir / "affordances")),
                )
            # An interaction's write target resolves through the one namespace (stage 5),
            # which names an unknown target; a cost is paid from a meter.
            invalid_cost_meters = [name for name in aff.costs if name not in level_meter_names]
            if invalid_cost_meters:
                errors.add(
                    f"Affordance '{aff.name}' costs name {sorted(set(invalid_cost_meters))}, which are not meters of this level.",
                    code=ErrorCode.AFFORDANCE_INVALID_METER,
                    location=locate(source_map, f"levels/{level_name}/affordances:{aff.name}", str(level_dir / "affordances")),
                )

        normalized_enabled = set(level.curriculum.curriculum.enabled_affordances)
        invalid_enabled = normalized_enabled - env_affordance_names
        if invalid_enabled:
            errors.add(
                f"Invalid curriculum.enabled_affordances: unknown entries {sorted(invalid_enabled)}",
                code=ErrorCode.ENABLED_AFFORDANCES_INVALID,
                location=locate(source_map, f"levels/{level_name}/curriculum:enabled_affordances", str(level_dir / "curriculum")),
            )

        validate_arena_placement(level, locate(source_map, f"levels/{level_name}/arena", str(level_dir / "arena")), errors)

    for level_name, level in raw.levels.items():
        level_path = experiment_dir / "levels" / level_name / "drive"
        drive = getattr(level, "drive", None)

        if drive is None:
            errors.add(
                f"drive is required for level {level_name}.",
                code=ErrorCode.LEVEL_DRIVE_MISSING,
                location=locate(source_map, f"levels/{level_name}/drive", str(level_path)),
            )
            continue

        if getattr(drive, "extrinsic", None) is None:
            errors.add(
                f"drive.extrinsic is required for level {level_name}.",
                code=ErrorCode.LEVEL_DRIVE_EXTRINSIC_MISSING,
                location=locate(source_map, f"levels/{level_name}/drive", str(level_path)),
            )

        if getattr(drive, "intrinsic", None) is None:
            errors.add(
                f"drive.intrinsic is required for level {level_name}.",
                code=ErrorCode.LEVEL_DRIVE_INTRINSIC_MISSING,
                location=locate(source_map, f"levels/{level_name}/drive", str(level_path)),
            )

    errors.check_and_raise()
