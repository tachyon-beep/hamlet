"""Strict semantic helpers for universe compilation."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from townlet.config.arena_config import (
    BoxZone,
    ContinuousArena,
    FixedPlacement,
    GridArena,
    GridBox,
    GridCell,
    RandomSpawn,
    grid_axis_sizes,
    in_box,
)
from townlet.config.brain_config import BrainConfig
from townlet.numeric import require_float32
from townlet.substrate.base import SpatialSubstrate
from townlet.substrate.grid_geometry import DiscreteGridSubstrate
from townlet.substrate.grid_sampling import placement_regions
from townlet.training.opportunity import forced_by_bounds, training_opportunity
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationErrorCollector, CompilationMessage
from townlet.universe.parsed_pack import ParsedLevel, ParsedPack
from townlet.universe.source_map import SourceMap, locate, variable_location_key
from townlet.universe.stages import CompilationStage
from townlet.universe.validation.grid_routes import first_intersection, isolated_boxes, isolated_lattice, isolated_placement
from townlet.universe.validation.grid_visibility import local_overflow
from townlet.universe.validation.item_supply import replaceable_creations
from townlet.world.expression.checked import Expr


def validate_item_placements(
    raw: ParsedPack,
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


def _validate_item_arena(raw: ParsedPack, source_map: SourceMap | None, errors: CompilationErrorCollector) -> None:
    """A positive arena capacity requires both item behaviour and item groups."""
    items = raw.items
    if items is None or not items.has_arena:
        return
    location = locate(source_map, "items:arena_capacity", locate(source_map, "items"))
    if not items.item_types:
        errors.add(
            "items.arena_capacity is positive but item_types is empty. Declare matching item types and item groups, "
            "set arena_capacity and max_items_in_world to 0, or omit the item catalog.",
            code=ErrorCode.ITEM_ARENA_CATALOG_EMPTY,
            location=location,
        )
    if not raw.groups.of_kind("item"):
        errors.add(
            f"The catalog requests {items.arena_capacity} arena slots but the pack has no item group. "
            "Declare a group of kind item with its matching behaviour, or set arena_capacity and max_items_in_world to 0.",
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
        for axis, (coordinate, (low, high)) in enumerate(zip(position, arena.bounds, strict=True)):
            if not low <= coordinate <= high:
                return "lies outside the continuous bounds"
            if float(coordinate) != coordinate:
                return f"cannot distinguish fixed coordinate {coordinate} on axis {axis} in float64 storage"
    return None


def grid_zone_error(arena: GridArena, box: GridBox) -> str | None:
    low, high = box
    sizes = arena.sizes
    if len(low) != len(sizes) or len(high) != len(sizes):
        return f"must have rank {len(sizes)} at both corners"
    if any(not (0 <= lo < size and 0 <= hi < size) for lo, hi, size in zip(low, high, sizes, strict=True)):
        return "has a corner outside the grid"
    if any(lo > hi for lo, hi in zip(low, high, strict=True)):
        return "has inverted corners"
    return None


def grid_cell_error(cell: GridCell, sizes: GridCell) -> str | None:
    """Check a declared coordinate before enumerating regions or placing entities."""
    if len(cell) != len(sizes):
        return f"must have rank {len(sizes)}"
    if any(not 0 <= coordinate < size for coordinate, size in zip(cell, sizes, strict=True)):
        return "lies outside the grid"
    return None


def _zone_label(zone: str | None) -> str:
    if zone is None:
        return "zone: null"
    return f"zone '{zone}'"


def _can_exhaust(arena: GridArena, zone: str | None, earlier: list[str | None], fixed: set[GridCell], free: int) -> bool:
    """Could distinct earlier draws take *all* remaining cells in this zone?

    Every earlier prefix passed the same check. A covering matching can be
    realised in draw order. Give a matched draw its cell. If an unmatched
    draw takes a reserved cell, its later owner becomes unmatched instead.
    A preference order listing the chosen cells first produces that trace.
    """
    if len(earlier) < free:
        return False
    if earlier.count(zone) >= free:
        return True

    # Only a zone with at most one cell per earlier draw reaches this point.
    candidates = arena.zone_cells(zone).difference(fixed)
    edges: dict[str | None, tuple[GridCell, ...]] = {}
    for name in dict.fromkeys(earlier):
        other = arena.zone(name)
        if isinstance(other, BoxZone):
            edges[name] = tuple(cell for cell in candidates if in_box(cell, other.box))
        else:
            edges[name] = tuple(candidates.intersection(other.cells))
    if len(set().union(*edges.values())) < free:
        return False

    assigned: dict[GridCell, int] = {}

    def match(draw: int, seen: set[GridCell]) -> bool:
        for cell in edges[earlier[draw]]:
            if cell in seen:
                continue
            seen.add(cell)
            if cell not in assigned or match(assigned[cell], seen):
                assigned[cell] = draw
                return True
        return False

    for index in range(len(earlier)):
        if match(index, set()) and len(assigned) == free:
            return True
    return False


def _validate_grid_capacity(
    arena: GridArena, draws: list[str | None], fixed_cells: set[GridCell], location: str, errors: CompilationErrorCollector
) -> None:
    """Prove each placement can proceed, without re-rolling earlier choices."""
    free = {zone: arena.zone_capacity(zone, fixed_cells) for zone in dict.fromkeys(draws)}
    for index, zone in enumerate(draws):
        if free[zone] > index or not _can_exhaust(arena, zone, draws[:index], fixed_cells, free[zone]):
            continue
        label = _zone_label(zone)
        if zone is None:
            label = f"the whole arena ({label})"
        prior = ", ".join(f"{count} × {_zone_label(other)}" for other, count in Counter(draws[:index]).items())
        reason = "No placement is possible."
        if free[zone]:
            reason = f"Earlier draws ({prior}) can occupy all of them."
        errors.add(
            f"Grid capacity exceeded in {label} at draw {index + 1}: {free[zone]} cell(s) free after walls and fixed affordances. {reason}",
            code=ErrorCode.GRID_CAPACITY_EXCEEDED,
            location=location,
        )
        return


def validate_arena_placement(level: ParsedLevel, location: str, errors: CompilationErrorCollector, *, source_map: SourceMap | None) -> None:
    """Check the arena against the level roster and its own geometry."""
    if level.arena is None:
        return
    arena = level.arena.arena
    entries = arena.placement.affordances
    enabled = set(level.settings.enabled_affordances)
    declared = {affordance.name for affordance in level.affordances.affordances}
    roster = f"levels/{level.name}/arena:placement.affordances"
    if missing := (enabled & declared) - entries.keys():
        errors.add(
            f"Arena placement missing enabled affordances: {sorted(missing)}.",
            code=ErrorCode.ARENA_PLACEMENT_ROSTER,
            location=locate(source_map, roster, location),
        )
    for name in entries:
        if name not in declared:
            description = "undeclared affordances"
        elif name not in enabled:
            description = "affordances not enabled"
        else:
            continue
        errors.add(
            f"Arena placement {description}: {[name]}.",
            code=ErrorCode.ARENA_PLACEMENT_ROSTER,
            location=locate(source_map, f"{roster}.{name}", location),
        )

    grid_valid = True
    if isinstance(arena, GridArena):
        for cell in arena.blocked:
            if message := grid_cell_error(cell, arena.sizes):
                errors.add(f"Blocked cell {list(cell)} {message}.", code=ErrorCode.ARENA_INVALID, location=location)
                grid_valid = False
        partial_local = arena.structure_disclosure == "local" and level.settings.vision_range is not None
        if grid_valid and not partial_local and (count := len(arena.blocked_regions())) > arena.max_structure_regions:
            errors.add(
                f"Grid has {count} blocked region{'s' if count != 1 else ''}, "
                f"exceeding arena.max_structure_regions={arena.max_structure_regions}.",
                code=ErrorCode.GRID_CAPACITY_EXCEEDED,
                location=locate(source_map, f"levels/{level.name}/arena:max_structure_regions", location),
            )
            grid_valid = False
        for zone, declaration in arena.zones.items():
            if isinstance(declaration, BoxZone):
                if message := grid_zone_error(arena, declaration.box):
                    errors.add(f"Grid zone {zone} {message}.", code=ErrorCode.ARENA_INVALID, location=location)
                    grid_valid = False
            else:
                for cell in declaration.cells:
                    if message := grid_cell_error(cell, arena.sizes):
                        errors.add(f"Grid zone {zone} cell {list(cell)} {message}.", code=ErrorCode.ARENA_INVALID, location=location)
                        grid_valid = False
    else:
        for axis, bound in enumerate(arena.bounds):
            try:
                for value in bound:
                    require_float32(value, field=f"bounds[{axis}]")
            except ValueError as exc:
                # Spatial VFS readings must stay representable when lowered to float32.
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
        if arena.sparse_placement:
            canonical = arena.lower_zones()
            try:
                if isinstance(spawn, RandomSpawn) and (arena.placement.resample == "never" or not spawn.avoid_affordances):
                    placement_regions(canonical, [spawn.zone])
                    if spawn.avoid_affordances:
                        draws = draws[:-1]
                placement_regions(canonical, draws)
            except ValueError as exc:
                errors.add(str(exc), code=ErrorCode.CONFIG_LIMIT_EXCEEDED, location=location)
        if isinstance(spawn, RandomSpawn) and not spawn.avoid_affordances and not arena.zone_capacity(spawn.zone, set()):
            errors.add(
                f"Grid capacity exceeded: Spawn {_zone_label(spawn.zone)} has no unblocked cells.",
                code=ErrorCode.GRID_CAPACITY_EXCEEDED,
                location=location,
            )


def validate_level_actions(
    level: ParsedLevel,
    substrate: SpatialSubstrate,
    raw: ParsedPack,
    location: str,
    errors: CompilationErrorCollector,
) -> None:
    """Check action names and physical walls independently of one-way or stationary play."""
    actions = substrate.get_default_actions()
    enabled_actions = level.settings.enabled_actions
    custom_names = {action.name for action in raw.actions.actions.custom_actions}
    vocabulary = custom_names | {action.name for action in actions}
    if raw.items is not None:
        vocabulary.update(raw.items.action_names())
    unknown = [(i, name) for i, name in enumerate(enabled_actions.custom) if name not in vocabulary]
    for index, name in unknown:
        errors.add(
            f"Unknown action {name!r} in level.enabled_actions.custom. Available actions: {sorted(vocabulary)}.",
            code=ErrorCode.ENABLED_ACTIONS_INVALID,
            location=locate(raw.source_map, f"levels/{level.name}/level:enabled_actions.custom[{index}]"),
        )
    if unknown:
        return
    if level.arena is None or not isinstance(level.arena.arena, GridArena):
        return
    arena = level.arena.arena
    assert isinstance(substrate, DiscreteGridSubstrate)
    if arena.structure_disclosure == "local" and level.settings.vision_range is not None:
        overflow = local_overflow(arena, substrate, level.settings.vision_range)
        if overflow is not None:
            observer, count = overflow
            errors.add(
                f"Grid has {count} visible fragment{'s' if count != 1 else ''} at {list(observer)}, "
                f"exceeding arena.max_structure_regions={arena.max_structure_regions}.",
                code=ErrorCode.GRID_CAPACITY_EXCEEDED,
                location=locate(raw.source_map, f"levels/{level.name}/arena:max_structure_regions", location),
            )
    isolated = isolated_boxes(arena, substrate.enable_diagonals)
    if isolated is None:
        return
    anchor, pockets = isolated
    entries = [("Spawn", arena.spawn), *((f"Affordance '{name}'", entry) for name, entry in arena.placement.affordances.items())]
    for subject, entry in entries:
        first = isolated_placement(pockets, arena, entry)
        if first is None:
            continue
        if isinstance(entry, FixedPlacement):
            label = f"fixed position {entry.at}"
        else:
            label = _zone_label(entry.zone)
        if subject == "Spawn":
            problem = f"is not connected through the walls between cells {list(anchor)} and {list(first)}"
        else:
            problem = f"is unreachable from spawn cell {list(anchor)} through the walls (e.g. cell {list(first)})"
        errors.add(f"{subject} {label} {problem}.", code=ErrorCode.ARENA_INVALID, location=location)
        return

    if level.items_appearance is None:
        return
    creations = replaceable_creations(raw, level)
    for rule in level.items_appearance.items:
        placement = rule.placement
        raw_cells: list[Any] = []
        if placement.mode == "fixed":
            raw_cells = list(placement.fixed_positions)
        elif placement.mode == "scripted":
            raw_cells = [event.position for event in placement.script]
        for raw_cell in raw_cells:
            cell = tuple(int(c) for c in raw_cell)
            if first_intersection(pockets, [(cell, cell)]) is not None:
                errors.add(
                    f"Item '{rule.item_type}' {placement.mode} placement cell {list(cell)} is not connected to "
                    f"spawn cell {list(anchor)} through the walls.",
                    code=ErrorCode.ARENA_INVALID,
                    location=location,
                )
                return
        # Random items can use any free cell. Grid items use their spacing lattice.
        if placement.mode not in ("random", "grid"):
            continue
        supply = ""
        if rule.spawn_count == 0:
            # An empty rule places nothing until a created object departs under its schedule.
            if rule.schedule is None or rule.item_type not in creations:
                continue
            supply = (
                f" The rule starts with none, but the command at {locate(raw.source_map, creations[rule.item_type])} can create "
                f"one, and the {rule.schedule.type} schedule replaces it when it departs."
            )
        first = isolated_lattice(pockets, placement.grid_spacing if placement.mode == "grid" else 1)
        if first is not None:
            errors.add(
                f"Free cell {list(first)} is unreachable from spawn cell {list(anchor)}, and the {placement.mode} placement of "
                f"item '{rule.item_type}' may put one there.{supply} Mark the enclosed cells blocked or open a path to them.",
                code=ErrorCode.ARENA_INVALID,
                location=location,
            )
            return


def _validate_per_affordance_initial_values(raw: ParsedPack, source_map: SourceMap | None, errors: CompilationErrorCollector) -> None:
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
            missing = [name for name in level.settings.enabled_affordances if name not in initial]
            if missing:
                errors.add(
                    f"Variable '{variable.id}' declares a per-affordance initial value, but level '{level_name}' deploys "
                    f"{missing} and the mapping names no value for them. Add a key for each affordance the level deploys.",
                    code=ErrorCode.VARIABLE_AFFORDANCE_INITIAL,
                    location=location,
                )


def validate_resolved_training(raw: ParsedPack, levels: Mapping[str, Mapping[str, Expr]], errors: CompilationErrorCollector) -> None:
    """Check training on both fresh and artifact resolution, after binding the actual stop expressions."""
    bounds = {v.id: v.bounds for v in raw.variables.declarations if v.scope in ("agent", "global") and v.bounds is not None}
    for name, level in raw.levels.items():
        guaranteed = None
        if level.terminals is not None:
            conditions = level.terminals.terminals
            for index, condition in enumerate(conditions.conditions):
                expr = levels[name][f"levels/{name}/terminals:conditions[{index}].when"]
                if condition.id in conditions.stops and forced_by_bounds(expr.ast, bounds):
                    guaranteed = f"stop {condition.id!r} ({condition.when}) at {expr.origin.location} is guaranteed on tick one by bounds"
                    break
        _learner_cross_checks(
            level,
            brain=raw.brain_for_level(level),
            directory=raw.experiment_dir,
            source_map=raw.source_map,
            errors=errors,
            guaranteed=guaranteed,
        )


def _learner_cross_checks(
    level: ParsedLevel,
    *,
    brain: BrainConfig,
    directory: Path,
    source_map: SourceMap | None,
    errors: CompilationErrorCollector,
    guaranteed: str | None,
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
    limit = level.settings.episode.time_limit
    update, replay = learner.update, learner.replay
    recurrent = brain.memory.type == "lstm"
    sequential = replay.type in ("sequential_uniform", "sequential_prioritized")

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
    time_limit = label("level.episode.time_limit", limit)
    cadence = label("learner.update.train_frequency", update.train_frequency)
    if guaranteed:
        limit = 1
        time_limit += f" reduced to one tick because {guaranteed}"
    opportunity = training_opportunity(learner, worlds=worlds, episodes=identity.episodes, limit=limit, ticks=0, retained=0, budget=None)
    if sequential:
        code = ErrorCode.RECURRENT_REPLAY_UNTRAINABLE
    else:
        code = ErrorCode.FLAT_REPLAY_UNTRAINABLE
    if opportunity.last_update_tick is None:
        refuse(
            code,
            "learner.update.train_frequency",
            f"{horizon} x {time_limit} cannot reach {cadence}, the first training opportunity. "
            f"At most {opportunity.max_additional_transitions} transition(s) for {label('learner.replay.min_size', replay.min_size)}.",
        )
        return
    prior_ticks = opportunity.last_update_tick - 1
    rows = opportunity.max_retained_at_update

    budget = (
        f"{horizon}, {time_limit}, {label('run.identity.worlds', worlds)}, and {cadence} allow "
        f"{rows} retained transitions at most through the last usable learner tick"
    )
    if sequential:
        budget += " (on that tick, recurrent replay only admits completed lanes after learning)"
    if rows < replay.min_size:
        refuse(code, "learner.replay.min_size", f"{budget}, fewer than {label('learner.replay.min_size', replay.min_size)}.")

    units = opportunity.max_units_at_update
    if replay.type == "sequential_uniform" or replay.type == "sequential_prioritized":
        window = update.sequence_length
        if window is None:
            return  # diagnosed by the memory check above
        if replay.sequence_mode == "fixed_full":
            sequence = label("learner.update.sequence_length", window)
            for path, value in (("learner.replay.capacity", replay.capacity), ("level.episode.time_limit", limit)):
                if window > value:
                    refuse(
                        code,
                        "learner.update.sequence_length",
                        f"{sequence} exceeds {time_limit if path == 'level.episode.time_limit' else label(path, value)}: "
                        "in fixed_full mode no full window can ever be stored.",
                    )
            if prior_ticks < window <= min(limit, replay.capacity):
                refuse(
                    code,
                    "learner.update.sequence_length",
                    f"{sequence} leaves no full window before the last training tick under {horizon}, {time_limit} and {cadence}.",
                )
            # A qualifying fragment spends at least one full window of the
            # retained row budget, and cannot contribute more than one episode.
            eligible = opportunity.max_eligible_at_update
            if window <= min(limit, replay.capacity, prior_ticks) and eligible < replay.min_size <= rows:
                refuse(
                    code,
                    "learner.replay.min_size",
                    f"{budget}, with {eligible} eligible transitions at most in fragments qualifying for "
                    f"{sequence} under {label('learner.replay.capacity', replay.capacity)}, fewer than "
                    f"{label('learner.replay.min_size', replay.min_size)}.",
                )

    if opportunity.minimum_units > 1 and units < opportunity.minimum_units:
        refuse(
            code,
            "learner.replay.batch_size",
            f"{budget}, at most {units} sampleable units, fewer than "
            f"{label('learner.replay.batch_size', replay.batch_size)} without replacement.",
        )


def validate_evaluation_inputs(raw: ParsedPack, source_map: SourceMap | None, errors: CompilationErrorCollector) -> None:
    """Check held-out IDs and the effective protocol for both source and artifact inputs."""
    for level in raw.levels.values():
        identity = level.run.identity
        if level.evaluation.seed == identity.seed:
            evaluation = locate(source_map, f"levels/{level.name}/evaluation:seed")
            run = locate(source_map, f"levels/{level.name}/run:identity.seed")
            errors.add(
                f"Level '{level.name}': evaluation.seed ({level.evaluation.seed}) at {evaluation} "
                f"must differ from run.identity.seed ({identity.seed}) at {run}.",
                code=ErrorCode.EVALUATION_TRAINING_SEED_COLLISION,
                location=evaluation,
            )
        for index, world in enumerate(raw.evaluation_worlds.world_ids):
            if identity.contains_world(world):
                location_run = locate(source_map, f"levels/{level.name}/run:identity.worlds")
                errors.add(
                    f"Evaluation world {world!r} overlaps the training roster for level {level.name!r} "
                    f"at {location_run}. Declare IDs disjoint from every training level.",
                    code=ErrorCode.EVALUATION_WORLD_OVERLAP,
                    location=locate(source_map, f"evaluation_worlds:world_ids[{index}]"),
                )


def validate_pack_semantics(raw: ParsedPack, experiment_dir: Path, source_map: SourceMap | None) -> None:
    """Validate semantic constraints after typed config loading.

    ``source_map`` upgrades declaration identities to their actual file:line
    origins. Filesystem discovery and scope validation belong to the frontend.
    """
    errors = CompilationErrorCollector(stage=CompilationStage.SEMANTICS.label)

    validate_evaluation_inputs(raw, source_map, errors)

    if raw.stratum.stratum.substrate.type == "aspatial":
        for level_name, level in raw.levels.items():
            if level.settings.active_vision == "partial":
                errors.add(
                    CompilationMessage(
                        ErrorCode.VISION_INCOMPATIBLE,
                        "level.active_vision 'partial' has nothing to filter on an aspatial substrate. "
                        "Declare active_vision: global with vision_range: null.",
                        locate(
                            source_map, f"levels/{level_name}/level:active_vision", str(experiment_dir / "levels" / level_name / "level")
                        ),
                        suggested_edit="active_vision: global\nvision_range: null",
                    )
                )

    if raw.stratum.stratum.temporal_support == "disabled":
        for level_name, level in raw.levels.items():
            if level.settings.active_temporal:
                errors.add(
                    CompilationMessage(
                        ErrorCode.CLOCK_INCOMPATIBLE,
                        "level.active_temporal is true, but stratum.temporal_support is 'disabled', so the level has no clock to activate. "
                        "Declare active_temporal: false with day_length: null, or set stratum.temporal_support to 'enabled'.",
                        locate(
                            source_map, f"levels/{level_name}/level:active_temporal", str(experiment_dir / "levels" / level_name / "level")
                        ),
                        suggested_edit="active_temporal: false\nday_length: null",
                    )
                )

    groups_location = locate(source_map, "groups", str(experiment_dir / "groups"))
    env_affordance_names = {a.name for a in raw.groups.affordances}

    validate_item_placements(raw, experiment_dir, source_map, errors)
    _validate_item_arena(raw, source_map, errors)
    _validate_per_affordance_initial_values(raw, source_map, errors)

    for level_name, level in raw.levels.items():
        level_dir = experiment_dir / "levels" / level_name

        level_affordance_names = {aff.name for aff in level.affordances.affordances}

        if level_affordance_names != env_affordance_names:
            missing = env_affordance_names - level_affordance_names
            extra = level_affordance_names - env_affordance_names
            location = locate(source_map, f"levels/{level_name}/affordances:affordances", str(level_dir / "affordances"))
            errors.add(
                f"Affordance vocabulary mismatch with groups declaration at {groups_location}.",
                code=ErrorCode.AFFORDANCE_VOCAB_MISMATCH,
                location=location,
            )
            if missing:
                errors.add_hint(CompilationMessage(ErrorCode.AFFORDANCE_HINT, f"Missing affordances: {sorted(missing)}", location))
            if extra:
                errors.add_hint(CompilationMessage(ErrorCode.AFFORDANCE_HINT, f"Unexpected affordances: {sorted(extra)}", location))

        normalized_enabled = set(level.settings.enabled_affordances)
        invalid_enabled = normalized_enabled - env_affordance_names
        if invalid_enabled:
            errors.add(
                f"Invalid level.enabled_affordances: unknown entries {sorted(invalid_enabled)}",
                code=ErrorCode.ENABLED_AFFORDANCES_INVALID,
                location=locate(source_map, f"levels/{level_name}/level:enabled_affordances", str(level_dir / "level")),
            )

        validate_arena_placement(
            level, locate(source_map, f"levels/{level_name}/arena", str(level_dir / "arena")), errors, source_map=source_map
        )

    errors.check_and_raise()
