"""Static, source-located level findings shared by the editor, CLI, checker and trainer."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from townlet.config.arena_config import GridArena
from townlet.config.stratum_config import BASE_POSITION_WIDTH
from townlet.config.variables_config import VariableBody
from townlet.substrate.continuous_geometry import ContinuousGeometry
from townlet.substrate.grid_geometry import DiscreteGridSubstrate
from townlet.training.reward_evidence import RewardLayout
from townlet.universe.compilers.observation import AliasedItemTypesReport, aliased_item_types, declared_traits
from townlet.universe.compilers.practice_reach import BATCHES, SAMPLES, WINDOW, changes_before, never_holds, stage_counts
from townlet.universe.dto.token_spec import token_identities
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationMessage
from townlet.universe.families import WORLD_VARIABLES
from townlet.universe.inspection import practice_readers
from townlet.universe.storage import learner_storage, replay_row_bytes, world_storage
from townlet.vfs.collections import CollectionLayout
from townlet.vfs.history import walk
from townlet.vfs.schema import VariableDef
from townlet.vfs.storage_dtype import NON_NUMERIC_TYPES
from townlet.vfs.vtc import AFFORDANCE_OCCUPANCY_COMPOSITIONS, CompiledVTCActionWrite, CompiledVTCTransitionRule
from townlet.world.expression.ast_nodes import ASTNode, Constant, FunctionCall, Variable, read_paths
from townlet.world.expression.proofs import constant_number, is_constant

if TYPE_CHECKING:
    from townlet.universe.compiled import CompiledUniverse
    from townlet.universe.source_map import SourceMap


@dataclass(frozen=True)
class CheckSaturation:
    field_path: str
    variable: str
    normalized: tuple[float, float]
    bounds: tuple[float, float]


def _observation_sources(universe: CompiledUniverse, level: CompiledUniverse.LevelMetadata) -> Iterator[tuple[str, str, VariableBody]]:
    # Keep the effective index for source lookup. The mark retains the file-local index.
    for i, variable in enumerate(WORLD_VARIABLES.read(universe.family_values).declarations):
        yield f"variables:declarations[{i}]", variable.id, variable
    deployed = set(level.settings.enabled_affordances)
    for i, group in enumerate(universe.groups.groups):
        if group.kind == "affordance" and group.name not in deployed:
            continue
        for j, member in enumerate(group.members):
            if isinstance(member, VariableBody):
                name = member.id
                if group.kind != "agent":
                    name = f"{group.name}.{name}"
                yield f"groups:groups[{i}].members[{j}]", name, member


def saturating_observations(universe: CompiledUniverse, level: CompiledUniverse.LevelMetadata) -> tuple[CheckSaturation, ...]:
    """Exposed bounded variables whose clipped normalization range is narrower than their bounds."""
    found: list[CheckSaturation] = []
    for path, name, variable in _observation_sources(universe, level):
        spec = variable.normalization
        if "agent" not in variable.exposed_to or variable.bounds is None or spec is None:
            continue
        if spec.kind not in ("minmax", "log_scaled") or not spec.clip:
            continue
        if not isinstance(spec.min, (int, float)) or not isinstance(spec.max, (int, float)):
            continue
        low, high = variable.bounds
        if spec.min > low or spec.max < high:
            found.append(CheckSaturation(path, name, (float(spec.min), float(spec.max)), (float(low), float(high))))
    return tuple(found)


def aliased_groups(universe: CompiledUniverse, level: CompiledUniverse.LevelMetadata) -> tuple[AliasedItemTypesReport, ...]:
    """Catalogued item types that act differently and that the level's brain observes as the same."""
    items = level.interactions.items
    if items is None:
        return ()
    groups = universe.group_table(level.level_name)
    identities = token_identities(
        affordances=level.affordances,
        groups=groups,
        enabled_affordances=level.settings.enabled_affordances,
        position_rank=level.token_spec.position_rank,
        compiled_effect_catalog=universe.compiled_effect_catalog,
        vfs_variables=level.vfs_variables,
        traits=declared_traits(universe.declared_variables, universe.declared_effects, level.affordances, universe.groups),
    )
    return aliased_item_types(groups, items.item_types, level.brain, identities)


def _resource_estimate(universe: CompiledUniverse, level: CompiledUniverse.LevelMetadata) -> str:
    """Count payloads, without assuming a particular device, memory allocator or training outcome."""
    spec = level.token_spec
    worlds = level.run.identity.worlds
    capacity = level.learner.replay.capacity
    census = spec.census
    largest = max(census, key=census.__getitem__)
    row_bytes = spec.total_dims * 4
    text = (
        f"Largest roster by count is {largest} ({census[largest]} {'slot' if census[largest] == 1 else 'slots'}). "
        f"{worlds} {'world' if worlds == 1 else 'worlds'} × {spec.total_dims} compact float32 values × 4 bytes = "
        f"{worlds * row_bytes} bytes per observation batch. At {capacity} {'transition' if capacity == 1 else 'transitions'}, "
        f"current and next observations alone use {capacity * 2 * row_bytes} bytes of replay payload."
    )
    evidence = RewardLayout.compile(level.reward_program)
    actions = level.runtime_action_space.actions
    movements = sum(action.delta is not None for action in actions)
    direction_bytes = level.substrate.position_dtype.itemsize
    if level.substrate.position_dtype.is_floating_point:
        direction_bytes = 4
    text += (
        f" Reward evidence for {len(evidence.term_ids)} terms adds {evidence.width * 4} bytes per transition, "
        f"{capacity * evidence.width * 4} bytes at capacity, beyond the 4-byte delivered reward."
        f" {len(actions)} actions including {movements} moves over {spec.position_rank} axes. "
        f"Movement table uses {len(actions) * spec.position_rank * direction_bytes} bytes. "
        f"Live masks use {worlds * len(actions)} bytes. "
        f"Successor masks use {capacity * len(actions)} bytes at capacity. {census['effect']} effect slots per world."
    )
    history = universe.vfs_history_spec
    if history:
        text += (
            f" History rings use {worlds} × {sum(history.values())} = {worlds * sum(history.values())} samples "
            f"plus {worlds * len(history)} cursors. Deepest ring {max(history.values())}. A lag reads one sample per world."
        )
        profiles = universe.compiled_vfs_profiles
        assert profiles is not None
        for profile in (profiles.global_profile, profiles.agent_profile):
            if profile is None:
                continue
            for variable in profile.variables:
                if variable.ast is None:
                    continue
                for node in walk(variable.ast):
                    if isinstance(node, FunctionCall) and node.function_name == "moving_average":
                        window = node.arguments[1]
                        assert isinstance(window, Constant) and type(window.value) is int
                        text += (
                            f" {variable.name} moving average reads {window.value} samples per world ({worlds * window.value} per batch)."
                        )
    table = level.group_table
    if table.rosters:
        width = max(len(roster.members) for roster in table.rosters)
        elements = worlds * table.arena_rows * width
        text += (
            f" Pooled item state uses {worlds} × {table.arena_rows} × {width} = {elements} elements "
            f"({elements * 4} bytes for the widest profile across all live rows)."
        )
    if table.collections:
        layout = CollectionLayout(
            table.collections, capacities={group.name: group.capacity for group in table.of_kind("item")}, arena_capacity=table.arena_rows
        )
        _, pairs, width = layout.shape(worlds=worlds)
        text += (
            f" Collection storage uses {worlds} × {pairs} × {width} = {worlds * pairs * width} elements "
            f"({worlds * pairs * width * 8} tensor bytes including owner references). "
            f"Largest collection has {max(c.capacity for c in table.collections)} slots."
        )
    policy = universe.exploration_policy_for_level(level.level_name)
    # Every replay row is counted, as a run that fills the buffer would hold them.
    learner = learner_storage(level, policy, worlds=worlds, transitions=capacity, device=torch.device("cpu"))
    learning = ", ".join(f"{need.what.lower()} {need.bytes}" for need in learner)
    held = sum(need.bytes for need in world_storage(universe, level, worlds=worlds))
    text += (
        f" All declared storage totals {held + sum(need.bytes for need in learner)} bytes: worlds {held}, {learning}. "
        "A launch compares what it will use with the memory its device has free."
    )
    return text


def _resource_warning(universe: CompiledUniverse, level: CompiledUniverse.LevelMetadata) -> str | None:
    """Highlight costly expansions. Crossing a warning threshold never changes admission."""
    spec = level.token_spec
    actions = len(level.runtime_action_space.actions)
    worlds = level.run.identity.worlds
    reasons = []
    offers = spec.census["affordance"]
    if offers > 100:
        reasons.append(f"{offers} affordances across {worlds} worlds use {worlds * offers * spec.position_rank} position entries")
    table = level.group_table
    item_types = len(table.of_kind("item"))
    variables = universe.declared_variables
    profiles = variables.storage_profile_count
    declarations = len(variables.declarations) + len(table.collections)
    if declarations > 200:
        reasons.append(f"{declarations} declarations including {len(table.collections)} collections")
    if item_types > 200:
        reasons.append(f"{item_types} item types share {table.arena_rows} pooled rows per world")
    if profiles > 200:
        reasons.append(f"{profiles} storage profiles in the VFS index")
    if spec.position_rank > BASE_POSITION_WIDTH or actions > 300:
        reasons.append(f"{spec.position_rank} axes and {actions} actions require {spec.position_rank * actions} movement entries")
    if spec.census["effect"] > 64:
        reasons.append(f"{worlds * spec.census['effect']} effect rows per batch")
    if spec.census["structure"] > 64:
        reasons.append(f"{worlds * spec.census['structure']} structure rows per batch")
    if universe.vfs_history_spec and max(universe.vfs_history_spec.values()) > 256:
        reasons.append(f"{worlds * sum(universe.vfs_history_spec.values())} history samples")
    for collection in table.collections:
        if collection.capacity > 256:
            reasons.append(f"{collection.path} reserves {collection.capacity} slots per eligible owner")
    world_bytes = sum(need.bytes for need in world_storage(universe, level, worlds=worlds))
    if world_bytes >= 2**30:
        reasons.append(f"{world_bytes} bytes of world storage")
    replay_bytes = replay_row_bytes(level) * level.learner.replay.capacity
    if replay_bytes >= 2**30:
        reasons.append(f"at least {replay_bytes} replay payload bytes at capacity")
    if not reasons:
        return None
    return "Large configuration. " + ". ".join(reasons) + ". Check the resource estimate against the intended device before running."


def _grid_travel_advice(level: CompiledUniverse.LevelMetadata) -> str | None:
    """Flag possible traps without requiring an author to provide a way back."""
    grid = level.substrate
    if not isinstance(grid, DiscreteGridSubstrate):
        return None
    moves = [
        a.delta
        for a in level.runtime_action_space.actions
        if a.delta is not None and a.enabled and grid.movement_is_possible(a.delta) and sum(step != 0 for step in a.delta) == 1
    ]
    has_walls = bool(grid.describe()["blocked"])
    limited = []
    for axis, (size, boundary) in enumerate(zip(grid.sizes, grid.boundaries, strict=True)):
        if size == 1:
            continue
        steps = {delta[axis] for delta in moves if delta[axis]}
        # Diagonal-only travel may fail to connect neighbouring cells. A one-way
        # lap can return through a wrap seam unless a wall breaks the loop.
        if not steps or (len(steps) == 1 and (boundary != "wrap" or has_walls)):
            limited.append(axis)
    if limited:
        advice = (
            f"Enabled movement on axes {limited} may leave destinations unreachable or prevent a return trip. "
            "Check one-way routes, stationary choices and the actions available at each stop."
        )
        if altering := _altering_functions(level):
            advice += f" This reads the actions alone. {altering} can change a move, so agents may travel where no action points."
        return advice
    return None


def _altering_functions(level: CompiledUniverse.LevelMetadata) -> str:
    movement = level.transition_schedule.movement_program
    if movement is None or not movement.altered_by:
        return ""
    names = movement.altered_by
    return f"{'Function' if len(names) == 1 else 'Functions'} {', '.join(names)}"


def _step_over_advice(level: CompiledUniverse.LevelMetadata) -> tuple[str, str] | None:
    """Where to report that agents can pass a target between two stops, and why. One report covers both causes."""
    space = level.substrate
    actions = [action for action in level.runtime_action_space.actions if action.enabled]
    if (
        not isinstance(space, ContinuousGeometry)
        or not level.settings.enabled_affordances
        or all(action.name != "INTERACT" for action in actions)
    ):
        return None
    reach, stride = space.interaction_radius, space.stride
    altering = _altering_functions(level)
    covered = reach
    if space.dimensions == 1:
        covered *= 2  # Reach from both stops closes the gap between them. With more axes a target can lie off the path.
    if stride > covered and any(action.delta is not None and any(action.delta) for action in actions):
        advice = (
            f"INTERACT reaches {reach:g} units and a standard move is {stride:g}, "
            "so an agent can pass over a target without stopping in reach."
        )
        if altering:
            advice += f" {altering} can lengthen a move further. Run check for the longest moves it samples."
        return "stratum:substrate.continuous.interaction_radius", advice
    if altering:
        return f"levels/{level.level_name}/movement", (
            f"{altering} can lengthen a move. INTERACT reaches {reach:g} units and a standard move is {stride:g}, "
            "so an agent can pass over a target when its move is longer than twice the reach. "
            "Run check for the longest moves it samples."
        )
    return None


def _spatial_disclosures(universe: CompiledUniverse, level: CompiledUniverse.LevelMetadata) -> Iterator[tuple[str, str]]:
    """Identify independent policy channels, including indirect reads of private state."""
    if level.arena is None:
        return
    prefix = f"levels/{level.level_name}/"
    radius = level.settings.vision_range
    arena = level.arena.arena
    if isinstance(arena, GridArena) and arena.blocked and radius is not None and arena.structure_disclosure == "whole_region":
        yield (
            f"{prefix}arena:structure_disclosure",
            "Whole-region structure rows preserve wall identity, including connections outside vision. "
            "Choose local disclosure to group only visible wall cells.",
        )
    deployed = set(level.settings.enabled_affordances)
    if not deployed:
        return
    legal = level.legality_program
    actions = level.runtime_action_space.actions
    enabled = {action.name for action in actions if action.enabled}
    space = level.substrate
    if isinstance(space, ContinuousGeometry) and radius is not None and "INTERACT" in enabled:
        sight = radius * (max(hi - lo for lo, hi in space.bounds) / 2.0)
        if space.interaction_radius > sight:
            yield (
                f"{prefix}level:vision_range",
                f"INTERACT can reach {space.interaction_radius:g} units, beyond the visible radius of {sight:g}. "
                "Its legal mask can disclose a target outside ordinary target rows.",
            )
    profiles = universe.compiled_vfs_profiles
    assert profiles is not None
    expressions = {
        var.name: var.ast
        for profile in (profiles.global_profile, profiles.agent_profile)
        if profile is not None
        for var in profile.variables
        if var.ast is not None
    }

    def readers() -> Iterator[tuple[str, str, ASTNode]]:
        for path, name, variable in _observation_sources(universe, level):
            if "agent" in variable.exposed_to and name in expressions:
                yield f"{path}.expression", f"Exposed reading {name}", expressions[name]
        custom = {action.name: index for index, action in enumerate(universe.actions.actions.custom_actions)}
        for slot, gate in legal.actions:
            if gate is not False:
                name = actions[slot].name
                yield f"actions:custom_actions[{custom[name]}].when", f"Legal mask for {name}", gate.expression.ast
        if "INTERACT" in enabled:
            for name, gate in legal.affordances:
                if gate is not False:
                    index = gate.affordance_row
                    yield f"{prefix}affordances:affordances[{index}].available_when", f"INTERACT mask at {name}", gate.expression.ast
        if level.interactions.items is not None:
            for index, selector in enumerate(level.interactions.items.actions):
                if selector.name in enabled:
                    yield f"items:actions[{index}].where", f"Legal mask for {selector.name}", selector.where.ast

    spatial_functions = {"distance_to_affordance", "direction_to_affordance", "in_range"}
    for path, channel, root in readers():
        targets: set[str] = set()
        pending = [root]
        seen: set[str] = set()
        while pending:
            for node in walk(pending.pop()):
                if isinstance(node, Variable) and node.name in expressions and node.name not in seen:
                    seen.add(node.name)
                    pending.append(expressions[node.name])
                if isinstance(node, FunctionCall) and node.function_name in spatial_functions:
                    target = node.arguments[0]
                    if isinstance(target, Constant) and isinstance(target.value, str) and target.value in deployed:
                        targets.add(target.value)
        if targets:
            detail = f"{channel} uses geometry for {', '.join(sorted(targets))}."
            if radius is not None:
                detail += " It can reveal positions beyond vision."
            yield (
                path,
                f"{detail} Filtering this channel leaves the ordinary target rows under the level's vision rules.",
            )


def _may_start_empty(variable: VariableDef, claim: CompiledVTCActionWrite) -> bool:
    """Whether any slot this claim looks at can start empty, which takes a value below zero in every element."""
    if variable.initial_value_mode is not None:
        return variable.initial_value_mode not in ("zeros", "ones", "eye")
    initial: Any = variable.default
    if variable.type == "scalar" and isinstance(initial, list):
        assert claim.affordance_index is not None  # The compiler binds every claim to its source's row.
        initial = initial[claim.affordance_index]  # One starting value per affordance.
    slots = [initial]
    if claim.composition == "capacity_claim":
        assert claim.clamp is not None
        slots = initial[: int(claim.clamp[1])]
    return any(bool((torch.tensor(slot) < 0).all()) for slot in slots)


def _never_lowers_below_zero(write: CompiledVTCActionWrite | CompiledVTCTransitionRule, day_length: int | None) -> bool:
    """Prove that a write to a number at zero or above leaves it there. Only a constant value is ever proved."""
    if write.clamp is not None:
        low, high = write.clamp
        if high < 0:
            return False
        if low >= 0:
            return True
    if write.composition == "max":
        return True
    if not is_constant(write.expression_ast):
        return False
    value = constant_number(write.expression_ast, day_length)
    return value is not None and value >= 0


def _claims_never_empty(universe: CompiledUniverse, level: CompiledUniverse.LevelMetadata) -> Iterator[tuple[str, str]]:
    """Numeric claims whose every slot is proved to stay at zero or above, where it counts as taken.

    Only action writes and rules can write affordance-scope state. An action writes its source's row alone. A rule
    can write every row. Other claims are no way out: while every slot is taken they write nothing. Every declared
    action counts, enabled here or not, so a release that another level enables keeps its claim quiet in this one.
    """
    schedule = level.transition_schedule
    actions = schedule.action_write_program.writes
    custom = {action.name: index for index, action in enumerate(universe.actions.actions.custom_actions)}
    variables = {variable.id: variable for variable in level.vfs_variables}
    for claim in actions:
        variable = variables[claim.variable_id]
        if claim.composition not in AFFORDANCE_OCCUPANCY_COMPOSITIONS or variable.type in NON_NUMERIC_TYPES:
            continue
        if claim.composition == "capacity_claim" and claim.clamp is not None and claim.clamp[1] == 0:
            continue  # An authored count of zero claims nothing on purpose.
        writes: list[CompiledVTCActionWrite | CompiledVTCTransitionRule] = [
            rule for rule in schedule.transition_rule_program.rules if rule.variable_id == claim.variable_id
        ]
        writes += [
            write
            for write in actions
            if (write.variable_id, write.affordance_index) == (claim.variable_id, claim.affordance_index)
            and write.composition not in AFFORDANCE_OCCUPANCY_COMPOSITIONS
        ]
        if variable.bounds is not None and variable.bounds[0] >= 0:
            # Bounds hold when a phase commits. Until then a claim composes on what the phase's earlier writes left.
            writes = [write for write in writes if write.phase == claim.phase]
        if _may_start_empty(variable, claim) or not all(_never_lowers_below_zero(write, level.settings.day_length) for write in writes):
            continue
        advice = "Give an empty slot an initial_value of -1."
        if variable.bounds is not None and variable.bounds[0] > -1:
            advice = "Give an empty slot an initial_value of -1 and lower the bounds to include it."
        yield (
            f"actions:custom_actions[{custom[claim.action_name]}].writes[{claim.write_index}]",
            f"Action '{claim.action_name}' can never claim '{claim.variable_id}' at {claim.source_affordance}. "
            f"A numeric slot is empty only below zero. Every slot here starts at zero or above "
            f"and no write takes it lower, so all of them count as taken. {advice}",
        )


def _payments(level: CompiledUniverse.LevelMetadata) -> dict[str, str]:
    """By source key, each expression that can change what the drive delivers, and the payment it belongs to."""
    rewards = level.reward_program
    delivered = {read.name for read in rewards.delivery.reads}
    found: dict[str, str] = {}
    for term in rewards.terms:
        weight = None
        if term.weight is not None and is_constant(term.weight.ast):
            weight = constant_number(term.weight.ast, level.settings.day_length)
        if weight == 0 or delivered.isdisjoint({"combined", term.ledger}):
            continue
        for expr in (term.when, term.value, term.weight):
            if expr is not None:
                found[expr.origin.pointer] = f"what drive term '{term.id}' pays"
    if rewards.weight is not None and not delivered.isdisjoint({"combined", "intrinsic"}):
        found[rewards.weight.origin.pointer] = "the curiosity weight"
    return found


def _mixed_stages(names: Sequence[str], values: Sequence[Any], eligibility: Sequence[Sequence[bool]]) -> tuple[str, str] | None:
    """Two stages with different values whose examples the replay rule admits together, or None."""
    for row in eligibility:
        admitted = [stage for stage, eligible in enumerate(row) if eligible]
        for stage in admitted:
            if values[stage] != values[admitted[0]]:
                return names[admitted[0]], names[stage]
    return None


def _changed_outcomes(universe: CompiledUniverse, level: CompiledUniverse.LevelMetadata) -> Iterator[tuple[str, str]]:
    """Each reward, curiosity weight and movement function that a change of stage can alter, and what replay then holds."""
    program = level.practice_program
    if program is None:
        return
    payments = _payments(level)
    movement = level.transition_schedule.movement_program
    running: set[str | None] = set()
    if movement is not None:
        enabled = {index for index, action in enumerate(level.runtime_action_space.actions) if action.enabled}
        running = {name for hook in (movement.move, movement.after_move) for action, name, _ in hook.attached() if action in enabled}
    values = {setting.variable: setting.values for setting in program.settings}
    reported: set[tuple[str, str]] = set()
    for entry in practice_readers(universe, level):
        site = entry.site
        if site is None or len(set(values[entry.setting])) == 1:
            continue
        if site.movement is not None and site.movement in running:
            changed, kept, mixed = f"what movement function '{site.movement}' does", "the results of their original moves", "results"
        elif site.key in payments:
            changed, kept, mixed = payments[site.key], "their original payments", "payments"
        else:
            continue
        if (entry.setting, entry.reader) in reported:
            continue  # One function can read the setting on several lines.
        reported.add((entry.setting, entry.reader))
        path = " → ".join((entry.setting, *entry.via, entry.reader))
        pair = _mixed_stages(program.stage_names, values[entry.setting], program.eligibility)
        batch = "The replay rule never puts both in one batch."
        if pair is not None:
            batch = f"The replay rule admits both, so a sampled batch can mix {mixed} from '{pair[0]}' and '{pair[1]}'."
        yield site.key, f"A change of practice stage can change {changed}: {path}. Examples already in replay keep {kept}. {batch}"


def _idle_transitions(level: CompiledUniverse.LevelMetadata, episodes: int) -> Iterator[tuple[str, str]]:
    """Practice transitions proved impossible in a run of ``episodes``. An undecided condition is left out."""
    plan, program = level.practice, level.practice_program
    if plan is None or program is None or episodes < 1:
        return
    worlds = level.run.identity.worlds
    run = f"{episodes} {'episode' if episodes == 1 else 'episodes'} of {worlds} {'world' if worlds == 1 else 'worlds'}"
    authored = {(entry.source, entry.order): index for index, entry in enumerate(plan.transitions)}
    for transition, condition in zip(program.transitions, program.conditions, strict=True):
        source, target = program.stage_names[transition.source], program.stage_names[transition.target]
        counts = stage_counts(program, transition.source, worlds=worlds, episodes=episodes)
        if counts is None:
            changes = changes_before(program, transition.source)
            reason = f"Practice changes at most once per batch, so '{source}' starts after at least {changes}, and this run has {run}."
        elif never_holds(condition, counts):
            limits = {
                "stage": f"stage is {counts.stage}",
                WINDOW: f"window_count is at most {counts.window}, the window size",
                BATCHES: f"batches_at_stage is at most {counts.batches}",
                SAMPLES: f"samples_at_stage is at most {counts.samples}",
            }
            if counts.window < program.window_size:
                limits[WINDOW] = f"window_count is at most {counts.window} (the window size is {program.window_size})"
            names = read_paths(condition.ast)
            stated = ". ".join(text for name, text in limits.items() if name in names)
            reason = f"Its condition is false for every count that {run} can reach{f': {stated}' if stated else ''}."
        else:
            continue
        key = f"levels/{level.level_name}/practice:transitions[{authored[source, transition.order]}].when"
        yield key, f"The practice transition '{source}' → '{target}' can never happen. {reason}"


def level_advisories(
    universe: CompiledUniverse, level: CompiledUniverse.LevelMetadata, sources: SourceMap, *, episodes: int
) -> Iterator[CompilationMessage]:
    """Render the same facts for a recorded artifact or a freshly selected launch view.

    ``episodes`` is how many the run plays in all. A launch can play more or fewer than the level declares.
    """
    name = level.level_name

    def message(code: ErrorCode, text: str, key: str) -> CompilationMessage:
        origin = sources.lookup_origin(key)
        if origin is None:
            raise ValueError(f"Missing declaration origin for {key}")
        # The merged index selects the source mark. Editors need the index in that file.
        family, _, _ = key.partition(":")
        return CompilationMessage(code, f"[{name}] {text}", origin.location, field_path=f"{family}:{origin.pointer}", column=origin.column)

    prefix = f"levels/{name}/"
    encoder = f"{prefix}brain:encoder"
    if travel := _grid_travel_advice(level):
        yield message(ErrorCode.GRID_TRAVEL, travel, f"{prefix}level:enabled_actions")
    if passing := _step_over_advice(level):
        key, explanation = passing
        yield message(ErrorCode.STEP_OVER_TARGET, explanation, key)
    for key, explanation in _spatial_disclosures(universe, level):
        yield message(ErrorCode.SPATIAL_DISCLOSURE, explanation, key)
    for key, explanation in _claims_never_empty(universe, level):
        yield message(ErrorCode.CLAIM_NEVER_EMPTY, explanation, key)
    for key, explanation in _changed_outcomes(universe, level):
        yield message(ErrorCode.PRACTICE_CHANGES_OUTCOME, explanation, key)
    for key, explanation in _idle_transitions(level, episodes):
        yield message(ErrorCode.PRACTICE_CONDITION_NEVER_HOLDS, explanation, key)
    if level.reward_program.potentials and not level.reward_program.identity_delivery:
        yield message(
            ErrorCode.POTENTIAL_DELIVERY,
            f"drive.delivery {level.drive.delivery!r} transforms a reward with potential shaping. "
            "This can change the optimal policy. Use 'combined' to preserve the additive guarantee.",
            f"{prefix}drive:delivery",
        )
    for note in level.token_advisories:
        yield message(ErrorCode.TOKEN_CENSUS, note, f"{encoder}.aggregator.type")
    for degradation in level.binding_degradations:
        field = "slot_identity"
        if degradation.kind == "sums_only":
            field = "row_encoder.mode"
        yield message(ErrorCode.TOKEN_BINDING_DEGRADED, degradation.line, f"{encoder}.{field}")
    for saturation in saturating_observations(universe, level):
        low, high = saturation.normalized
        bound_low, bound_high = saturation.bounds
        for edge, clipped, start, end in (
            ("min", low > bound_low, bound_low, low),
            ("max", high < bound_high, high, bound_high),
        ):
            if clipped:
                yield message(
                    ErrorCode.OBSERVATION_CLIPPED,
                    f"{saturation.variable} publishes the same observation from {start:g} to {end:g}. "
                    f"The clipped range is [{low:g}, {high:g}] and the declared bounds are [{bound_low:g}, {bound_high:g}].",
                    f"{saturation.field_path}.normalization.{edge}",
                )
    aliases = aliased_groups(universe, level)
    if aliases:
        catalog = universe.items_catalog
        assert catalog is not None
        keys = {item.id: f"items:item_types[{i}].id" for i, item in enumerate(catalog.item_types)}
        for report in aliases:
            first, second = report.types
            yield message(
                ErrorCode.ITEM_TYPES_ALIASED,
                f"{report.text} See also {second} at {sources.lookup(keys[second])}.",
                keys[first],
            )
    yield message(ErrorCode.RESOURCE_ESTIMATE, _resource_estimate(universe, level), f"{prefix}learner:replay.capacity")
    if cost := _resource_warning(universe, level):
        yield message(ErrorCode.RESOURCE_WARNING, cost, f"{prefix}learner:replay.capacity")
