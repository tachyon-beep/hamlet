"""Branch one seeded physical world to compare legal actions, not their observations."""

from collections.abc import Iterable, Iterator, Mapping, Sequence, Set
from copy import deepcopy
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from itertools import combinations
from random import Random
from struct import pack
from typing import Any

import torch
from pydantic import BaseModel

from townlet.config.arena_config import RandomPlacement
from townlet.config.run_config import MAX_RUN_COUNT, MAX_RUN_SEED
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.effects.schema import CommandNode, CommandType
from townlet.environment.action_mask_builder import NoLegalActionError
from townlet.environment.viewer_world import ViewerWorld
from townlet.measures import WorldEnding, checked_measures, measure_episode
from townlet.universe.advisories import CheckSaturation, aliased_groups, saturating_observations
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compilers.observation import (
    AliasedItemTypesReport,
    AnonymousAffordancesReport,
    HistoryOnlyReport,
    NearTwinReport,
    SumsOnlyReport,
    TokenIdentityReports,
    declared_traits,
    observable_effect_ids,
    token_identity_reports,
)
from townlet.universe.compilers.terminals import AuthoredTerminal
from townlet.universe.dto.token_spec import degraded_lines
from townlet.vfs.history import walk
from townlet.vfs.schema import VariableDef, VariableScope
from townlet.vfs.vtc import PhaseWrite
from townlet.world.expression.ast_nodes import ASTNode, BinaryOp, OperatorType, Variable, walk_nodes
from townlet.world.expression.functions import number_literal


def _expression_state(root: ASTNode) -> tuple[Any, ...]:
    """Compare pending calculations once per node, independent of file and source marks."""
    nodes = tuple(walk_nodes((root,)))
    slots = {id(node): index for index, node in enumerate(nodes)}

    def part(value: Any) -> Any:
        if isinstance(value, ASTNode):
            return (ASTNode, slots[id(value)])
        if isinstance(value, tuple):
            return tuple(map(part, value))
        return (type(value), _bitwise(value))

    return tuple(
        (type(node), tuple(part(getattr(node, f.name)) for f in fields(node) if f.metadata.get("identity") is not False)) for node in nodes
    )


def _bitwise(value: Any) -> Any:
    """Own a comparable value, including exact float/tensor bits (NaNs and signed zero)."""
    if isinstance(value, torch.Tensor):
        raw = value.detach().cpu().reshape(-1).clone(memory_format=torch.contiguous_format).view(torch.uint8)
        return (value.dtype, tuple(value.shape), raw.numpy().tobytes())
    if isinstance(value, torch.Generator):
        return _bitwise(value.get_state())
    if isinstance(value, ASTNode):
        return _expression_state(value)
    if isinstance(value, Enum):
        return (type(value), value.name)
    if isinstance(value, float):
        return pack("!d", value)
    if isinstance(value, Mapping):
        return {_bitwise(key): _bitwise(item) for key, item in value.items()}
    if isinstance(value, Set):
        return frozenset(_bitwise(item) for item in value)
    if isinstance(value, (list, tuple)):
        return tuple(_bitwise(item) for item in value)
    if is_dataclass(value):
        # Where a pending block was authored explains a failure. It distinguishes no action.
        compared = (field for field in fields(value) if not field.metadata.get("runtime"))
        return (type(value), tuple(_bitwise(getattr(value, field.name)) for field in compared))
    if isinstance(value, BaseModel):
        return (type(value), _bitwise(value.model_dump()))
    if value is None or isinstance(value, (str, int)):
        return value
    raise ValueError(f"Unsupported world state value: {type(value).__name__}")


def _world_state(env: ViewerWorld) -> dict[str, Any]:
    """Read the physical state, extending ENV's participation view with nested owners."""
    state = env._participation_state()
    state.update(
        vfs_random=env.vfs_random_state(),
        revision=env._world_revision,
        item_vfs=env.vfs_registry.item_vfs,
        item_profiles=env.vfs_registry.item_vfs_index_to_profile,
        terminal=env._terminal_winner,
        reward_components=env._last_reward_components,
        interactions=(
            env._action_executor.interacted_slot,
            env._action_executor.completed_slot,
            env._action_executor.interrupted_slot,
            env._action_executor.elapsed_ticks,
        ),
    )
    if env.vfs_evaluator is not None and (history := env.vfs_evaluator._history) is not None:
        state["history"] = (history._buffers, history._cursor, history._ema, history._commits)
    items = env.item_manager
    if items is not None:
        state["items"] = (
            items.worlds,
            items.live_items,
            items.collections.snapshot(),
            tuple(tuple(world.active) for world in items.worlds),
            items.world_rngs,
        )
    streams = env.command_streams
    state["command_streams"] = (streams.episode_seqs, streams.cursors, streams.world_rngs)
    scheduler = env.delayed_commands.scheduler
    state["delayed_commands"] = (scheduler.current_tick, scheduler.pending, scheduler.cancelled)
    effects = env.effect_manager
    if effects is not None:
        state["effects"] = (
            effects.global_effects,
            effects.agent_effects,
            effects.item_effects,
            effects.affordance_effects,
            effects.spawn_refusals,
            effects.next_instance_ids,
            effects.current_step,
        )
    return {key: _bitwise(value) for key, value in state.items()}


def _matching_groups(pairs: set[tuple[int, int]]) -> Iterator[tuple[int, ...]]:
    """Enumerate maximal cliques, which may overlap when legality is partial."""
    neighbors: dict[int, set[int]] = {node: set() for pair in pairs for node in pair}
    for a, b in pairs:
        neighbors[a].add(b)
        neighbors[b].add(a)

    def visit(group: set[int], candidates: set[int], excluded: set[int]) -> Iterator[tuple[int, ...]]:
        if not candidates and not excluded:
            if len(group) >= 2:
                yield tuple(sorted(group))
            return
        pivot = max(candidates | excluded, key=lambda node: len(candidates & neighbors[node]))
        for node in sorted(candidates - neighbors[pivot]):
            yield from visit(group | {node}, candidates & neighbors[node], excluded & neighbors[node])
            candidates.remove(node)
            excluded.add(node)

    yield from visit(set(), set(neighbors), set())


@dataclass(frozen=True)
class CheckDeadEnd:
    sampled_tick: int
    world_tick: int
    after_action: str | None


@dataclass(frozen=True)
class CheckBoundSat:
    variable: str
    bound: str  # "lower" or "upper"
    value: float


@dataclass(frozen=True)
class CheckTerminalRounding:
    terminal_id: str
    variable: str
    threshold: float
    value: float
    world_tick: int
    sampled_tick: int
    action: str


@dataclass(frozen=True)
class CheckLongestMove:
    """One sampled move in standard moves, measured by the substrate's distance."""

    length: float
    vector: tuple[float, ...]
    action: str
    world_tick: int


@dataclass(frozen=True)
class CheckFindings:
    indistinguishable: tuple[tuple[str, ...], ...]
    never_legal: tuple[str, ...]
    never_fired: tuple[str, ...]
    terminal_rounding: tuple[CheckTerminalRounding, ...]
    dead_ends: tuple[CheckDeadEnd, ...]
    sampled_ticks: int
    last_measures: tuple[tuple[str, float | None], ...]
    # Sampled on every branch of the rollout:
    rule_conditions_never_held: tuple[str, ...]
    never_changed: tuple[str, ...]
    sat_on_bound: tuple[CheckBoundSat, ...]
    requires_never_evaluated: tuple[str, ...]
    requires_never_held: tuple[str, ...]
    requires_never_failed: tuple[str, ...]
    # Read from the compiled level:
    structure_tokens: int
    token_advisories: tuple[str, ...]
    saturating_observations: tuple[CheckSaturation, ...]
    commands_and_writes: tuple[tuple[str, str], ...]
    sums_only: SumsOnlyReport | None
    near_twins: tuple[NearTwinReport, ...]
    anonymous_affordances: tuple[AnonymousAffordancesReport, ...]
    history_only_twins: tuple[HistoryOnlyReport, ...]
    traits: tuple[str, ...]
    aliased_item_types: tuple[AliasedItemTypesReport, ...]
    degraded: tuple[str, ...]
    #: The declared initial stage, the only one sampled. None on a level without a practice plan.
    practice_stage: str | None
    #: Attached functions that can change a move. Empty when every agent moves as it asks.
    moves_changed_by: tuple[str, ...]
    #: None where nothing moved.
    longest_decided: CheckLongestMove | None
    longest_travelled: CheckLongestMove | None


def _terminal_thresholds(entries: Iterable[AuthoredTerminal], variables: Mapping[str, VariableDef]) -> dict[str, list[tuple[str, float]]]:
    """Group direct scalar/literal comparisons by the variable whose state we sample."""
    comparisons = (OperatorType.LT, OperatorType.LTE, OperatorType.GT, OperatorType.GTE, OperatorType.EQ, OperatorType.NEQ)
    result: dict[str, list[tuple[str, float]]] = {}
    for entry in entries:
        for node in walk(entry.predicate):
            if not isinstance(node, BinaryOp) or node.op not in comparisons:
                continue
            for operand, literal in ((node.left, node.right), (node.right, node.left)):
                if not isinstance(operand, Variable):
                    continue
                variable = variables[operand.name]
                if variable.type != "scalar" or variable.shape:
                    continue
                threshold = number_literal(literal)
                if threshold is not None:
                    # Match the engine's literal conversion. An exact float32 hit needs no warning.
                    if operand.name not in result:
                        result[operand.name] = []
                    result[operand.name].append((entry.id, torch.tensor(threshold, dtype=torch.float32).item()))
    return result


def _command_targets(nodes: Iterable[CommandNode]) -> Iterator[str]:
    """Every variable a command list can write: `modify` paths and `sample` stores, nested lists included."""
    for node in nodes:
        if node.type is CommandType.MODIFY and node.path is not None:
            yield node.path
        if node.type is CommandType.SAMPLE and node.sample_store_path is not None:
            yield node.sample_store_path
        nested: list[Sequence[CommandNode]] = [
            node.then_commands,
            node.else_commands,
            node.body,
            node.default_commands,
            node.parallel_commands,
            node.delay_commands,
        ]
        nested.extend(commands for _, commands in (*node.cases, *(node.case_asts or ())))
        for commands in nested:
            yield from _command_targets(commands)


def _commands_and_writes(universe: CompiledUniverse, level: CompiledUniverse.LevelMetadata) -> tuple[tuple[str, str], ...]:
    """Custom actions that target one variable through both `commands` and `writes`."""
    written = {action.name: {write.variable_id for write in action.writes} for action in universe.actions.actions.custom_actions}
    found: list[tuple[str, str]] = []
    for name, commands in level.interactions.custom_actions.items():
        found.extend((name, variable) for variable in sorted(written[name] & set(_command_targets(commands))))
    return tuple(found)


def _identity_reports(universe: CompiledUniverse, level: CompiledUniverse.LevelMetadata) -> TokenIdentityReports:
    """What the level's set encoder cannot bind, from the compiled level alone."""
    random_placement: tuple[str, ...] = ()
    if level.arena is not None:
        placements = level.arena.arena.placement.affordances
        random_placement = tuple(name for name, placement in placements.items() if isinstance(placement, RandomPlacement))
    return token_identity_reports(
        level.token_spec,
        level.brain,
        declared=declared_traits(universe.declared_variables, universe.declared_effects, level.affordances, universe.groups),
        deployed=level.settings.enabled_affordances,
        random_placement=random_placement,
        observable_effects=observable_effect_ids(universe.compiled_effect_catalog),
        partial_vision=level.settings.active_vision == "partial",
    )


def _stored_variables(variables: Mapping[str, VariableDef]) -> tuple[str, ...]:
    """Registry variables the engine stores (not computed from an expression), outside item scope."""
    return tuple(name for name, variable in variables.items() if not variable.computed and variable.scope is not VariableScope.ITEM)


def _variable_values(env: ViewerWorld, names: Iterable[str]) -> dict[str, torch.Tensor]:
    return {name: env.vfs_registry.get(name, reader="engine").detach().cpu().clone() for name in names}


def _apply(env: ViewerWorld, action: int, cap: int) -> tuple[torch.Tensor, bool, bool, torch.Tensor]:
    _, reward, done, info = env.step_viewer_episode(torch.tensor([action], dtype=torch.long, device=env.device))
    terminated = bool(done[0])
    truncated = not terminated and env.global_tick >= cap
    return reward, terminated, truncated, info["terminals_fired"][0]


def _restore_branch(source: ViewerWorld, target: ViewerWorld) -> None:
    """Restore one check-only scratch viewer from the stationary replay at this instant.

    Each viewer owns its own locks, callbacks, compiled bindings and storage views.
    Copy only the evolving physical state. These viewers never serve curiosity or
    issue training boundaries. Action scratch, potential inputs and computed caches
    are rebuilt on entry to the next step.
    """
    source._require_phase("viewer-active")
    target._require_phase("viewer-active")
    target._world_cursors = source._world_cursors.copy()
    target.vfs_randomness = source.vfs_randomness  # frozen, counter-based
    target._world_revision = source._world_revision
    target.global_tick = source.global_tick
    target.time_of_day = source.time_of_day
    target.positions.copy_(source.positions)
    target._velocity.copy_(source._velocity)
    target.dones.copy_(source.dones)
    target.step_counts.copy_(source.step_counts)
    target.intrinsic_weights.copy_(source.intrinsic_weights)
    target.affordance_positions.copy_(source.affordance_positions)
    target.affordance_deployed.copy_(source.affordance_deployed)
    target.interaction_progress.copy_(source.interaction_progress)
    target.last_interaction_position.copy_(source.last_interaction_position)
    target.last_interaction_affordance = source.last_interaction_affordance.copy()
    target._terminal_winner.copy_(source._terminal_winner)
    target._events_fired = source._events_fired.clone()
    target._previous_events = source._previous_events.clone()
    target._event_history.reset()
    target.measurement_runtime.reset()
    target._action_executor.interacted_slot.copy_(source._action_executor.interacted_slot)
    target._action_executor.completed_slot.copy_(source._action_executor.completed_slot)
    target._action_executor.interrupted_slot.copy_(source._action_executor.interrupted_slot)
    target._action_executor.elapsed_ticks.copy_(source._action_executor.elapsed_ticks)
    target._last_reward_components = {name: value.clone() for name, value in source._last_reward_components.items()}
    target._last_reward_terms = {name: value.clone() for name, value in source._last_reward_terms.items()}

    # A physical copy includes read-only values. Preserve the arena aliases and
    # invalidate cached item clamp rows through the versioned profile map.
    registry = target.vfs_registry
    for name, tensor in source.vfs_registry._storage.items():
        registry._storage[name].copy_(tensor)
    if source.vfs_registry.item_vfs is not None:
        assert registry.item_vfs is not None
        registry.item_vfs.copy_(source.vfs_registry.item_vfs)
    registry.item_vfs_index_to_profile.clear()
    registry.item_vfs_index_to_profile.update(source.vfs_registry.item_vfs_index_to_profile)
    if source.vfs_evaluator is not None:
        assert target.vfs_evaluator is not None
        target.vfs_evaluator._history = deepcopy(source.vfs_evaluator._history)

    streams = target.command_streams
    streams.episode_seqs = source.command_streams.episode_seqs
    streams.cursors = {world: cursor.copy() for world, cursor in source.command_streams.cursors.items()}
    streams.world_rngs = {world: rng.clone_state() for world, rng in source.command_streams.world_rngs.items()}
    scheduler = target.delayed_commands.scheduler
    # Each exploration starts at a completed boundary. A previous candidate
    # may have spent its command budget on the same tick we are about to try.
    scheduler.reset(current_tick=source.delayed_commands.scheduler.current_tick)
    # Delayed commands can hold a live ActiveEffect. Keep the alias across owners
    # so a scheduled read sees that instance's current elapsed time and intensity.
    memo: dict[int, Any] = {}
    scheduler.restore_pending(deepcopy(source.delayed_commands.scheduler.pending, memo))
    scheduler.cancelled = deepcopy(source.delayed_commands.scheduler.cancelled)
    items = source.item_manager
    if items is not None:
        replica = target.item_manager
        assert replica is not None
        # Use the same memo as scheduled work. Live, placed and arena indexes
        # must resolve to the branch's own instances before restoring references.
        replica.worlds, replica.live_items = deepcopy((items.worlds, items.live_items), memo)
        replica.collections.reset(target.vfs_randomness.context)
        replica.collections.restore(items.collections.snapshot())
        replica.world_rngs = [rng.clone_state() for rng in items.world_rngs]
    effects = source.effect_manager
    if effects is not None:
        copied = target.effect_manager
        assert copied is not None
        copied.global_effects = deepcopy(effects.global_effects, memo)
        copied.agent_effects = deepcopy(effects.agent_effects, memo)
        copied.item_effects = deepcopy(effects.item_effects, memo)
        copied.affordance_effects = deepcopy(effects.affordance_effects, memo)
        copied.rebuild_age_order(effects.world_order())
        copied.spawn_refusals = effects.spawn_refusals.copy()
        copied.next_instance_ids = effects.next_instance_ids.copy()
        copied.current_step = effects.current_step


def _verify_replay(expected: dict[str, Any], actual: dict[str, Any], sampled_tick: int) -> None:
    differences = sorted(key for key in expected.keys() | actual.keys() if expected.get(key) != actual.get(key))
    if differences:
        raise ValueError(f"Replay disagrees bitwise at sampled tick {sampled_tick}: {', '.join(differences)}")


def validate_sample_parameters(*, ticks: int, seed: int) -> None:
    if type(ticks) is not int or not 0 < ticks <= MAX_RUN_COUNT:
        raise ValueError(f"--ticks must be a positive integer at most {MAX_RUN_COUNT}.")
    if type(seed) is not int or not 0 <= seed <= MAX_RUN_SEED:
        raise ValueError(f"--seed must be a nonnegative integer at most {MAX_RUN_SEED}.")


@torch.no_grad()
def check(universe: CompiledUniverse, *, level_name: str, ticks: int, seed: int) -> CheckFindings:
    """Sample every pre-action state on one random legal trajectory."""
    validate_sample_parameters(ticks=ticks, seed=seed)
    level = universe.get_level(level_name)
    practice = level.practice_program
    movement = level.transition_schedule.movement_program
    settings: set[str] = set()
    if practice is not None:
        settings.update(setting.variable for setting in practice.settings)
    names = {index: name for name, index in level.runtime_action_space.action_ids.items()}
    cap = level.settings.episode.time_limit
    entries = level.terminal_program.entries
    world_ids = ("check",)
    roster = WorldRosterDeclaration(world_ids)
    conditioned_rules = tuple(
        dict.fromkeys(rule.rule_id for rule in level.transition_schedule.transition_rule_program.rules if rule.condition_ast is not None)
    )
    required = tuple(name for name, _ in level.legality_program.requirements)
    rules_held: set[str] = set()
    requires_evaluated: set[str] = set()
    requires_held: set[str] = set()
    requires_failed: set[str] = set()

    # Observers see every branch, replays included: a replay repeats a step already seen, so the
    # sets below are what the sampled steps did, whichever world ran them.
    def observe_write(write: PhaseWrite) -> None:
        if write.rule_id is not None and bool(write.mask.any()):
            rules_held.add(write.rule_id)

    def observe_requirement(affordance: str, resolving: torch.Tensor, held: torch.Tensor) -> None:
        if bool(resolving.any()):
            requires_evaluated.add(affordance)
        if bool((resolving & held).any()):
            requires_held.add(affordance)
        if bool((resolving & ~held).any()):
            requires_failed.add(affordance)

    longest: dict[str, CheckLongestMove] = {}

    def observe_moves(env: ViewerWorld, actions: torch.Tensor, live: torch.Tensor, moves: Mapping[str, torch.Tensor]) -> None:
        for kind, vectors in moves.items():
            length = env.substrate.measure_displacement(vectors, None)[0].item()
            if bool(live[0]) and length > (longest[kind].length if kind in longest else 0.0):
                longest[kind] = CheckLongestMove(length, tuple(vectors[0].tolist()), names[int(actions[0])], env.global_tick)

    def make_world() -> ViewerWorld:
        env = ViewerWorld.from_universe(
            universe, level_name=level_name, num_agents=1, device="cpu", world_roster=roster, training_seed=seed, lane_world_ids=world_ids
        )
        env.vtc_transition_runner.write_observer = observe_write
        env.requirement_observer = observe_requirement
        if env.movement_runner is not None:
            env.movement_runner.observer = lambda actions, decided, travelled, live: observe_moves(
                env, actions, live, {"decided": decided, "travelled": travelled}
            )
        if practice is not None:
            env.select_practice_stage(practice.stage_names[practice.initial_stage])
        env.begin_viewer_episode()
        return env

    env = make_world()
    variables = env.vfs_registry.variables
    stored = _stored_variables(variables)
    thresholds = _terminal_thresholds(entries, variables)
    sampled = tuple(dict.fromkeys((*stored, *thresholds)))
    rounding: dict[tuple[str, str, float], CheckTerminalRounding] = {}
    uncertainty = dict.fromkeys(thresholds, 0.0)
    # Stored tick scalars start every transition from their initializer, even
    # when the previous observation still shows the end of the last step.
    tick_defaults = {
        name: torch.tensor(variables[name].default, dtype=torch.float32).item()
        for name in thresholds
        if name in stored and variables[name].lifetime == "tick"
    }
    changed: set[str] = set()
    bounded = {name: variables[name].bounds for name in stored if variables[name].bounds is not None}
    at_low = dict.fromkeys(bounded, True)
    at_high = dict.fromkeys(bounded, True)

    def observe_values(values: Mapping[str, torch.Tensor]) -> None:
        for name, bounds in bounded.items():
            assert bounds is not None
            value = values[name]
            at_low[name] = at_low[name] and bool((value == bounds[0]).all())
            at_high[name] = at_high[name] and bool((value == bounds[1]).all())

    rng = Random(seed)
    # The independent replay follows the selected actions once. Until it advances
    # it is the read-only pre-action snapshot for every alternative at this tick.
    replay = make_world()
    scratch: ViewerWorld | None = None
    ever_legal: set[int] = set()
    fired = torch.zeros(len(entries), dtype=torch.bool)
    same: set[tuple[int, int]] = set()
    different: set[tuple[int, int]] = set()
    dead_ends: list[CheckDeadEnd] = []
    sampled_ticks = 0
    last_measures: tuple[tuple[str, float | None], ...] = ()
    selection = checked_measures(level)
    if selection is not None:
        _, declarations = selection
        last_measures = tuple((name, None) for name in declarations)
    for sampled_tick in range(ticks):
        legal = env.get_action_masks()[0].nonzero().flatten().tolist()
        replay_legal = replay.get_action_masks()[0].nonzero().flatten().tolist()
        if replay_legal != legal:
            raise ValueError(f"Replay changed the legal actions at sampled tick {sampled_tick}")
        if not legal:
            dead_ends.append(CheckDeadEnd(sampled_tick, env.global_tick, None))
            break
        sampled_ticks += 1
        ever_legal.update(legal)
        selected = rng.choice(legal)
        predecessor = _world_state(env)
        _verify_replay(predecessor, _world_state(replay), sampled_tick)
        before = _variable_values(env, sampled)
        observe_values(before)
        successors = {}
        selected_fired = None
        selected_uncertainty = uncertainty.copy()
        for action in legal:
            if action == selected:
                branch = env
            else:
                if scratch is None:
                    scratch = make_world()
                branch = scratch
                _restore_branch(replay, branch)
                _verify_replay(predecessor, _world_state(branch), sampled_tick)
            preceding_tick = branch.global_tick
            try:
                reward, terminated, truncated, terminals = _apply(branch, action, cap)
            except NoLegalActionError:
                if branch is scratch:
                    scratch = None  # A quarantined viewer cannot be reused.
                dead_ends.append(CheckDeadEnd(sampled_tick, branch.global_tick, names[action]))
                # An empty successor mask is detected after terminal evaluation.
                # Read the committed meters, but never step this branch again.
                if branch.global_tick == preceding_tick:
                    continue
            else:
                if action == selected:
                    selected_fired = _bitwise(terminals)
                fired |= terminals
                successors[action] = (_world_state(branch), _bitwise(reward), terminated, truncated)
            after = _variable_values(branch, sampled)
            observe_values(after)
            changed.update(name for name in stored if not torch.equal(before[name], after[name]))
            # Estimate one float32 rounding contribution per observed change. Near zero
            # a sequence of drains still carries error from the earlier, larger readings.
            # Alternate actions see the same prefix and never add to the selected path.
            for name, comparisons in thresholds.items():
                previous = before[name].item()
                if name in tick_defaults:
                    previous = tick_defaults[name]
                value = after[name].item()
                if value == previous:
                    continue
                margin = uncertainty[name] + torch.finfo(torch.float32).eps * max(abs(previous), abs(value))
                if action == selected and variables[name].lifetime != "tick":
                    selected_uncertainty[name] = margin
                for terminal_id, threshold in comparisons:
                    key = (terminal_id, name, threshold)
                    if key not in rounding and 0 < abs(value - threshold) <= min(margin, abs(value - previous)):
                        rounding[key] = CheckTerminalRounding(
                            terminal_id, name, threshold, value, branch.global_tick, sampled_tick, names[action]
                        )
        for pair in combinations(legal, 2):
            a, b = pair
            if a in successors and b in successors and successors[a] == successors[b]:
                same.add(pair)
            else:
                different.add(pair)
        if selected not in successors:
            break
        state, reward_bits, terminated, truncated = successors[selected]
        replay_reward, replay_terminated, replay_truncated, replay_fired = _apply(replay, selected, cap)
        if (replay_terminated, replay_truncated) != (terminated, truncated):
            raise ValueError(f"Replay changed the episode boundary at sampled tick {sampled_tick}")
        _verify_replay(state, _world_state(replay), sampled_tick)
        if _bitwise(replay_fired) != selected_fired:
            raise ValueError(f"Replay disagrees bitwise at sampled tick {sampled_tick}: terminals_fired")
        if _bitwise(replay_reward) != reward_bits:
            raise ValueError(f"Replay changed the reward at sampled tick {sampled_tick}")
        # Only new refusals appear in step info. Admission uses live effects.
        # After comparing successors and replay, discard the verified prefix
        # in these private viewers. Scratch restores from replay before reuse.
        for viewer in (env, replay):
            if viewer.effect_manager is not None:
                viewer.effect_manager.spawn_refusals.clear()
        uncertainty = selected_uncertainty
        if terminated or truncated:
            if selection is not None:
                terminal = env.terminal_for_lane(0)
                ending = WorldEnding(world_ids[0], "authored_terminal" if terminated else "cap", terminal, env.global_tick)
                measures = measure_episode(level, env, (ending,))
                assert measures is not None
                last_measures = tuple((row.name, row.value) for row in measures.readings)
            env.end_viewer_episode()
            env.begin_viewer_episode()
            replay.end_viewer_episode()
            replay.begin_viewer_episode()
            for name in thresholds:
                if variables[name].lifetime != "persistent":
                    uncertainty[name] = 0.0
    identity = _identity_reports(universe, level)
    return CheckFindings(
        indistinguishable=tuple(tuple(names[action] for action in group) for group in sorted(_matching_groups(same - different))),
        never_legal=tuple(name for action, name in sorted(names.items()) if action not in ever_legal),
        never_fired=tuple(entry.id for entry, observed in zip(entries, fired.tolist(), strict=True) if not observed),
        terminal_rounding=tuple(rounding.values()),
        dead_ends=tuple(dead_ends),
        sampled_ticks=sampled_ticks,
        last_measures=last_measures,
        rule_conditions_never_held=tuple(rule for rule in conditioned_rules if rule not in rules_held),
        # A practice setting never changes within an episode, by declaration.
        never_changed=tuple(name for name in stored if name not in changed and name not in settings),
        sat_on_bound=tuple(
            CheckBoundSat(name, side, float(bounds[index]))
            for name, bounds in bounded.items()
            if bounds is not None and sampled_ticks
            for side, index, sat in (("lower", 0, at_low[name]), ("upper", 1, at_high[name]))
            if sat
        ),
        requires_never_evaluated=tuple(name for name in required if name not in requires_evaluated),
        requires_never_held=tuple(name for name in required if name in requires_evaluated and name not in requires_held),
        requires_never_failed=tuple(name for name in required if name in requires_held and name not in requires_failed),
        structure_tokens=level.token_spec.census["structure"],
        token_advisories=level.token_advisories,
        saturating_observations=saturating_observations(universe, level),
        commands_and_writes=_commands_and_writes(universe, level),
        sums_only=identity.sums_only,
        near_twins=identity.near_twins,
        anonymous_affordances=identity.anonymous_affordances,
        history_only_twins=tuple(
            HistoryOnlyReport(degradation.members, has_duration_expression=degradation.has_duration_expression)
            for degradation in level.binding_degradations
            if degradation.kind == "history_only"
        ),
        traits=identity.trait_lines,
        aliased_item_types=aliased_groups(universe, level),
        degraded=degraded_lines(level.binding_degradations),
        practice_stage=None if practice is None else practice.stage_names[practice.initial_stage],
        moves_changed_by=() if movement is None else movement.altered_by,
        longest_decided=longest.get("decided"),
        longest_travelled=longest.get("travelled"),
    )
