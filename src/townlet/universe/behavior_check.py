"""Branch one seeded physical world to compare legal actions, not their observations."""

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, fields, is_dataclass
from itertools import combinations
from random import Random
from struct import pack
from typing import Any

import torch
from pydantic import BaseModel

from townlet.config.world_roster import WorldRosterDeclaration
from townlet.environment.action_mask_builder import NoLegalActionError
from townlet.environment.viewer_world import ViewerWorld
from townlet.universe.compiled import CompiledUniverse


def _bitwise(value: Any) -> Any:
    """Own a comparable value, including exact float/tensor bits (NaNs and signed zero)."""
    if isinstance(value, torch.Tensor):
        raw = value.detach().cpu().reshape(-1).clone(memory_format=torch.contiguous_format).view(torch.uint8)
        return (value.dtype, tuple(value.shape), raw.numpy().tobytes())
    if isinstance(value, torch.Generator):
        return _bitwise(value.get_state())
    if isinstance(value, float):
        return pack("!d", value)
    if isinstance(value, Mapping):
        return {_bitwise(key): _bitwise(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        return frozenset(_bitwise(item) for item in value)
    if isinstance(value, (list, tuple)):
        return tuple(_bitwise(item) for item in value)
    if is_dataclass(value):
        return (type(value), tuple(_bitwise(getattr(value, field.name)) for field in fields(value)))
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
        terminal=(env._terminal_winner, env._terminal_reward),
        reward_components=env._last_reward_components,
        interactions=env._action_executor.completed_interactions,
        affordance_gate=(env._affordance_gate_hour, env._affordance_gate_values),
    )
    if env.vfs_evaluator is not None and (history := env.vfs_evaluator._history) is not None:
        state["history"] = (history._buffers, history._cursor, history._ema, history._commits)
    items = env.item_manager
    if items is not None:
        state["items"] = (items.worlds, items.live_items, items.inventory.slots, items.next_instance_id, items.world_rngs)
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
            effects._episode_seqs,
            effects.world_rngs,
            effects.scheduler.current_tick,
            effects.scheduler.pending,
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
class CheckFindings:
    indistinguishable: tuple[tuple[str, ...], ...]
    never_legal: tuple[str, ...]
    never_fired: tuple[str, ...]
    dead_ends: tuple[CheckDeadEnd, ...]
    sampled_ticks: int


def _apply(env: ViewerWorld, action: int, cap: int) -> tuple[torch.Tensor, bool, bool, torch.Tensor]:
    _, reward, done, info = env.step_viewer_episode(torch.tensor([action], dtype=torch.long, device=env.device))
    terminated = bool(done[0])
    truncated = not terminated and env.global_tick >= cap
    return reward, terminated, truncated, info["terminals_fired"][0]


def _replay(make_world: Callable[[], ViewerWorld], prefix: list[tuple[int, bool, bool]], cap: int) -> ViewerWorld:
    env = make_world()
    for action, terminated, truncated in prefix:
        # Replay the same mask read and the same episode boundaries as the trajectory.
        env.get_action_masks()
        _, replay_terminated, replay_truncated, _ = _apply(env, action, cap)
        if (replay_terminated, replay_truncated) != (terminated, truncated):
            raise ValueError(f"Replay changed the episode boundary at tick {env.global_tick}")
        if terminated or truncated:
            env.end_viewer_episode()
            env.begin_viewer_episode()
    return env


@torch.no_grad()
def check(universe: CompiledUniverse, *, level_name: str, ticks: int, seed: int) -> CheckFindings:
    """Sample every pre-action state on one random legal trajectory."""
    level = universe.get_level(level_name)
    names = {index: name for name, index in level.runtime_action_space.action_ids.items()}
    cap = level.curriculum.curriculum.episode.time_limit
    entries = level.terminal_program.entries
    world_ids = ("check",)
    roster = WorldRosterDeclaration(world_ids)

    def make_world() -> ViewerWorld:
        env = ViewerWorld.from_universe(
            universe, level_name=level_name, num_agents=1, device="cpu", world_roster=roster, training_seed=seed, lane_world_ids=world_ids
        )
        env.begin_viewer_episode()
        return env

    env = make_world()
    rng = Random(seed)
    prefix: list[tuple[int, bool, bool]] = []
    ever_legal: set[int] = set()
    fired = torch.zeros(len(entries), dtype=torch.bool)
    same: set[tuple[int, int]] = set()
    different: set[tuple[int, int]] = set()
    dead_ends: list[CheckDeadEnd] = []
    sampled_ticks = 0
    for sampled_tick in range(ticks):
        legal = env.get_action_masks()[0].nonzero().flatten().tolist()
        if not legal:
            dead_ends.append(CheckDeadEnd(sampled_tick, env.global_tick, None))
            break
        sampled_ticks += 1
        ever_legal.update(legal)
        selected = rng.choice(legal)
        predecessor = _world_state(env)
        successors = {}
        for action in legal:
            if action == selected:
                branch = env
            else:
                branch = _replay(make_world, prefix, cap)
                branch.get_action_masks()
                replayed = _world_state(branch)
                differences = sorted(key for key in predecessor.keys() | replayed.keys() if predecessor.get(key) != replayed.get(key))
                if differences:
                    raise ValueError(f"Replay disagrees bitwise at sampled tick {sampled_tick}: {', '.join(differences)}")
            try:
                reward, terminated, truncated, terminals = _apply(branch, action, cap)
            except NoLegalActionError:
                dead_ends.append(CheckDeadEnd(sampled_tick, branch.global_tick, names[action]))
                continue
            fired |= terminals
            successors[action] = (_world_state(branch), _bitwise(reward), terminated, truncated)
        for pair in combinations(legal, 2):
            a, b = pair
            if a in successors and b in successors and successors[a] == successors[b]:
                same.add(pair)
            else:
                different.add(pair)
        if selected not in successors:
            break
        _, _, terminated, truncated = successors[selected]
        prefix.append((selected, terminated, truncated))
        if terminated or truncated:
            env.end_viewer_episode()
            env.begin_viewer_episode()
    return CheckFindings(
        indistinguishable=tuple(tuple(names[action] for action in group) for group in sorted(_matching_groups(same - different))),
        never_legal=tuple(name for action, name in sorted(names.items()) if action not in ever_legal),
        never_fired=tuple(
            entry.id for entry, observed in zip(entries, fired.tolist(), strict=True) if entry.origin == "authored" and not observed
        ),
        dead_ends=tuple(dead_ends),
        sampled_ticks=sampled_ticks,
    )
