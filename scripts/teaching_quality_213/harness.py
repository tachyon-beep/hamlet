"""Run a policy on the real compiled worlds of a teaching level and record what happened.

The world is the stock ``ViewerWorld`` the held-out evaluator builds: same compiled pack,
same evaluation worlds, same evaluation seed, episode sequences starting at 1 and the
level's own episode cap. No checkpoint is loaded and no curiosity is bound, so the
intrinsic reward is zero. Extrinsic and shaping rewards come from the level's own drive.

A policy sees one world's observation row and its legal-action mask, nothing else. The
harness reads simulator state for the record only. It also checks, on every decision,
that the values a policy can decode from the observation agree with that state.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import torch

from townlet.config.resolved_launch import resolve_launch
from townlet.config.world_roster import canonical_hash
from townlet.determinism import seed_all
from townlet.environment.viewer_world import ViewerWorld
from townlet.exploration.action_selection import epsilon_greedy_action_selection_eligible, world_selection_draws

REPO = Path(__file__).resolve().parents[2]
PACK = REPO / "configs" / "default_curriculum"
STUDY_JSON = REPO / "docs" / "experiments" / "learning-0.2.1.json"
LEVELS = ("L0_5_dual_resource", "L1_full_observability")
METERS = ("energy", "health", "satiation", "hygiene", "money", "fitness", "mood", "social")
LOW_ENERGY = 0.2  # the study's low-energy line


@dataclass(frozen=True)
class Static:
    """What a hand author may read from the compiled level: no per-episode state."""

    level: str
    action_names: tuple[str, ...]
    deltas: tuple[tuple[int, int], ...]  # movement delta per action, (0, 0) for the others
    scale: tuple[int, int]  # width - 1, height - 1: turns an observed offset into cells
    self_position: int  # offset of the agent's own normalised position
    affordances: dict[str, int]  # name -> offset of (presence, position x2, egocentric x2)
    variables: dict[str, int]  # name -> offset of (presence, value_0, value_1)
    money_scale: float  # the declared minmax maximum of money


class Policy(Protocol):
    name: str

    def reset(self, worlds: int) -> None: ...

    def act(self, lane: int, obs: torch.Tensor, mask: torch.Tensor) -> int: ...


@dataclass
class World:
    level: str
    cohort: str
    seed: int
    world_ids: tuple[str, ...]
    env: ViewerWorld
    static: Static
    cap: int
    gamma: float
    program: Any
    world_identity: str | None
    learner: dict[str, Any]
    brain: Any  # the level's compiled brain declaration


def _static(env: ViewerWorld, level: Any, level_name: str, money_scale: float) -> Static:
    layout = level.token_spec.compact_layout()
    offsets: dict[str, dict[str, int]] = {}
    self_position = -1
    for compact, schema in zip(layout.types, level.token_spec.types, strict=True):
        if compact.type_name == "self":
            self_position = compact.start + compact.dynamic_features.index("position_0")
        if compact.type_name in ("affordance", "variable_element"):
            offsets[compact.type_name] = {
                binding.filler_ref: compact.start + binding.slot_index * compact.compact_row_width for binding in schema.slot_bindings
            }
    names = env.get_action_names()
    deltas = env.action_mask_builder.movement_deltas.tolist()
    return Static(
        level=level_name,
        action_names=tuple(names[index] for index in range(env.action_dim)),
        deltas=tuple((int(row[0]), int(row[1])) for row in deltas),
        scale=(max(env.substrate.width - 1, 1), max(env.substrate.height - 1, 1)),
        self_position=self_position,
        affordances=offsets["affordance"],
        variables=offsets["variable_element"],
        money_scale=money_scale,
    )


def build_world(level_name: str, cohort: str) -> World:
    """``heldout`` is the study's evaluation cohort. ``dev`` is the level's training roster and seed."""
    launch = resolve_launch(PACK, level_name=level_name)
    compiled = launch.compiled
    level = compiled.get_level(level_name)
    world_identity = None
    if cohort == "heldout":
        roster = compiled.evaluation_worlds.world_roster
        seed = level.evaluation.seed
        # The same identity the evaluator records for its held-out worlds.
        families = compiled.resume_family_hashes_for_level(level_name)
        families["level_hash"] = canonical_hash(level.settings.model_dump(mode="json", exclude={"episode", "progress_measure"}))
        world_identity = canonical_hash(
            {
                "schema": "held-out-worlds-v1",
                "level": level_name,
                "families": {k: v for k, v in families.items() if k not in {"run_hash", "brain_hash", "learner_hash", "drive_hash"}},
                "seed": seed,
                "evaluation_worlds_hash": compiled.evaluation_worlds_hash,
            }
        )
    elif cohort == "dev":
        roster = level.run.identity.world_roster
        seed = level.run.identity.seed
    else:
        raise ValueError(f"Unknown cohort {cohort!r}")
    seed_all(seed)
    env = ViewerWorld.from_universe(
        compiled,
        level_name=level_name,
        num_agents=len(roster.world_ids),
        device="cpu",
        world_roster=roster,
        training_seed=seed,
        lane_world_ids=roster.world_ids,
    )
    money = next(v for v in compiled.declared_variables.declarations if v.id == "money")
    money_scale = float(money.normalization.max)
    learner = level.learner.model_dump(mode="json")
    return World(
        level=level_name,
        cohort=cohort,
        seed=seed,
        world_ids=tuple(roster.world_ids),
        env=env,
        static=_static(env, level, level_name, money_scale),
        cap=level.settings.episode.time_limit,
        gamma=float(learner["algorithm"]["gamma"]),
        program=level.reward_program,
        world_identity=world_identity,
        learner=learner,
        brain=level.brain,
    )


@dataclass
class Explore:
    """Epsilon-greedy around a base policy, with the evaluator's own sampler and world-keyed draws.

    ``base=None`` with ``epsilon=1`` is the declared ``uniform_legal`` baseline. With a base
    policy the greedy action is the base policy's choice, as if a network ranked it first.
    """

    name: str
    base: Policy | None
    epsilon: float


def _explore_actions(env: ViewerWorld, policy: Explore, obs: torch.Tensor, masks: torch.Tensor, live: list[int]) -> torch.Tensor:
    q_values = torch.zeros_like(masks, dtype=torch.float32)
    if policy.base is not None:
        for lane in live:
            q_values[lane, policy.base.act(lane, obs[lane], masks[lane])] = 1.0
    active = ~env.dones
    return epsilon_greedy_action_selection_eligible(
        q_values=q_values,
        epsilons=torch.full_like(active, policy.epsilon, dtype=torch.float32),
        action_masks=masks,
        eligible=active,
        draws=world_selection_draws(context=env.vfs_randomness.context, decision_indices=env.step_counts),
    )


def _decode_error(static: Static, obs: torch.Tensor, meters: dict[str, list[float]], env: ViewerWorld, lane: int) -> float:
    """Largest gap between what the observation shows and the simulator state it describes."""
    worst = 0.0
    for name in METERS:
        seen = float(obs[static.variables[name] + 1])
        if name == "money":
            seen *= static.money_scale
        worst = max(worst, abs(seen - meters[name][lane]))
    position = env.positions[lane].tolist()
    for axis in range(2):
        seen = float(obs[static.self_position + axis]) * static.scale[axis]
        worst = max(worst, abs(seen - position[axis]))
    for name, place in env.affordance_map_for_world(lane=lane).items():
        offset = static.affordances[name]
        for axis in range(2):
            seen = float(obs[offset + 3 + axis]) * static.scale[axis]
            worst = max(worst, abs(seen - (place[axis] - position[axis])))
    return worst


def _chebyshev(a: list[int], b: list[int]) -> int:
    return max(abs(int(a[0]) - int(b[0])), abs(int(a[1]) - int(b[1])))


def run_policy(world: World, policy: Policy | Explore, episodes: int, keep_rewards: bool, first_episode: int) -> dict[str, Any]:
    """Run ``episodes`` vector episodes from a fresh world. One record and one start per world and episode.

    The run covers episode sequences ``first_episode`` to ``first_episode + episodes - 1``.
    Earlier sequences are opened and closed without a step: a start is drawn from the seed,
    the world ID and the episode sequence, not from what earlier episodes did.
    """
    env, static = world.env, world.static
    if env.world_phase != "fresh-unbound":
        raise ValueError("Build a fresh world for every policy so each starts at episode sequence 1")
    names = static.action_names
    worlds = env.num_agents
    registry = env.vfs_registry
    records: list[dict[str, Any]] = []
    starts: list[dict[str, Any]] = []
    effect_sums: dict[str, dict[str, float]] = defaultdict(lambda: dict.fromkeys(METERS, 0.0))
    effect_counts: Counter[str] = Counter()
    decode_error = 0.0
    illegal = 0
    if first_episode < 1:
        raise ValueError("Episode sequences start at 1")
    for _ in range(first_episode - 1):
        env.begin_viewer_episode()
        env.end_viewer_episode()
    for episode in range(first_episode, first_episode + episodes):
        obs = env.begin_viewer_episode()
        seqs = list(env.vfs_random_state()["world_episode_seqs"])
        if seqs != [episode] * worlds:
            raise ValueError(f"Expected episode sequence {episode} in every world, got {seqs}")
        scripted = policy.base if isinstance(policy, Explore) else policy
        if scripted is not None:
            scripted.reset(worlds)
        alive = torch.ones(worlds, dtype=torch.bool)
        rows: list[dict[str, Any]] = []
        for lane in range(worlds):
            spawn = env.positions[lane].tolist()
            layout = {name: [int(v) for v in place] for name, place in env.affordance_map_for_world(lane=lane).items()}
            starts.append(
                {
                    "episode": episode,
                    "world_id": world.world_ids[lane],
                    "world_episode_seq": seqs[lane],
                    "spawn": [int(v) for v in spawn],
                    "layout": layout,
                    "spawn_distance": {name: _chebyshev(spawn, place) for name, place in layout.items()},
                }
            )
            rows.append(
                {
                    "episode": episode,
                    "world_id": world.world_ids[lane],
                    "steps": 0,
                    "action_counts": Counter(),
                    "legal_counts": Counter(),
                    "moved_steps": 0,
                    "interactions": Counter(),
                    "interact_failed": 0,
                    "low_energy_steps": 0,
                    "min_energy": 1.0,
                    "energy_at_sleep": [],
                    "first_nonwait_step": None,
                    "energy_at_first_nonwait": None,
                    "first_interaction_step": None,
                    "rewards": [],
                    "delivered": [],
                    "terms": [[] for _ in world.program.terms],
                }
            )
        while alive.any() and max(row["steps"] for row in rows) < world.cap:
            masks = env.get_action_masks()
            before = {name: registry.get(name, reader="engine").tolist() for name in METERS}
            position_before = env.positions.clone()
            live = alive.nonzero().flatten().tolist()
            if isinstance(policy, Explore):
                actions = _explore_actions(env, policy, obs, masks, live)
            else:
                actions = torch.zeros(worlds, dtype=torch.long)
                for lane in live:
                    actions[lane] = policy.act(lane, obs[lane], masks[lane])
            for lane in live:
                decode_error = max(decode_error, _decode_error(static, obs[lane], before, env, lane))
                illegal += int(not bool(masks[lane, actions[lane]]))
            obs, rewards, dones, info = env.step_viewer_episode(actions)
            after = {name: registry.get(name, reader="engine").tolist() for name in METERS}
            extrinsic = info["reward_components"]["extrinsic"].tolist()
            delivered = rewards.tolist()
            terms = info["reward_terms"]["terms"].tolist()
            moved = (env.positions != position_before).any(dim=1).tolist()
            done = dones.detach().cpu().bool()
            for lane in live:
                row = rows[lane]
                action = names[int(actions[lane])]
                used = info["successful_interactions"].get(lane)
                if action == "INTERACT":
                    kind = f"INTERACT:{used}" if used is not None else "INTERACT:failed"
                elif action == "WAIT":
                    kind = "WAIT"
                else:
                    kind = "MOVE" if moved[lane] else "MOVE:blocked"
                effect_counts[kind] += 1
                for name in METERS:
                    effect_sums[kind][name] += after[name][lane] - before[name][lane]
                if action != "WAIT" and row["first_nonwait_step"] is None:
                    row["first_nonwait_step"] = row["steps"]
                    row["energy_at_first_nonwait"] = before["energy"][lane]
                if used is not None:
                    row["interactions"][used] += 1
                    if row["first_interaction_step"] is None:
                        row["first_interaction_step"] = row["steps"]
                    if used == "SLEEP":
                        row["energy_at_sleep"].append(before["energy"][lane])
                row["interact_failed"] += int(action == "INTERACT" and used is None)
                row["steps"] += 1
                row["action_counts"][action] += 1
                for index, legal in enumerate(masks[lane].tolist()):
                    row["legal_counts"][names[index]] += int(legal)
                row["moved_steps"] += int(moved[lane])
                row["low_energy_steps"] += int(before["energy"][lane] < LOW_ENERGY)
                row["min_energy"] = min(row["min_energy"], after["energy"][lane])
                row["rewards"].append(extrinsic[lane])
                row["delivered"].append(delivered[lane])
                for term, values in enumerate(terms):
                    row["terms"][term].append(values[lane])
                if done[lane]:
                    terminal_id, outcome = env.terminal_for_lane(lane)
                    row["end"] = "terminal"
                    row["terminal_id"] = terminal_id
                    row["terminal_outcome"] = outcome
                    row["final"] = {name: round(after[name][lane], 6) for name in METERS}
            alive &= ~done
        final = {name: registry.get(name, reader="engine").tolist() for name in METERS}
        for lane in range(worlds):
            row = rows[lane]
            if "end" not in row:
                row.update(end="cap", terminal_id=None, terminal_outcome=None, final={n: round(final[n][lane], 6) for n in METERS})
            rewards_row = row.pop("rewards")
            delivered_row = row.pop("delivered")
            term_rows = row.pop("terms")
            discounts = [world.gamma**step for step in range(len(rewards_row))]
            row["extrinsic_return"] = math.fsum(rewards_row)
            row["delivered_return"] = math.fsum(delivered_row)
            declared_terms = zip(world.program.terms, term_rows, strict=True)
            row["reward_terms"] = {f"{declared.ledger}:{declared.id}": math.fsum(values) for declared, values in declared_terms}
            row["discounted_extrinsic_from_start"] = math.fsum(g * r for g, r in zip(discounts, rewards_row, strict=True))
            first = row["first_nonwait_step"]
            row["discounted_extrinsic_from_first_nonwait"] = (
                None if first is None else math.fsum(world.gamma**k * r for k, r in enumerate(rewards_row[first:]))
            )
            sleeps = row.pop("energy_at_sleep")
            row["mean_energy_at_sleep"] = None if not sleeps else math.fsum(sleeps) / len(sleeps)
            row["min_energy_at_sleep"] = None if not sleeps else min(sleeps)
            row["min_energy"] = round(row["min_energy"], 6)
            for key in ("action_counts", "legal_counts", "interactions"):
                row[key] = dict(sorted(row[key].items()))
            if keep_rewards:
                row["extrinsic_rewards"] = [round(value, 6) for value in rewards_row]
            records.append(row)
        env.end_viewer_episode()
    if illegal:
        raise ValueError(f"{policy.name} chose {illegal} illegal actions")
    effects = {}
    for kind, count in sorted(effect_counts.items()):
        effects[kind] = {"count": count, **{name: effect_sums[kind][name] / count for name in METERS}}
    return {"policy": policy.name, "starts": starts, "records": records, "action_effects": effects, "max_decode_error": decode_error}
