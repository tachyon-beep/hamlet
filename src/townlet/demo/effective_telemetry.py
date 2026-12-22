"""Effective training telemetry emitted by the demo runner."""

from __future__ import annotations

import json
import math
from typing import Any

from townlet.config.arena_config import RandomSpawn
from townlet.config.exploration_policy import ResolvedExplorationPolicy
from townlet.config.run_config import MAX_RUN_COUNT, MAX_RUN_SEED, RunIdentityConfig
from townlet.universe.compiled import CompiledUniverse

EFFECTIVE_TELEMETRY_SCHEMA_VERSION = 6  # level_name identifies the level, level records its resolved settings
HPARAMS_SCHEMA_VERSION = 6  # level_hash replaces curriculum_hash among the resume-gated family keys
TELEMETRY_CLOCK_UNITS = {
    "vector_ticks": "vector_steps",
    "eligible_transitions": "eligible_lane_transitions",
    "optimizer_updates": "successful_q_optimizer_updates",
    "completed_batch_episodes": "committed_batch_episodes",
    "predictor_admitted_rows": "admitted_predictor_rows",
    "predictor_consumed_minibatches": "successful_predictor_optimizer_minibatches",
    "predictor_dropped_rows": "dropped_predictor_rows",
}
TELEMETRY_FIELD_UNITS = {"total_training_steps": "vector_ticks", "initial_intrinsic_weight": "runtime_intrinsic_scale"}
LAUNCH_OVERRIDES_KEY = "launch_overrides"
LAUNCH_OVERRIDES_SCHEMA_VERSION = 1


def encode_launch_overrides(
    *, declared: RunIdentityConfig, seed_override: int | None, episodes_override: int | None, seed: int, episodes: int
) -> str:
    """Record what one launch runs on beside what its level declares.

    Each setting states the declared value, the explicit override (``null`` when the launch
    gave none) and the effective value the launch uses. ``seed`` is the run's identity seed.
    ``episodes`` is this launch's stop bound: the declared horizon stays ``run.identity.episodes``.
    """
    settings = {
        "seed": {"declared": declared.seed, "override": seed_override, "effective": seed},
        "episodes": {"declared": declared.episodes, "override": episodes_override, "effective": episodes},
    }
    for name, maximum in (("seed", MAX_RUN_SEED), ("episodes", MAX_RUN_COUNT)):
        setting = settings[name]
        expected = setting["declared"]
        if setting["override"] is not None:
            expected = setting["override"]
        if type(expected) is not int or not 0 <= expected <= maximum:
            raise ValueError(f"Launch {name} must be an integer between 0 and {maximum}, got {expected!r}")
        if type(setting["effective"]) is not int or setting["effective"] != expected:
            raise ValueError(f"Launch {name} {setting['effective']!r} disagrees with its declaration and override: {setting}")
    return json.dumps({"schema_version": LAUNCH_OVERRIDES_SCHEMA_VERSION, **settings}, sort_keys=True, allow_nan=False)


def recorded_episode_limit(record: str, *, declared: RunIdentityConfig) -> int:
    """Read a training launch's actual stop bound, retaining zero and checking the record."""
    try:
        data = json.loads(record)
        seed, episodes = data["seed"], data["episodes"]
        expected = encode_launch_overrides(
            declared=RunIdentityConfig(seed=seed["declared"], worlds=declared.worlds, episodes=declared.episodes),
            seed_override=seed["override"],
            episodes_override=episodes["override"],
            seed=seed["effective"],
            episodes=episodes["effective"],
        )
        if json.dumps(data, sort_keys=True, allow_nan=False) != expected:
            raise ValueError("Launch settings disagree with the current schema or declared horizon")
        bound: int = episodes["effective"]
        return bound
    except (TypeError, ValueError, KeyError) as error:
        raise ValueError(f"Invalid recorded launch settings: {error}") from error


def effective_training_hparams(level: CompiledUniverse.LevelMetadata, policy: ResolvedExplorationPolicy) -> dict[str, Any]:
    learner = level.learner
    settings = level.settings
    hparams: dict[str, Any] = {
        "learning_rate": learner.optimizer.learning_rate,
        "gamma": learner.algorithm.gamma,
        "network_encoder": level.brain.encoder.type,
        "network_memory": level.brain.memory.type,
        "network_head": level.brain.head.type,
        "replay_buffer_capacity": learner.replay.capacity,
        "replay_buffer_min_size": learner.replay.min_size,
        "exploration_strategy": policy.strategy,
        "checkpoint_periodic_interval_completed_batch_episodes": level.run.envelope.checkpoint_interval,
        "initial_intrinsic_weight": policy.initial_intrinsic_weight,
        "learner_intrinsic_base_weight": policy.intrinsic_base_weight,
        "reward_transform": learner.reward_transform.type,
        "max_steps_per_episode": settings.episode.time_limit,
    }
    if level.arena is not None and isinstance(spawn := level.arena.arena.spawn, RandomSpawn):
        hparams["spawn_avoid_affordances"] = spawn.avoid_affordances
    if policy.strategy == "adaptive_rnd":
        hparams["variance_threshold"] = policy.provider_parameters["threshold"]
    hparams.update(policy.ownership_telemetry())
    return hparams


def encode_effective_telemetry(
    level: CompiledUniverse.LevelMetadata, policy: ResolvedExplorationPolicy, *, level_name: str, hparams: dict[str, Any]
) -> str:
    settings = {
        "level_name": level_name,
        "brain": level.brain.model_dump(),
        "learner": level.learner.model_dump(),
        "level": level.settings.model_dump(),
        "arena": None if level.arena is None else level.arena.arena.model_dump(),
        "run": level.run.model_dump(),
        "drive": level.drive.model_dump(),
        "exploration": policy.to_dict(),
    }
    return json.dumps(
        {
            "schema_version": EFFECTIVE_TELEMETRY_SCHEMA_VERSION,
            "settings": encode_effective_payload(settings),
            "hparams": hparams,
            "clock_units": TELEMETRY_CLOCK_UNITS,
            "field_units": TELEMETRY_FIELD_UNITS,
        },
        sort_keys=True,
        allow_nan=False,
    )


def encode_effective_payload(value: Any) -> Any:
    # Escape authored keys in the reserved namespace before inserting a numeric tag.
    if isinstance(value, dict):
        return {f"${key}" if key.startswith("$") else key: encode_effective_payload(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode_effective_payload(item) for item in value]
    if type(value) is float and not math.isfinite(value):
        return {"$nonfinite": repr(value)}
    return value
