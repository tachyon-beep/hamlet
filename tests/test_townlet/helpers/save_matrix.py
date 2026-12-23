"""Packs that cover the learner, replay and curiosity state a save can hold."""

from itertools import product
from pathlib import Path
from shutil import copytree, ignore_patterns

import yaml

from tests.test_townlet._fixtures.curiosity import declare_intrinsic, set_transfer_curiosity
from tests.test_townlet.helpers.config_builder import mutate_level_documents
from tests.test_townlet.regressions.fixtures.replay_config import with_priority, with_sequences

LEVEL = "L0_transfer"
SOURCE = Path(__file__).resolve().parents[3] / "configs/test/token_transfer_a"

REPLAYS = ("uniform", "prioritized", "sequential_uniform", "sequential_prioritized")
CURIOSITY = (
    ("none", None),
    *product(("rnd", "adaptive_rnd", "count_based", "icm"), ("shared", "per_world")),
)
_ADAM = {"adam_beta1": 0.9, "adam_beta2": 0.999, "adam_eps": 1.0e-08}
OPTIMIZERS = (
    {"type": "adam", **_ADAM},
    {"type": "adamw", **_ADAM},
    {"type": "sgd", "sgd_momentum": 0.9, "sgd_nesterov": False},
    {"type": "rmsprop", "rmsprop_alpha": 0.99, "rmsprop_eps": 1.0e-08},
)
SCHEDULES = (
    {"type": "constant"},
    {"type": "exponential", "gamma": 0.9},
    {"type": "step_decay", "step_size": 2, "gamma": 0.5},
    {"type": "cosine", "t_max": 50, "eta_min": 0.0},
)
TRANSFORMS = (
    {"type": "none"},
    {"type": "clip", "min": -1.0, "max": 1.0},
    {"type": "running_scale", "min_scale": 0.01},
)


def learner_cases() -> list[tuple[str, str, str | None, dict, dict, dict]]:
    """Every replay with every curiosity provider and scope.

    The optimizer, its schedule and the reward transform keep separate entries in a save. They rotate
    through the cases, so that each of them meets each replay and each provider.
    """
    cases = []
    for r, replay in enumerate(REPLAYS):
        for c, (strategy, scope) in enumerate(CURIOSITY):
            cases.append(
                (replay, strategy, scope, OPTIMIZERS[(r + c) % 4], SCHEDULES[(r + c // 4 + c) % 4], TRANSFORMS[(r + c) % 3]),
            )
    return cases


def write_pack(
    root: Path,
    *,
    replay: str,
    strategy: str = "none",
    scope: str | None = None,
    optimizer: dict = OPTIMIZERS[0],
    schedule: dict = SCHEDULES[0],
    transform: dict = TRANSFORMS[0],
    worlds: int = 1,
    time_limit: int = 5,
    capacity: int = 32,
) -> Path:
    """Copy the token-set fixture and give it the named learner. Every case trains from its first ticks."""
    pack = copytree(SOURCE, root, ignore=ignore_patterns(".compiled"))
    level = pack / "levels" / LEVEL
    if strategy == "adaptive_rnd":
        assert scope is not None
        set_transfer_curiosity(level, scope)

    def edit(document: dict) -> None:
        learner = document["learner"]
        document["level"]["episode"]["time_limit"] = time_limit
        document["run"]["identity"]["worlds"] = worlds
        document["run"]["envelope"]["checkpoint_interval"] = 1
        if strategy != "none":
            learner["intrinsic"] = declare_intrinsic(strategy, scope=scope, base_weight=0.2, initial_weight=0.2).model_dump()
        kept = {key: learner["optimizer"][key] for key in ("learning_rate", "weight_decay")}
        learner["optimizer"] = {**kept, **optimizer, "schedule": schedule}
        learner["reward_transform"] = transform
        learner["update"]["train_frequency"] = 1
        learner["replay"].update(capacity=capacity, batch_size=2, min_size=2)
        if replay.startswith("sequential"):
            with_sequences(learner, length=1, sequence_mode="fixed_full", retention_mode="whole_episode", objective="window_mean")
        if replay.endswith("prioritized"):
            with_priority(learner, alpha=0.6, beta=0.4, annealing=True, sampling_mode="successive_without_replacement")

    mutate_level_documents(level, edit)
    if replay.startswith("sequential"):
        path = pack / "brain.yaml"
        brain = yaml.safe_load(path.read_text())
        brain["brain"]["memory"] = {"type": "lstm", "dropout": 0.0, "hidden_size": 8, "num_layers": 1}
        path.write_text(yaml.safe_dump(brain))
    return pack
