"""Declarations used by provider tests that do not exercise a production pack."""

from pathlib import Path

import torch

from tests.test_townlet.helpers.config_builder import mutate_level_documents
from townlet.config.intrinsic_config import INTRINSIC_CONFIG_ADAPTER, IntrinsicStrategyConfig
from townlet.exploration.adaptive_intrinsic import AdaptiveIntrinsicExploration
from townlet.exploration.rnd import RNDExploration


def declare_intrinsic(
    strategy: str,
    *,
    scope: str,
    base_weight: float = 0.1,
    weight: str = "1.0",
    initial_weight: float = 0.4,
    feature_dim: int = 4,
    learning_rate: float = 0.001,
    predictor_batch_size: int = 2,
    threshold: float = 100.0,
    decay_rate: float = 0.9,
    min_weight: float = 0.01,
    target: float = 2.0,
    measure_window: int = 10,
    hidden_dim: int = 8,
    inverse_weight: float = 0.8,
    forward_weight: float = 0.2,
    quantization_width: float = 0.125,
    max_entries: int = 16,
) -> IntrinsicStrategyConfig:
    if strategy == "none":
        return INTRINSIC_CONFIG_ADAPTER.validate_python({"strategy": strategy})
    payload = dict(
        strategy=strategy,
        scope=scope,
        base_weight=base_weight,
        weight=weight,
        initial_weight=initial_weight,
    )
    predictor = {
        "feature_dim": feature_dim,
        "learning_rate": learning_rate,
        "predictor_batch_size": predictor_batch_size,
    }
    if strategy in ("rnd", "adaptive_rnd"):
        payload["rnd_config"] = predictor
    if strategy == "adaptive_rnd":
        payload["adaptive_config"] = dict(
            threshold=threshold,
            decay_rate=decay_rate,
            min_weight=min_weight,
            target=target,
            measure_window=measure_window,
        )
    if strategy == "count_based":
        payload["count_config"] = dict(quantization_width=quantization_width, max_entries=max_entries)
    if strategy == "icm":
        payload["icm_config"] = dict(predictor, hidden_dim=hidden_dim, inverse_weight=inverse_weight, forward_weight=forward_weight)
    return INTRINSIC_CONFIG_ADAPTER.validate_python(payload)


def adaptive_provider(*, obs_dim, rng, service_clock_unit, cardinality, **overrides):
    """Direct provider fixture with an explicit duration measure and a CPU test policy."""
    settings = dict(
        embed_dim=128,
        rnd_learning_rate=1e-4,
        rnd_training_batch_size=128,
        initial_intrinsic_weight=1.0,
        min_intrinsic_weight=0.0,
        variance_threshold=100.0,
        progress_measure="episode_length",
        progress_better="higher",
        target=200.0,
        measure_window=100,
        decay_rate=0.99,
        epsilon_start=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.995,
        device=torch.device("cpu"),
    )
    return AdaptiveIntrinsicExploration(
        obs_dim=obs_dim, rng=rng, service_clock_unit=service_clock_unit, cardinality=cardinality, **{**settings, **overrides}
    )


def rnd_provider(*, obs_dim, rng, service_clock_unit, cardinality, **overrides):
    """Explicit CPU settings for direct RND service and checkpoint tests."""
    settings = dict(
        embed_dim=128,
        learning_rate=1e-4,
        training_batch_size=128,
        epsilon_start=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.995,
        device=torch.device("cpu"),
    )
    return RNDExploration(
        obs_dim=obs_dim, rng=rng, service_clock_unit=service_clock_unit, cardinality=cardinality, **{**settings, **overrides}
    )


def set_transfer_curiosity(level: Path, scope: str) -> None:
    """Select the same adaptive policy for native and transferred donor checkpoints."""
    (level / "measures.yaml").write_text("""measures:
  duration:
    perspective: actor
    select: "true"
    source: {episode: live_transitions, stat: final}
    aggregate: {over: worlds, by: mean}
    better: higher
    empty: null
""")

    def adaptive(data):
        data["learner"]["intrinsic"] = declare_intrinsic("adaptive_rnd", scope=scope, base_weight=0.2, initial_weight=0.2).model_dump()
        data["level"]["progress_measure"] = "duration"

    mutate_level_documents(level, adaptive)
