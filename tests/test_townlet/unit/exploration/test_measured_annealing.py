"""Adaptive curiosity uses the declared measure in its original units."""

import math
from copy import deepcopy

import pytest
import torch

from tests.test_townlet._fixtures.curiosity import declare_intrinsic
from townlet.config.exploration_policy import resolve_exploration_policy
from townlet.config.learner_config import EpsilonGreedyConfig
from townlet.exploration.adaptive_intrinsic import AdaptiveIntrinsicExploration
from townlet.exploration.provider_factory import make_backend


def settings(**changes):
    config = dict(
        obs_dim=3,
        embed_dim=5,
        rnd_learning_rate=0.003,
        rnd_training_batch_size=7,
        initial_intrinsic_weight=0.8,
        min_intrinsic_weight=0.1,
        variance_threshold=0.25,
        progress_measure="goals",
        progress_better="higher",
        target=0.5,
        measure_window=2,
        decay_rate=0.5,
        epsilon_start=0.9,
        epsilon_min=0.2,
        epsilon_decay=0.7,
        device=torch.device("cpu"),
        rng=None,
        service_clock_unit="vector_tick",
        cardinality=2,
    )
    return {**config, **changes}


def test_adaptive_constructor_refuses_implicit_settings():
    with pytest.raises(TypeError, match="obs_dim"):
        AdaptiveIntrinsicExploration(rng=None, service_clock_unit="vector_tick", cardinality=2)


@pytest.mark.parametrize("field", settings())
def test_every_adaptive_setting_is_required(field):
    config = settings()
    del config[field]
    with pytest.raises(TypeError, match=field):
        AdaptiveIntrinsicExploration(**config)


@pytest.mark.parametrize(
    "direction, target, values, expected",
    [
        ("higher", 0.5, [1.0, 1.0], 0.4),
        ("higher", 0.5, [0.0, 0.0], 0.8),
        ("higher", 0.1, [0.0, 1.0], 0.8),
        ("lower", -2.0, [-3.0, -3.0], 0.4),
        ("lower", -2.0, [-2.0, -2.0], 0.8),
        ("lower", -2.0, [-1.0, -1.0], 0.8),
    ],
)
def test_target_is_strict_and_respects_direction_and_sample_variance(direction, target, values, expected):
    backend = AdaptiveIntrinsicExploration(**settings(progress_better=direction, target=target))
    for value in values:
        backend.update_on_episode_end(value)
    assert backend.measure_history == values
    assert backend.get_intrinsic_weight() == expected


def test_signed_history_resumes_exactly_and_rejects_changed_measure():
    original = AdaptiveIntrinsicExploration(**settings(progress_measure="cost", progress_better="lower", target=-2.0))
    original.update_on_episode_end(-3.0)
    state = original.checkpoint_state()
    resumed = AdaptiveIntrinsicExploration(**settings(progress_measure="cost", progress_better="lower", target=-2.0))
    resumed.load_state(state)
    state["measure_history"].clear()
    for backend in (original, resumed):
        backend.update_on_episode_end(-3.0)
        assert backend.get_intrinsic_weight() == 0.4
        assert backend.measure_history == [-3.0, -3.0]
    for field, value in (("progress_measure", "goals"), ("progress_better", "higher"), ("target", 1.0)):
        changed = deepcopy(resumed.checkpoint_state())
        changed[field] = value
        with pytest.raises(ValueError):
            resumed.load_state(changed)
        assert resumed.get_intrinsic_weight() == 0.4
        assert resumed.measure_history == [-3.0, -3.0]


@pytest.mark.parametrize("bad", [True, math.inf, -math.inf, math.nan])
def test_invalid_sample_leaves_history_and_weight_untouched(bad):
    backend = AdaptiveIntrinsicExploration(**settings())
    backend.update_on_episode_end(1.0)
    with pytest.raises(ValueError):
        backend.update_on_episode_end(bad)
    assert backend.measure_history == [1.0]
    assert backend.get_intrinsic_weight() == 0.8


def test_factory_routes_learner_settings_to_the_effective_provider():
    selected = resolve_exploration_policy(
        declare_intrinsic(
            "adaptive_rnd",
            scope="shared",
            initial_weight=0.8,
            min_weight=0.3,
            target=-5.0,
            threshold=0.125,
            measure_window=2,
            decay_rate=0.5,
            feature_dim=13,
            learning_rate=0.003,
            predictor_batch_size=7,
        ),
        behaviour=EpsilonGreedyConfig(type="epsilon_greedy", start=0.9, end=0.2, decay=0.7),
        worlds=2,
        progress_measure="cost",
        progress_better="lower",
    )
    backend = make_backend(selected, world_id=None, obs_dim=3, action_dim=2, device="cpu", rng=None, descriptor=None)
    assert isinstance(backend, AdaptiveIntrinsicExploration)
    assert backend.progress_measure == "cost"
    assert backend.rnd.embed_dim == 13 and backend.rnd.training_batch_size == 7
    assert backend.rnd.optimizer.param_groups[0]["lr"] == 0.003
    assert (backend.rnd.epsilon, backend.rnd.epsilon_min, backend.rnd.epsilon_decay) == (0.9, 0.2, 0.7)
    for sample, expected in [(-5.0, 0.8), (-5.5, 0.8), (-5.5, 0.4), (-5.5, 0.3)]:
        backend.update_on_episode_end(sample)
        assert backend.get_intrinsic_weight() == expected


def test_equal_decimal_samples_stay_at_target_in_provider_and_telemetry():
    from townlet.exploration.scoped_curiosity import _backend_readings

    backend = AdaptiveIntrinsicExploration(**settings(measure_window=3, target=0.1))
    for _ in range(3):
        backend.update_on_episode_end(0.1)
    assert backend.get_intrinsic_weight() == 0.8
    readings = _backend_readings("adaptive_rnd", backend)
    assert readings["Adaptive/Gate_Open_Frac"] == 0.0
    assert readings["Adaptive/Measure_Mean"] == 0.1
    assert readings["Adaptive/Measure_Variance_Mean"] == 0.0


def test_unrepresentable_target_refused_before_predictor_construction():
    with pytest.raises(ValueError, match="target"):
        AdaptiveIntrinsicExploration(**settings(target=10**400))


@pytest.mark.parametrize("samples", [[1, 1, 1, 1, 0, 0, 0, 1, 0, 0], [1] * 5 + [0] * 5])
def test_half_success_rate_keeps_gate_closed_in_any_order(samples):
    backend = AdaptiveIntrinsicExploration(**settings(measure_window=10, variance_threshold=0.5, target=0.5))
    for sample in samples:
        backend.update_on_episode_end(float(sample))
    reading = backend.window_reading(backend.measure_history)
    assert reading.mean == 0.5 and reading.variance == 5 / 18
    assert not reading.gate_open
    assert backend.get_intrinsic_weight() == 0.8


def test_noninitial_weight_requires_at_least_one_full_window():
    backend = AdaptiveIntrinsicExploration(**settings())
    backend.update_on_episode_end(1.0)
    saved = backend.checkpoint_state()
    saved["current_intrinsic_weight"] = 0.425
    with pytest.raises(ValueError, match="weight"):
        backend.load_state(saved)
    assert backend.get_intrinsic_weight() == 0.8
