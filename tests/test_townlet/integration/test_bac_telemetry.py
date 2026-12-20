"""BAC episode telemetry against independent recomputation (bites, not presence checks).

Each test wraps the source operation with a recording wrapper (behaviour-neutral) and checks
that the published value equals what the wrapper saw, so reverting the wiring, taking a norm
after the clip, or publishing the last value instead of the episode mean fails.
"""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboard.util.tensor_util import make_ndarray

from tests.test_townlet._fixtures.curiosity import declare_intrinsic
from tests.test_townlet.integration.test_recurrent_bptt_runtime import RECURRENT_SLOTS
from tests.test_townlet.regressions.fixtures.episode_lanes import (
    LEVEL_NAME,
    build_authored_parent,
    copy_authored_config,
    step_named_actions,
)
from tests.test_townlet.regressions.fixtures.replay_config import with_sequences
from townlet.population.vectorized import VectorizedPopulation
from townlet.training.dqn_learner import DQNLearner
from townlet.training.telemetry import episode_scalars
from townlet.training.tensorboard_logger import TensorBoardLogger

SLOTS = ("Encoder", "Memory", "Head")
_DUELING = {
    "type": "dueling_q",
    "value_stream": {"hidden": [16], "activation": "relu"},
    "advantage_stream": {"hidden": [16], "activation": "relu"},
    "layer_norm": False,
}
_TOKEN = {
    "reward": "reward",
    "encoder": {
        "type": "token_set",
        "row_encoder": {"mode": "interaction_mlp", "hidden_width": 8},
        "token_embed_dim": 16,
        "aggregator": {"type": "mean"},
        "slot_identity": "learned",
        "item_join": "coordinates",
    },
    "memory": {"type": "none"},
    "head": {"type": "q", "hidden": [16], "activation": "relu", "layer_norm": True, "dropout": 0.0},
}


def _parent(tmp_path, *, brain=None, learner=None, recurrent=False, pack_edit=None):
    pack = copy_authored_config(tmp_path / "pack", lifespan=16, num_agents=2)
    if pack_edit is not None:
        pack_edit(pack)
    path = pack / "levels" / LEVEL_NAME / "learner.yaml"
    config = yaml.safe_load(path.read_text())
    config["learner"]["update"]["train_frequency"] = 1
    config["learner"]["replay"].update(min_size=4, batch_size=4)
    config["learner"]["algorithm"]["target_sync_updates"] = 3
    if recurrent:
        with_sequences(
            config["learner"], length=4, sequence_mode="adaptive_prefix", retention_mode="whole_episode", objective="anchor_transition"
        )
    if learner is not None:
        learner(config["learner"])
    path.write_text(yaml.safe_dump(config))
    brain_path = pack / "brain.yaml"
    document = yaml.safe_load(brain_path.read_text())["brain"]
    if recurrent:
        document.update(RECURRENT_SLOTS)
    if brain is not None:
        document.update(brain)
    brain_path.write_text(yaml.safe_dump({"brain": document}))
    return build_authored_parent(pack, ("left", "right"))


def _episode(parent, batch, *, ticks=6):
    parent.enter(batch=batch)
    for _ in range(ticks):
        step_named_actions(parent, ("WAIT", "WAIT"))
    parent.complete()
    # As the runner publishes it: after the batch commit, which resets the ending lanes.
    return parent.population.episode_telemetry


def _scalars(telemetry):
    return episode_scalars(telemetry, None, participating_lanes=torch.ones(2, dtype=torch.bool))


def _record_updates(monkeypatch):
    """Record each update's batch, result and the pre-clip norm clip_grad_norm_ returned."""
    seen: list[dict] = []
    clip = torch.nn.utils.clip_grad_norm_
    update = DQNLearner.update

    def clip_observed(*args, **kwargs):
        norm = clip(*args, **kwargs)
        seen[-1]["norm"] = float(norm)
        return norm

    def update_observed(self, batch, *, parameter_updates):
        seen.append({"batch": batch})
        result = update(self, batch, parameter_updates=parameter_updates)
        seen[-1]["result"] = result
        seen[-1]["stats"] = dict(zip(result.stat_fields, result.stats.tolist(), strict=True))
        return result

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip_observed)
    monkeypatch.setattr(DQNLearner, "update", update_observed)
    return seen


@pytest.mark.parametrize("recurrent", (False, True), ids=("flat", "recurrent"))
@pytest.mark.parametrize("clipped", (False, True), ids=("bootstrap", "clipped"))
def test_update_statistics_are_exactly_those_of_the_real_rows(tmp_path, monkeypatch, recurrent, clipped):
    """Each update's TD errors and statistics, recomputed bitwise from the predictions, targets and real-row mask it used."""

    def clip_rewards(learner):
        learner["reward_transform"] = {"type": "clip", "min": -0.125, "max": 0.125}
        learner["algorithm"]["gamma"] = 0.0  # Isolate the transformed reward in the measured target.

    parent = _parent(tmp_path, recurrent=recurrent, learner=clip_rewards if clipped else None)
    _episode(parent, 0)
    seen = _record_updates(monkeypatch)
    operands: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    if recurrent:
        original = DQNLearner._recurrent_predictions

        def observed(self, batch, rewards):
            predictions, targets = original(self, batch, rewards)
            real = torch.arange(targets.shape[1], device=targets.device)[None, :] < batch.lengths[:, None]
            operands.append((predictions.detach().clone(), targets.detach().clone(), real))
            return predictions, targets

        monkeypatch.setattr(DQNLearner, "_recurrent_predictions", observed)
    else:
        loss_values = DQNLearner._loss_values

        def observed(self, predictions, targets):
            operands.append((predictions.detach().clone(), targets.detach().clone(), torch.ones_like(targets, dtype=torch.bool)))
            return loss_values(self, predictions, targets)

        monkeypatch.setattr(DQNLearner, "_loss_values", observed)
    _episode(parent, 1)
    assert len(seen) >= 3 and len(operands) == len(seen)
    if recurrent:
        assert any(not bool(real.all()) for _, _, real in operands), "prerequisite: padded rows are excluded"
    for row, (predictions, targets, real) in zip(seen, operands, strict=True):
        real_predictions, real_targets = predictions[real].double(), targets[real].double()
        if clipped:
            delivered = row["batch"].rewards[real]
            assert (delivered.abs() > 0.125).any(), "prerequisite: at least one reward must change"
            assert torch.equal(targets[real], delivered.clamp(-0.125, 0.125))
        real_errors = real_predictions - real_targets
        expected_errors = torch.zeros_like(row["result"].errors)
        expected_errors[real] = real_errors
        assert torch.equal(row["result"].errors, expected_errors)
        assert row["result"].td_mean == real_errors.abs().mean().item()
        stats = row["stats"]
        assert stats["loss"] == float(row["result"].loss)
        assert stats["td_abs_mean"] == real_errors.abs().mean().item()
        assert stats["td_abs_max"] == real_errors.abs().max().item()
        assert stats["q_mean"] == real_predictions.mean().item()
        assert stats["q_abs_max"] == real_predictions.abs().max().item()
        assert stats["target_mean"] == real_targets.mean().item()


def test_learner_scalars_are_episode_means_and_maxima_of_the_real_updates(tmp_path, monkeypatch):
    parent = _parent(tmp_path)
    _episode(parent, 0)
    seen = _record_updates(monkeypatch)
    syncs_before = parent.population.training_step_counter
    telemetry = _episode(parent, 1)
    updates = len(seen)
    assert updates >= 3, "prerequisite: several updates in the measured episode"
    scalars = _scalars(telemetry).by_update_clock
    norms = [row["norm"] for row in seen]
    losses = [float(row["result"].loss) for row in seen]
    assert scalars["Learner/Updates_Count"] == updates
    assert scalars["Learner/Grad_Norm_Mean"] == pytest.approx(sum(norms) / updates, rel=1e-6)
    assert scalars["Learner/Grad_Norm_Max"] == pytest.approx(max(norms), rel=1e-6)
    assert scalars["Learner/Loss_Mean"] == pytest.approx(sum(losses) / updates, rel=1e-6)
    assert len(set(losses)) > 1, "prerequisite: the mean differs from the last value"
    assert scalars["Learner/TD_Abs_Mean"] == pytest.approx(sum(row["result"].td_mean for row in seen) / updates, rel=1e-6)
    assert scalars["Learner/Clip_Frac"] == 0.0
    after = parent.population.training_step_counter
    assert scalars["Learner/Target_Syncs_Count"] == after // 3 - syncs_before // 3
    assert scalars["Learner/Learning_Rate"] == parent.population.optimizer.param_groups[0]["lr"]
    # The slots partition the parameters, so their root-sum-square is the update's total norm.
    for row in seen:
        stats = row["stats"]
        slots = [stats[f"grad_norm/{slot}"] for slot in SLOTS if f"grad_norm/{slot}" in stats]
        assert math.sqrt(sum(value**2 for value in slots)) == pytest.approx(row["norm"], rel=1e-5)


def test_clip_fraction_counts_updates_whose_pre_clip_norm_exceeded_the_limit(tmp_path, monkeypatch):
    def tiny(learner):
        learner["update"]["max_grad_norm"] = 1e-9

    parent = _parent(tmp_path, learner=tiny)
    _episode(parent, 0)
    seen = _record_updates(monkeypatch)
    scalars = _scalars(_episode(parent, 1)).by_update_clock
    assert scalars["Learner/Clip_Frac"] == 1.0
    # A post-clip norm would be at most max_grad_norm.
    assert scalars["Learner/Grad_Norm_Max"] == pytest.approx(max(row["norm"] for row in seen), rel=1e-6)
    assert scalars["Learner/Grad_Norm_Max"] > 1e-6


def test_dueling_stream_statistics_match_the_online_prediction_forward(tmp_path, monkeypatch):
    parent = _parent(tmp_path, brain={"head": _DUELING})
    _episode(parent, 0)
    network = parent.population.q_network
    expected: list[tuple[float, float]] = []
    update = DQNLearner.update

    def update_observed(self, batch, *, parameter_updates):
        with torch.no_grad():
            shared = network.shared(batch.observations)
            value = network.value_stream(shared)
            advantage = network.advantage_stream(shared)
            spread = (advantage - advantage.mean(dim=1, keepdim=True)).abs().mean()
            expected.append((float(value.mean()), float(spread)))
        return update(self, batch, parameter_updates=parameter_updates)

    monkeypatch.setattr(DQNLearner, "update", update_observed)
    scalars = _scalars(_episode(parent, 1)).by_update_clock
    assert expected
    assert scalars["Brain/Dueling/Value_Mean"] == pytest.approx(sum(v for v, _ in expected) / len(expected), rel=1e-5)
    assert scalars["Brain/Dueling/Advantage_Spread_Mean"] == pytest.approx(sum(s for _, s in expected) / len(expected), rel=1e-5)
    groups = {name for name, _ in network.telemetry_groups()}
    assert {"Brain/Grad_Norm/Head/Value_Mean", "Brain/Grad_Norm/Head/Advantage_Mean"} <= scalars.keys() and "Head/Value" in groups


def test_token_diagnostics_recompute_from_the_last_learner_batch(tmp_path, monkeypatch):
    parent = _parent(tmp_path, brain=_TOKEN)
    _episode(parent, 0)
    batches = []
    update = DQNLearner.update

    def update_observed(self, batch, *, parameter_updates):
        batches.append(batch)
        return update(self, batch, parameter_updates=parameter_updates)

    monkeypatch.setattr(DQNLearner, "update", update_observed)
    parent.enter(batch=1)
    for _ in range(6):
        step_named_actions(parent, ("WAIT", "WAIT"))
    parent.complete()
    population = parent.population
    online, target = population.q_network, population.target_network
    # Make the target differ from the online net by a known amount, whatever the training (and earlier tests' global
    # RNG use) left: a fixed local generator, no global RNG draw. A target sync may have just made them equal, and then
    # a cosine of the online net against itself (1.0) would pass as the online/target cosine.
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in target.parameters():
            parameter.add_(torch.randn(parameter.shape, generator=generator).to(parameter) * 0.1)
    population.finish_episode_telemetry()
    scalars = _scalars(population.episode_telemetry).by_update_clock
    batch = batches[-1]
    with torch.no_grad():
        pooled = online.pooled_embedding(batch.observations)
        cosine = torch.nn.functional.cosine_similarity(pooled, target.pooled_embedding(batch.observations), dim=-1, eps=1e-8)
    assert float(cosine.mean()) < 0.99, "prerequisite: the online/target cosine is far from 1"
    with torch.no_grad():
        encoder = online.token_set_encoder
        flips = (encoder.presence(batch.observations) ^ encoder.presence(batch.next_observations)).sum(dim=1)
    assert scalars["Brain/Token/Pooled_Norm"] == pytest.approx(float(pooled.norm(dim=-1).mean()), rel=1e-6)
    assert scalars["Brain/Token/Online_Target_Cosine"] == pytest.approx(float(cosine.mean()), rel=1e-6)
    assert scalars["Brain/Token/Presence_Flips_Mean"] == pytest.approx(float(flips.double().mean()))
    # Per-type gradient norms exist for an interaction MLP row encoder (the deleted probe asserted nn.Linear).
    assert any(tag.startswith("Brain/Grad_Norm/Encoder/") for tag in scalars)


def test_a_token_type_absent_from_every_batch_publishes_a_zero_gradient_norm(tmp_path, monkeypatch):
    """An absent type's group norm is published, exactly 0.0; present types are positive; nothing is NaN."""
    parent = _parent(tmp_path, brain=_TOKEN)
    _episode(parent, 0)
    encoder = parent.population.q_network.token_set_encoder
    absent = "variable_element"
    (layout,) = [layout for layout in encoder._layouts if layout.type_name == absent]
    present = [name for name in encoder.token_type_names if name != absent]
    offset = sum(other.capacity for other in encoder._layouts[: encoder._layouts.index(layout)])
    layout_rows = slice(offset, offset + layout.capacity)
    update = DQNLearner.update
    seen: list[torch.Tensor] = []

    def update_without_the_type(self, batch, *, parameter_updates):
        observations, successors = batch.observations.clone(), batch.next_observations.clone()
        observations[..., layout.start : layout.end] = 0.0
        successors[..., layout.start : layout.end] = 0.0
        batch = replace(batch, observations=observations, next_observations=successors)
        assert not bool(encoder.presence(observations)[:, layout_rows].any())
        seen.append(batch.observations)
        return update(self, batch, parameter_updates=parameter_updates)

    monkeypatch.setattr(DQNLearner, "update", update_without_the_type)
    scalars = _scalars(_episode(parent, 1)).by_update_clock
    assert len(seen) >= 3
    assert scalars[f"Brain/Grad_Norm/Encoder/{absent}_Mean"] == 0.0
    for name in present:
        assert scalars[f"Brain/Grad_Norm/Encoder/{name}_Mean"] > 0.0, name
    assert not [tag for tag, value in scalars.items() if math.isnan(value)]


def test_lstm_hidden_norm_at_reset_is_read_before_zeroing(tmp_path, monkeypatch):
    parent = _parent(tmp_path, recurrent=True)
    norms: list[float] = []
    reset = VectorizedPopulation._reset_hidden_state

    def reset_observed(self, agent_idx):
        norms.append(float(torch.linalg.vector_norm(self.rollout_hidden[0][:, agent_idx, :])))
        return reset(self, agent_idx)

    monkeypatch.setattr(VectorizedPopulation, "_reset_hidden_state", reset_observed)
    telemetry = _episode(parent, 0, ticks=16)
    scalars = _scalars(telemetry).by_episode
    assert telemetry.hidden.resets == len(norms) > 0
    assert scalars["Brain/LSTM/Hidden_Norm_At_Reset_Mean"] == pytest.approx(sum(norms) / len(norms), rel=1e-9)


def test_per_replay_readings_follow_the_sampled_batches(tmp_path, monkeypatch):
    def prioritized(learner):
        learner["replay"] = {
            "type": "prioritized",
            "capacity": 1000,
            "batch_size": 4,
            "min_size": 4,
            "priority_alpha": 0.6,
            "priority_beta": 0.4,
            "priority_beta_annealing": True,
            "sampling_mode": "independent_with_replacement",
        }

    parent = _parent(tmp_path, learner=prioritized)
    _episode(parent, 0)
    seen = _record_updates(monkeypatch)
    betas = []
    original = VectorizedPopulation._record_replay

    def record_observed(self, ready, signature, batch):
        betas.append(self.replay_buffer.stats()["beta"])
        return original(self, ready, signature, batch)

    monkeypatch.setattr(VectorizedPopulation, "_record_replay", record_observed)
    scalars = _scalars(_episode(parent, 1)).by_episode
    weights = [row["batch"].sampling.weights for row in seen]
    assert scalars["Replay/Weight_Mean"] == pytest.approx(sum(float(w.mean()) for w in weights) / len(weights))
    assert scalars["Replay/Weight_Min"] == min(float(w.min()) for w in weights)
    # The beta in force at the episode's last training tick (it advances at the batch commit).
    assert scalars["Replay/Beta"] == betas[-1] != parent.population.replay_buffer.stats()["beta"]
    assert scalars["Replay/Size"] == len(parent.population.replay_buffer)


@pytest.mark.parametrize(
    ("strategy", "scope", "names"),
    [
        ("adaptive_rnd", "shared", {"RND/Novelty_RMS", "Adaptive/Gate_Open_Frac", "Adaptive/Window_Fill_Frac"}),
        ("rnd", "per_world", {"RND/Novelty_RMS"}),
        ("count_based", "per_world", {"Count/Table_Size", "Count/Evictions_Count"}),
        ("icm", "shared", set()),
    ],
)
def test_curiosity_readings_are_kept_once_per_backend(tmp_path, strategy, scope, names):
    """Shared scope has one backend whichever lanes are active; per_world has one per world."""

    def curious(pack):
        learner_path = pack / "levels" / LEVEL_NAME / "learner.yaml"
        learner_doc = yaml.safe_load(learner_path.read_text())
        learner_doc["learner"]["intrinsic"] = declare_intrinsic(strategy, scope=scope, predictor_batch_size=2).model_dump()
        learner_path.write_text(yaml.safe_dump(learner_doc, sort_keys=False))

    parent = _parent(tmp_path, pack_edit=curious)
    parent.enter(batch=0)
    for _ in range(6):
        step_named_actions(parent, ("WAIT", "WAIT"))
    curiosity = parent.population.episode_telemetry.curiosity
    expected_keys = {"shared"} if scope == "shared" else set(parent.env.world_ids)
    assert set(curiosity.readings) == expected_keys
    assert all(set(readings) == names for readings in curiosity.readings.values())
    scalars = _scalars(parent.population.episode_telemetry)
    assert {name for name in scalars.by_episode if name.startswith(("Curiosity/RND", "Curiosity/Adaptive", "Curiosity/Count"))} == {
        f"Curiosity/{name}" for name in names
    }
    if strategy == "icm":
        assert curiosity.split_updates == curiosity.optimizer_updates > 0
        assert {"Curiosity/ICM/Inverse_Loss_Mean", "Curiosity/ICM/Forward_Loss_Mean"} <= scalars.by_predictor_clock.keys()


def test_extreme_td_statistics_reach_tensorboard_in_double_precision(tmp_path, monkeypatch):
    """X04 scale: TD statistics come from the float64 residual and publish exactly."""
    import townlet.training.dqn_learner as learner_module

    parent = _parent(tmp_path)
    _episode(parent, 0)
    target = learner_module.legal_td_target
    monkeypatch.setattr(learner_module, "legal_td_target", lambda *args, **kwargs: torch.full_like(target(*args, **kwargs), -3.3e38))
    seen = _record_updates(monkeypatch)
    scalars = _scalars(_episode(parent, 1))
    expected = sum(row["result"].td_mean for row in seen) / len(seen)
    assert scalars.by_update_clock["Learner/TD_Abs_Mean"] == pytest.approx(expected, rel=1e-12)
    assert scalars.by_update_clock["Learner/Target_Mean"] == pytest.approx(-3.3e38, rel=1e-6)
    with TensorBoardLogger(tmp_path / "events", segment=0, flush_every=10) as logger:
        logger.log_episode_telemetry(scalars=scalars, episode=1, optimizer_updates=9, predictor_minibatches=0)
    events = EventAccumulator(str(tmp_path / "events"), size_guidance={"tensors": 0}).Reload()
    for tag in ("Learner/TD_Abs_Mean", "Learner/TD_Abs_Max", "Learner/Target_Mean", "Learner/Loss_Mean"):
        assert make_ndarray(events.Tensors(tag)[0].tensor_proto).item() == scalars.by_update_clock[tag]
