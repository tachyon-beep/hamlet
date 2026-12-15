"""Exercise masking, learning clocks and replay across real episode boundaries."""

from unittest.mock import patch

import pytest
import torch
import yaml

from tests.test_townlet.integration.test_recurrent_bptt_runtime import RECURRENT_SLOTS
from tests.test_townlet.regressions.fixtures.episode_lanes import (
    LEVEL_NAME,
    build_authored_parent,
    copy_authored_config,
    step_named_actions,
    walk_training_lanes,
)
from tests.test_townlet.regressions.fixtures.replay_config import with_sequences


def _last_update_loss(population) -> float:
    """The loss of the population's last optimizer update in this batch episode (episode telemetry)."""
    learner = population.episode_telemetry.learner
    assert learner.last is not None, "the batch episode made no optimizer update"
    return float(learner.last[learner.fields.index("loss")])


def _learner(tmp_path, *, recurrent=False):
    pack = copy_authored_config(tmp_path / "learner", lifespan=16, num_agents=2)
    level = pack / "levels" / LEVEL_NAME / "learner.yaml"
    config = yaml.safe_load(level.read_text())
    config["learner"]["update"]["train_frequency"] = 1
    config["learner"]["replay"].update(min_size=4, batch_size=4)
    config["learner"]["algorithm"]["target_sync_updates"] = 10
    if recurrent:
        with_sequences(
            config["learner"], length=4, sequence_mode="adaptive_prefix", retention_mode="whole_episode", objective="anchor_transition"
        )
    config["learner"]["behaviour"].update(start=1.0, end=0.1, decay=0.9)
    level.write_text(yaml.safe_dump(config))
    brain = pack / "brain.yaml"
    config = yaml.safe_load(brain.read_text())["brain"]
    if recurrent:
        config.update(RECURRENT_SLOTS)
    brain.write_text(yaml.safe_dump({"brain": config}))
    return build_authored_parent(pack, ("left", "right"))


def _episode(parent, batch, *, ticks=6):
    parent.enter(batch=batch)
    for _ in range(ticks):
        step_named_actions(parent, ("WAIT", "WAIT"))
    return parent.complete()


def _weights(module):
    return [parameter.detach().clone() for parameter in module.parameters()]


def _equal(left, right):
    return all(torch.equal(x, y) for x, y in zip(left, right, strict=True))


class TestMaskedLossIntegration:
    def test_masked_loss_during_training(self, tmp_path):
        parent = _learner(tmp_path, recurrent=True)
        pop = parent.population
        assert pop.is_recurrent
        assert pop.learner_config.loss.type == "smooth_l1"
        observed_prefixes = []
        original = pop._learner.update

        def update(batch, *, parameter_updates):
            result = original(batch, parameter_updates=parameter_updates)
            steps = torch.arange(1, batch.loss_mask.shape[1] + 1, device=batch.lengths.device)
            assert torch.equal(batch.loss_mask, steps == batch.lengths[:, None])
            observed_prefixes.append(bool((result.errors[steps < batch.lengths[:, None]] != 0).any()))
            errors = result.errors[batch.loss_mask]
            losses = torch.nn.functional.smooth_l1_loss(errors, torch.zeros_like(errors), reduction="none")
            assert float(result.loss) == pytest.approx(float((losses * batch.weights).mean()), rel=1e-6)
            return result

        with patch.object(pop._learner, "update", update):
            for batch in range(5):
                _episode(parent, batch, ticks=3)
        assert len(observed_prefixes) == pop.training_step_counter > 0
        assert any(observed_prefixes), "the learner must exclude real prefixes with nonzero TD errors from the loss"
        assert torch.isfinite(torch.tensor([_last_update_loss(pop), pop.last_td_error])).all()

    def test_action_masking_enforced_in_q_values(self, tmp_path):
        parent = _learner(tmp_path)
        selected = set()
        for batch in range(5):
            parent.enter(batch=batch)
            for _ in range(6):
                active = ~parent.env.dones.clone()
                if not active.any():
                    break
                masks = parent.env.get_action_masks().clone()
                state = parent.population.step_population(parent.env)
                actions = state.actions[active]
                assert masks[active].gather(1, actions[:, None]).all()
                selected.update(actions.tolist())
            parent.complete()
        assert len(selected) > 1

    def test_boundary_masking_during_training(self, tmp_path):
        parent = _learner(tmp_path)
        env = parent.env
        probe_steps = 5
        # Every spawn must be able to reach the corner and still take the probe steps.
        max_walk = env.substrate.width + env.substrate.height - 2
        parent.enter(planned_horizon=max_walk + probe_steps)
        walk_training_lanes(parent, torch.zeros_like(env.positions))
        outward = [action.id for action in env.action_space.actions if action.type == "movement" and min(action.delta) < 0]
        assert outward and not env.get_action_masks()[:, outward].any()
        for _ in range(probe_steps):
            if env.dones.all():
                break
            before = env.get_action_masks().clone()
            active = ~env.dones.clone()
            state = parent.population.step_population(env)
            assert before[active].gather(1, state.actions[active, None]).all()
            assert (env.positions >= 0).all()


class TestMultiEpisodeTraining:
    def test_train_10_episodes_with_learning_progression(self, tmp_path):
        parent = _learner(tmp_path)
        pop = parent.population
        before = _weights(pop.q_network)
        for batch in range(10):
            outcomes = _episode(parent, batch)
            assert [event.outcome.survival_time for event in outcomes] == [6, 6]
        assert pop.total_steps == 60 and pop.training_step_counter > 0
        assert not _equal(before, pop.q_network.parameters())

    def test_epsilon_decay_over_episodes(self, tmp_path):
        parent = _learner(tmp_path)
        for batch in range(24):
            assert parent.runtime.epsilon == pytest.approx(max(0.1, 0.9**batch))
            _episode(parent, batch, ticks=1)
        assert parent.runtime.epsilon == pytest.approx(0.1)

    def test_replay_buffer_accumulation_during_training(self, tmp_path):
        parent = _learner(tmp_path)
        replay = parent.population.replay_buffer
        assert len(replay) == 0
        for batch in range(5):
            _episode(parent, batch, ticks=4)
            assert len(replay) == 8 * (batch + 1)

    def test_target_network_updates_at_frequency(self, tmp_path):
        parent = _learner(tmp_path)
        pop = parent.population
        assert pop.learner_config.algorithm.target_sync_updates == 10
        with patch.object(pop.target_network, "load_state_dict", wraps=pop.target_network.load_state_dict) as sync:
            for batch in range(4):
                parent.enter(batch=batch)
                for _ in range(6):
                    step_named_actions(parent, ("WAIT", "WAIT"))
                    assert sync.call_count == pop.training_step_counter // 10
                    if pop.training_step_counter and pop.training_step_counter % 10 == 0:
                        assert _equal(pop.target_network.parameters(), pop.q_network.parameters())
                parent.complete()
            assert sync.call_count >= 2

    def test_q_values_change_over_time(self, tmp_path):
        parent = _learner(tmp_path)
        pop = parent.population
        parent.enter()
        probe = pop.current_obs.detach().clone()
        with torch.no_grad():
            initial = pop.q_network(probe).clone()
        for _ in range(6):
            step_named_actions(parent, ("WAIT", "WAIT"))
        parent.complete()
        for batch in range(1, 5):
            _episode(parent, batch)
        with torch.no_grad():
            final = pop.q_network(probe)
        assert pop.training_step_counter > 0
        assert torch.isfinite(final).all() and not torch.allclose(initial, final)
        learner = pop.episode_telemetry.learner
        assert learner.last is not None and torch.isfinite(learner.last).all()
