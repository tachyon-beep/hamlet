"""Real authored transitions must enter replay and close population lanes once."""

from __future__ import annotations

import copy
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import yaml

from tests.test_townlet.regressions.fixtures.episode_lanes import (
    LEVEL_NAME,
    build_authored_parent,
    controlled_action_schedule,
    copy_authored_config,
)
from tests.test_townlet.regressions.fixtures.training_parent import ParentFixture
from townlet.training.sequential_replay_buffer import SequentialReplayBuffer


def make_lane_population(
    directory: Path,
    *,
    mode: str,
    num_agents: int,
    lifespan: int,
    batch_size: int,
    sequence_length: int,
    rnd_batch_size: int,
    double_dqn: bool,
    replay_min_size: int | None = None,
    adversarial: bool = False,
) -> ParentFixture:
    """Compile the authored pack and selected architecture through supported YAML."""
    config = copy_authored_config(directory, lifespan=lifespan, num_agents=num_agents)
    training_path = config / "levels" / LEVEL_NAME / "training.yaml"
    training_doc = yaml.safe_load(training_path.read_text())
    training = training_doc["training"]
    training["training_loop"].update(train_frequency=1, max_episodes=100, max_grad_norm=1.0, sequence_length=sequence_length)
    training["replay_buffer"].update(
        capacity=1000, batch_size=batch_size, min_size=batch_size if replay_min_size is None else replay_min_size
    )
    training["q_learning"].update(use_double_dqn=double_dqn, target_update_frequency=1000)
    training["bac_options"] = {"provider_parameter_source": "drive", "rnd": {"service_mode": "occupancy_fifo"}}
    if adversarial:
        training["curriculum"]["strategy"] = "adversarial"
        training["curriculum"]["adversarial"]["min_steps_at_stage"] = 1000
    training_path.write_text(yaml.safe_dump(training_doc, sort_keys=False))
    drive_path = training_path.with_name("drive.yaml")
    drive = yaml.safe_load(drive_path.read_text())
    drive["drive"]["intrinsic"]["rnd_config"] = {"predictor_batch_size": rnd_batch_size}
    drive_path.write_text(yaml.safe_dump(drive, sort_keys=False))
    brain_path = config / "brain.yaml"
    brain = yaml.safe_load(brain_path.read_text())
    if mode == "recurrent":
        brain["architecture"] = {
            "type": "recurrent",
            "recurrent": {
                "token_embed_dim": 16,
                "aggregator": {"type": "mean"},
                "lstm": {"hidden_size": 16, "num_layers": 1, "dropout": 0.0},
                "q_head_hidden_dim": 16,
            },
        }
    else:
        brain["architecture"]["feedforward"]["hidden_layers"] = [16, 16]
    brain["q_learning"]["use_double_dqn"] = double_dqn
    brain["q_learning"]["target_update_frequency"] = 1000
    brain["replay"]["capacity"] = 1000
    if mode == "per":
        brain["replay"].update(prioritized=True, priority_alpha=0.6, priority_beta=0.4, priority_beta_annealing=False)
    brain_path.write_text(yaml.safe_dump(brain, sort_keys=False))
    rig = build_authored_parent(config, tuple(f"lane-{i}" for i in range(num_agents)))
    rig.enter()
    return rig


def survival_history(rig):
    return rig.runtime.checkpoint_state()["bank"]["shared_backend"]["native"]["survival_history"]


def schedule_for(end_ticks: tuple[int, ...]) -> list[tuple[str, ...]]:
    return [tuple("END_LANE" if ending == tick else "WAIT" for ending in end_ticks) for tick in range(1, max(end_ticks) + 1)]


def assert_nested_equal(before, after) -> None:
    if isinstance(before, torch.Tensor):
        assert torch.equal(before, after)
    elif isinstance(before, dict):
        assert before.keys() == after.keys()
        for key in before:
            assert_nested_equal(before[key], after[key])
    elif isinstance(before, list | tuple):
        assert len(before) == len(after)
        for left, right in zip(before, after, strict=True):
            assert_nested_equal(left, right)
    else:
        assert before == after


@pytest.mark.parametrize("mode", ["standard", "per", "recurrent"])
def test_two_five_replay_contains_seven_transitions_and_two_terminal_rows(tmp_path: Path, mode: str) -> None:
    rig = make_lane_population(
        tmp_path / "pack",
        mode=mode,
        num_agents=2,
        lifespan=20,
        batch_size=128,
        sequence_length=1,
        rnd_batch_size=128,
        double_dqn=False,
    )
    population = rig.population
    with controlled_action_schedule(population.exploration, population.env, schedule_for((2, 5))):
        for _ in range(5):
            population.step_population(population.env)
    replay = population.replay_buffer
    if isinstance(replay, SequentialReplayBuffer):
        assert replay.num_transitions == 7
        assert [len(episode["actions"]) for episode in replay.episodes] == [2, 5]
        assert sum(int(episode["dones"].sum()) for episode in replay.episodes) == 2
    else:
        assert len(replay) == 7
        assert replay.dones[:7].sum() == 2


@pytest.mark.parametrize("mode", ["standard", "per", "recurrent"])
@pytest.mark.parametrize("end_ticks", [(2, 5), (5, 2), (2, 2), (2,)])
def test_replay_matches_independent_eligible_ledger_and_completes_once(tmp_path: Path, mode: str, end_ticks: tuple[int, ...]) -> None:
    rig = make_lane_population(
        tmp_path / "pack",
        mode=mode,
        num_agents=len(end_ticks),
        lifespan=20,
        batch_size=128,
        sequence_length=1,
        rnd_batch_size=128,
        double_dqn=False,
    )
    population = rig.population
    env = population.env
    ledger_counts = torch.zeros(len(end_ticks), dtype=torch.long)
    ledger_terminals = torch.zeros_like(ledger_counts)
    expected = {
        key: []
        for key in (
            "observations",
            "actions",
            "rewards",
            "rewards_extrinsic",
            "rewards_intrinsic",
            "rewards_shaping",
            "next_observations",
            "dones",
        )
    }
    lane_rows = {}
    stored_lanes = []
    completed = []
    original_store = population._store_episode_and_reset

    def store(agent_idx):
        result = original_store(agent_idx)
        if result:
            stored_lanes.append((episode, agent_idx))
        return result

    original_finalize = population._finalize_episode

    def finalize(*args, **kwargs):
        result = original_finalize(*args, **kwargs)
        completed.append(result)
        return result

    for episode in range(2):
        if episode:
            rig.enter(episode)
            assert population.episode_step_counts.tolist() == [0] * len(end_ticks)
            assert population.runtime_registry.get_survival_time_tensor().tolist() == [0] * len(end_ticks)
        episode_counts = torch.zeros_like(ledger_counts)
        for agent in range(len(end_ticks)):
            lane_rows[episode, agent] = {name: [] for name in expected}
        with (
            patch.object(population, "_finalize_episode", side_effect=finalize),
            patch.object(population, "_store_episode_and_reset", side_effect=store),
        ):
            with controlled_action_schedule(population.exploration, env, schedule_for(end_ticks)):
                for _ in range(max(end_ticks)):
                    before_done = env.dones.clone()
                    predecessor = population.current_obs.clone()
                    state = population.step_population(env)
                    active = ~before_done
                    new_end = active & state.dones
                    episode_counts += active.long()
                    ledger_counts += active.long()
                    ledger_terminals += new_end.long()
                    fields = {
                        "observations": predecessor,
                        "actions": state.actions,
                        "rewards": state.rewards,
                        "next_observations": state.observations,
                        "dones": state.dones,
                        **{
                            f"rewards_{key}": value
                            for key, value in state.info["reward_components"].items()
                            if key in {"extrinsic", "intrinsic", "shaping"}
                        },
                    }
                    for name, value in fields.items():
                        expected[name].append(value[active].detach().clone())
                        for agent in torch.nonzero(active, as_tuple=False).flatten().tolist():
                            lane_rows[episode, agent][name].append(value[agent].detach().clone())
        assert episode_counts.tolist() == list(end_ticks)
        assert population.episode_step_counts.tolist() == list(end_ticks)
        assert population.runtime_registry.get_survival_time_tensor().tolist() == list(end_ticks)
        assert [item.survival_time for item in population.episode_completions] == list(end_ticks)
        assert [item.reason for item in population.episode_completions] == ["authored_terminal"] * len(end_ticks)
        assert len(completed) == (episode + 1) * len(end_ticks)
        assert all(item is not None for item in completed)
        with pytest.raises(RuntimeError, match="complete"):
            population.step_population(env)
        rig.complete()
        assert len(survival_history(rig)) == (episode + 1) * len(end_ticks)
        assert sorted(survival_history(rig)) == sorted(list(end_ticks) * (episode + 1))
    assert ledger_counts.tolist() == [2 * value for value in end_ticks]
    assert ledger_terminals.tolist() == [2] * len(end_ticks)
    if isinstance(population.replay_buffer, SequentialReplayBuffer):
        replay = population.replay_buffer
        assert sorted(len(item["actions"]) for item in replay.episodes) == sorted(list(end_ticks) * 2)
        assert replay.num_transitions == 2 * sum(end_ticks)
        assert sum(int(item["dones"].sum()) for item in replay.episodes) == 2 * len(end_ticks)
        # Store-call coordinates bind each complete sequence to its episode/lane.
        assert len(stored_lanes) == len(replay.episodes)
        assert len(set(stored_lanes)) == 2 * len(end_ticks)
        for coordinate, stored in zip(stored_lanes, replay.episodes, strict=True):
            for name in expected:
                assert torch.equal(stored[name], torch.stack(lane_rows[coordinate][name])), (coordinate, name)
    else:
        assert len(population.replay_buffer) == 2 * sum(end_ticks)
        for name, rows in expected.items():
            actual = getattr(population.replay_buffer, name)[: 2 * sum(end_ticks)]
            assert torch.equal(actual, torch.cat(rows)), name


@pytest.mark.parametrize("mode", ["standard", "per", "recurrent"])
@pytest.mark.parametrize("reason", ["cap", "budget", "shutdown", "checkpoint"])
def test_pending_reset_refuses_before_mutation_and_explicit_cut_closes_once(tmp_path: Path, mode: str, reason: str) -> None:
    rig = make_lane_population(
        tmp_path / "pack",
        mode=mode,
        num_agents=2,
        lifespan=20,
        batch_size=128,
        sequence_length=1,
        rnd_batch_size=128,
        double_dqn=False,
    )
    population = rig.population
    with controlled_action_schedule(population.exploration, population.env, [("WAIT", "WAIT")]):
        population.step_population(population.env)
    snapshot = {
        "obs": population.current_obs.clone(),
        "meters": population.env.meters.clone(),
        "dones": population.env.dones.clone(),
        "counts": population.env.step_counts.clone(),
        "population_counts": population.episode_step_counts.clone(),
        "tick": population.env.global_tick,
        "episodes": copy.deepcopy(population.current_episodes),
        "hidden": copy.deepcopy(population.rollout_hidden),
        "registry": population.runtime_registry.get_survival_time_tensor().clone(),
        "history": list(survival_history(rig)),
        "environment_tensors": {name: value.clone() for name, value in vars(population.env).items() if isinstance(value, torch.Tensor)},
        "registry_tensors": {
            name: value.clone() for name, value in vars(population.runtime_registry).items() if isinstance(value, torch.Tensor)
        },
    }
    with pytest.raises(RuntimeError, match="explicit stop reason"):
        population.reset(reservation=rig.reservation, retired_world_ids=())
    current = {
        "obs": population.current_obs,
        "meters": population.env.meters,
        "dones": population.env.dones,
        "counts": population.env.step_counts,
        "population_counts": population.episode_step_counts,
        "tick": population.env.global_tick,
        "episodes": population.current_episodes,
        "hidden": population.rollout_hidden,
        "registry": population.runtime_registry.get_survival_time_tensor(),
        "history": survival_history(rig),
        "environment_tensors": {name: value for name, value in vars(population.env).items() if isinstance(value, torch.Tensor)},
        "registry_tensors": {name: value for name, value in vars(population.runtime_registry).items() if isinstance(value, torch.Tensor)},
    }
    assert_nested_equal(snapshot, current)
    for index in range(2):
        completion = population.flush_episode(index, reason=reason)
        assert completion.reason == reason
        assert completion.survival_time == 1
        observation = completion.final_observation.clone()
        meters = completion.final_meters.clone()
        assert population.flush_episode(index, reason="checkpoint") is None
        # Mutating a published reading cannot change the physical predecessor or canonical event.
        completion.final_observation.zero_()
        completion.final_meters.zero_()
        event = next(item for item in population.completed_outcomes if item.outcome.agent_idx == index)
        assert torch.equal(event.outcome.final_observation, observation)
        assert torch.equal(event.outcome.final_meters, meters)
    rig.complete()
    assert survival_history(rig) == [1, 1]
    if isinstance(population.replay_buffer, SequentialReplayBuffer):
        assert all(not item["dones"].any() for item in population.replay_buffer.episodes)
    else:
        assert not population.replay_buffer.dones[:2].any()
    rig.enter(1)
    record, _ = population.reset(reservation=rig.reservation, retired_world_ids=())
    assert record is rig.record
    assert population.episode_step_counts.tolist() == [0, 0]
    assert population.episode_completions == [None, None]
    assert survival_history(rig) == [1, 1]
    assert population.flush_episode(0, reason="checkpoint") is None


def test_authored_death_and_healthy_retirement_have_distinct_owned_reasons(tmp_path: Path) -> None:
    rig = make_lane_population(
        tmp_path / "pack",
        mode="standard",
        num_agents=2,
        lifespan=5,
        batch_size=128,
        sequence_length=1,
        rnd_batch_size=128,
        double_dqn=False,
    )
    population = rig.population
    schedule = schedule_for((2, 5))
    schedule[-1] = ("WAIT", "WAIT")
    events = []
    with controlled_action_schedule(population.exploration, population.env, schedule):
        for _ in range(5):
            state = population.step_population(population.env)
            events.extend(state.info["episode_completions"])
    assert [(event.agent_idx, event.reason, event.survival_time) for event in events] == [(0, "authored_terminal", 2), (1, "retirement", 5)]
    assert state.rewards[0] == 0.0
    assert state.rewards[1] > 1.0
    rig.complete()
    assert survival_history(rig) == [2, 5]
    assert population.replay_buffer.dones[:7].sum() == 2


def test_recurrent_dead_hidden_stays_zero_with_full_adversarial_q_rows(tmp_path: Path) -> None:
    torch.manual_seed(71)
    rig = make_lane_population(
        tmp_path / "pack",
        mode="recurrent",
        num_agents=2,
        lifespan=20,
        batch_size=128,
        sequence_length=1,
        rnd_batch_size=128,
        double_dqn=False,
        adversarial=True,
    )
    population = rig.population
    curriculum = population.curriculum
    hidden_rows = []
    reference_hidden = population.q_network.initial_hidden(2, population.device)
    observed_q_inputs = []
    expected_entropy = {}
    with controlled_action_schedule(population.exploration, population.env, schedule_for((2, 5))) as selection:
        for tick in range(1, 6):
            with torch.no_grad():
                reference_q, next_reference_hidden = population.q_network(population.current_obs.unsqueeze(1), reference_hidden)
                active = ~population.env.dones.clone()
                for next_tensor, previous_tensor in zip(next_reference_hidden, reference_hidden, strict=True):
                    next_tensor[:, ~active] = previous_tensor[:, ~active]
                reference_hidden = next_reference_hidden
            state = population.step_population(population.env)
            assert torch.equal(selection.q_values[-1], reference_q[active, 0])
            observed_q_inputs.append(population.last_selected_q_values.clone())
            assert torch.equal(observed_q_inputs[-1], reference_q[:, 0])
            for reference_tensor in reference_hidden:
                reference_tensor[:, state.dones] = 0.0
            for expected_tensor, actual_tensor in zip(reference_hidden, population.rollout_hidden, strict=True):
                assert torch.equal(expected_tensor, actual_tensor)
            assert len(population.current_curriculum_decisions) == 2
            assert population.current_curriculum_decisions[0].depletion_multiplier == 0.2
            assert [curriculum.get_stage_info(i)["current_stage"] for i in range(2)] == [1, 1]
            probabilities = torch.softmax(observed_q_inputs[-1], dim=1)
            entropy = -(probabilities * torch.log(probabilities + 1e-10)).sum(dim=1)
            assert entropy.shape == (2,) and torch.isfinite(entropy).all()
            normalized = entropy / torch.log(torch.tensor(float(population.env.action_dim)))
            for lane in torch.nonzero(active).flatten().tolist():
                expected_entropy[lane] = normalized[lane].item()
            for event in population.completed_outcomes:
                assert event.policy_entropy == pytest.approx(expected_entropy[event.outcome.agent_idx])
            assert state.actions[1] == population.env.action_ids["END_LANE" if tick == 5 else "WAIT"]
            h, c = population.rollout_hidden
            if tick >= 2:
                assert not h[:, 0].any() and not c[:, 0].any()
            if tick < 5:
                assert h[:, 1].any() and c[:, 1].any()
                hidden_rows.append(h[:, 1].clone())
    assert any(not torch.equal(left, right) for left, right in zip(hidden_rows, hidden_rows[1:]))
    assert observed_q_inputs[2][0].abs().sum() > 0  # Dead Q rows still come from the real full forward.
    rig.complete()
    for lane, length in enumerate((2, 5)):
        reading = curriculum.get_stage_info(lane)
        assert reading["current_stage"] == 1
        assert reading["steps_at_stage"] == length
