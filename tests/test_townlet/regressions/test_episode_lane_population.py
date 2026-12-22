"""Real authored transitions must enter replay and close population lanes once."""

from __future__ import annotations

import copy
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from tests.test_townlet.regressions.fixtures.episode_lanes import (
    LEVEL_NAME,
    build_authored_parent,
    controlled_action_schedule,
    copy_authored_config,
)
from tests.test_townlet.regressions.fixtures.replay_config import with_priority, with_sequences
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
) -> ParentFixture:
    """Compile the authored pack and selected architecture through supported YAML."""
    config = copy_authored_config(directory, lifespan=lifespan, num_agents=num_agents)
    level_dir = config / "levels" / LEVEL_NAME
    training_doc = read_level_documents(level_dir)
    training_doc["learner"]["update"]["train_frequency"] = 1
    training_doc["run"]["identity"]["episodes"] = 100
    training_doc["learner"]["update"]["max_grad_norm"] = 1.0
    training_doc["learner"]["replay"].update(
        capacity=1000, batch_size=batch_size, min_size=batch_size if replay_min_size is None else replay_min_size
    )
    training_doc["learner"]["algorithm"]["double"] = double_dqn
    training_doc["learner"]["algorithm"]["target_sync_updates"] = 1000
    if mode == "per":
        with_priority(training_doc["learner"], alpha=0.6, beta=0.4, annealing=False, sampling_mode="successive_without_replacement")
    elif mode == "recurrent":
        with_sequences(
            training_doc["learner"],
            length=sequence_length,
            sequence_mode="fixed_full",
            retention_mode="whole_episode",
            objective="window_mean",
        )
    training_doc["learner"]["intrinsic"]["rnd_config"]["predictor_batch_size"] = rnd_batch_size
    write_level_documents(level_dir, training_doc)
    brain_path = config / "brain.yaml"
    brain = yaml.safe_load(brain_path.read_text())["brain"]
    if mode == "recurrent":
        brain.update(
            {
                "reward": "reward",
                "encoder": {
                    "type": "token_set",
                    "row_encoder": {"mode": "interaction_mlp", "hidden_width": 16},
                    "token_embed_dim": 16,
                    "aggregator": {"type": "mean"},
                    "slot_identity": "learned",
                    "item_join": "coordinates",
                },
                "memory": {"type": "lstm", "hidden_size": 16, "num_layers": 1, "dropout": 0.0},
                "head": {"type": "q", "hidden": [16], "activation": "relu", "layer_norm": True, "dropout": 0.0},
            }
        )
    else:
        brain["encoder"]["hidden"] = [16, 16]
    brain_path.write_text(yaml.safe_dump({"brain": brain}, sort_keys=False))
    rig = build_authored_parent(config, tuple(f"lane-{i}" for i in range(num_agents)))
    rig.enter()
    return rig


def measure_history(rig):
    return rig.runtime.checkpoint_state()["bank"]["shared_backend"]["native"]["measure_history"]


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


def test_reward_rows_stay_on_device_and_publish_only_the_eligible_prefix(tmp_path: Path) -> None:
    from townlet.environment.reward_ledger import accumulate_rows, derive_composition

    rig = make_lane_population(
        tmp_path / "pack",
        mode="standard",
        num_agents=2,
        lifespan=20,
        batch_size=128,
        sequence_length=1,
        rnd_batch_size=128,
        double_dqn=False,
    )
    population = rig.population
    buffer = population._episode_reward_rows
    assert isinstance(buffer, torch.Tensor)
    assert buffer.shape == (20, 2, 5)  # the declared max_steps_per_episode (lifespan)
    assert buffer.device == population.device and buffer.dtype == torch.float64
    rows = [[], []]
    with controlled_action_schedule(population.exploration, population.env, schedule_for((2, 5))):
        for tick in range(5):
            state = population.step_population(population.env)
            components = state.info["reward_components"]
            for lane, end in enumerate((2, 5)):
                if tick < end:
                    rows[lane].append(
                        tuple(
                            float(column[lane])
                            for column in (state.rewards, *(components[k] for k in ("extrinsic", "intrinsic", "shaping", "adjustment")))
                        )
                    )
    assert population._episode_reward_rows is buffer
    with pytest.raises(ValueError, match="exceeds available eligible rows"):
        population.episode_reward_prefix(lane=0, steps=3)
    for lane, event in enumerate(population.completed_outcomes):
        expected = accumulate_rows(rows[lane])
        assert buffer[: len(rows[lane]), lane].tolist() == [list(row) for row in rows[lane]]
        assert population.episode_reward_prefix(lane=lane, steps=1) == rows[lane][0]
        assert (
            event.reward_total,
            event.reward_extrinsic,
            event.reward_intrinsic,
            event.reward_shaping,
            event.reward_adjustment,
        ) == expected
        assert event.reward_composition == derive_composition(*expected)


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
        assert len(measure_history(rig)) == (episode + 1) * len(end_ticks)
        assert sorted(measure_history(rig)) == sorted(list(end_ticks) * (episode + 1))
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
@pytest.mark.parametrize("reason", ["cap", "budget"])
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
        "meters": population.env.vfs_registry.agent_state().clone(),
        "dones": population.env.dones.clone(),
        "counts": population.env.step_counts.clone(),
        "population_counts": population.episode_step_counts.clone(),
        "tick": population.env.global_tick,
        "episodes": copy.deepcopy(population.current_episodes),
        "hidden": copy.deepcopy(population.rollout_hidden),
        "registry": population.runtime_registry.get_survival_time_tensor().clone(),
        "history": list(measure_history(rig)),
        "environment_tensors": {name: value.clone() for name, value in vars(population.env).items() if isinstance(value, torch.Tensor)},
        "registry_tensors": {
            name: value.clone() for name, value in vars(population.runtime_registry).items() if isinstance(value, torch.Tensor)
        },
    }
    revision = population._checkpoint_revision
    with pytest.raises(ValueError, match="completion reason"):
        population.flush_episode(0, reason="checkpoint")
    assert population._checkpoint_revision == revision
    with pytest.raises(RuntimeError, match="explicit stop reason"):
        population.reset(reservation=rig.reservation, retired_world_ids=())
    current = {
        "obs": population.current_obs,
        "meters": population.env.vfs_registry.agent_state(),
        "dones": population.env.dones,
        "counts": population.env.step_counts,
        "population_counts": population.episode_step_counts,
        "tick": population.env.global_tick,
        "episodes": population.current_episodes,
        "hidden": population.rollout_hidden,
        "registry": population.runtime_registry.get_survival_time_tensor(),
        "history": measure_history(rig),
        "environment_tensors": {name: value for name, value in vars(population.env).items() if isinstance(value, torch.Tensor)},
        "registry_tensors": {name: value for name, value in vars(population.runtime_registry).items() if isinstance(value, torch.Tensor)},
    }
    assert_nested_equal(snapshot, current)
    for index in range(2):
        completion = population.flush_episode(index, reason=reason)
        assert completion.reason == reason
        assert completion.survival_time == 1
        observation = completion.final_observation.clone()
        meters = completion.final_state.clone()
        assert population.flush_episode(index, reason=reason) is None
        # Mutating a published reading cannot change the physical predecessor or canonical event.
        completion.final_observation.zero_()
        completion.final_state.zero_()
        event = next(item for item in population.completed_outcomes if item.outcome.agent_idx == index)
        assert torch.equal(event.outcome.final_observation, observation)
        assert torch.equal(event.outcome.final_state, meters)
    rig.complete()
    # Only the horizon is a survival reading; an external cut never enters the annealing history.
    assert measure_history(rig) == ([1, 1] if reason == "cap" else [])
    if isinstance(population.replay_buffer, SequentialReplayBuffer):
        assert all(not item["dones"].any() for item in population.replay_buffer.episodes)
    else:
        assert not population.replay_buffer.dones[:2].any()
    rig.enter(1)
    record, _ = population.reset(reservation=rig.reservation, retired_world_ids=())
    assert record is rig.record
    assert population.episode_step_counts.tolist() == [0, 0]
    assert population.episode_completions == [None, None]
    assert measure_history(rig) == ([1, 1] if reason == "cap" else [])
    assert population.flush_episode(0, reason="budget") is None


def test_authored_death_and_the_step_cap_have_distinct_owned_reasons(tmp_path: Path) -> None:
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
    # The cap ends nothing inside the population: the caller truncates the surviving lane.
    assert [(event.agent_idx, event.reason, event.survival_time) for event in events] == [(0, "authored_terminal", 2)]
    assert state.rewards[0] == 0.0
    components = state.info["reward_components"]
    assert state.rewards[1] == sum(components[name][1] for name in ("extrinsic", "intrinsic", "shaping", "adjustment", "composition"))
    assert not bool(state.dones[1])
    capped = population.flush_episode(1, reason="cap")
    assert (capped.agent_idx, capped.reason, capped.survival_time) == (1, "cap", 5)
    rig.complete()
    assert measure_history(rig) == [2, 5]
    # The capped lane's last stored transition stays non-terminal, with its real successor.
    replay = population.replay_buffer
    assert replay.dones[:7].bool().tolist() == [False, False, True, False, False, False, False]
    assert torch.equal(replay.next_observations[6], state.observations[1])
    assert torch.equal(replay.next_action_masks[6], state.info["successor_action_masks"][1])


def test_recurrent_dead_hidden_stays_zero_with_full_q_rows(tmp_path: Path) -> None:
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
            assert [curriculum.get_stage_info(i)["current_stage"] for i in range(2)] == [0, 0]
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
        assert reading["current_stage"] == 0
        assert reading["measure_total"] == length
