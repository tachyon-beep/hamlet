"""Observe eligible rows and actual optimizer loss targets through real learners."""

from __future__ import annotations

import hashlib
import math
import random
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn as nn

from tests.test_townlet.regressions.fixtures.episode_lanes import controlled_action_schedule
from tests.test_townlet.regressions.test_episode_lane_population import make_lane_population, schedule_for
from townlet.training.sequential_replay_buffer import SequentialReplayBuffer


def row_digest(row: torch.Tensor) -> str:
    return hashlib.sha256(row.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def assert_admitted_rows(expected: list[tuple[tuple[int, int, int], str]], observed: list[torch.Tensor]) -> None:
    assert Counter(row_digest(row) for row in observed) == Counter(digest for _, digest in expected)


class AdmissionWitness:
    """Bind actual normalization and buffer/predictor calls to independent entry rows."""

    def __init__(self, rig):
        self.population = rig.population
        self.rig = rig
        initial = self.rnd_snapshot()
        self.current = []
        self.pending = []
        self.normalized = []
        self.admitted = []
        self.trained = []
        self.predictor_before = initial["predictor_network"]
        self.initial_rms = tuple(float(initial[key]) for key in ("reward_rms_mean", "reward_rms_var", "reward_rms_count"))
        self.raw_errors = []
        self.current_normalized = {}
        self.normalized_inputs = []
        self.predictor_inputs = []
        self.optimizer_updates = 0

    def rnd_snapshot(self):
        return self.rig.runtime.checkpoint_state()["bank"]["shared_backend"]["native"]["rnd_state"]

    def enter_step(self, episode: int, tick: int, active: torch.Tensor, observations: torch.Tensor) -> None:
        if tick == 1:
            # The actual adaptive weight advances only on batch completion.
            self.current_scale = self.rig.runtime.checkpoint_state()["bank"]["shared_backend"]["native"]["current_intrinsic_weight"]
        self.current = [
            ((episode, tick, agent), observations[agent].detach().clone())
            for agent in torch.nonzero(active, as_tuple=False).flatten().tolist()
        ]

    def normalize(self, observations: torch.Tensor) -> None:
        assert len(observations) == len(self.current), "normalization admitted an ineligible coordinate or dropped a terminal"
        self.normalized.extend((coordinate, row_digest(row)) for (coordinate, _), row in zip(self.current, observations, strict=True))

    def reconcile_normalization(self, rnd, observations: torch.Tensor, result: torch.Tensor) -> None:
        # Independently pool scalar moments from all eligible errors on top of the
        # initial statistics. Do not call RunningMeanStd.update here.
        with torch.no_grad():
            errors = ((rnd.fixed_network(observations) - rnd.predictor_network(observations)) ** 2).mean(dim=1)
        self.raw_errors.extend(float(value) for value in errors)
        initial_mean, initial_variance, initial_count = self.initial_rms
        count = initial_count + len(self.raw_errors)
        mean = (initial_count * initial_mean + math.fsum(self.raw_errors)) / count
        variance = (
            initial_count * (initial_variance + (initial_mean - mean) ** 2) + math.fsum((value - mean) ** 2 for value in self.raw_errors)
        ) / count
        assert rnd.reward_rms.count == pytest.approx(count)
        assert rnd.reward_rms.mean == pytest.approx(mean, rel=1e-5, abs=1e-8)
        assert rnd.reward_rms.var == pytest.approx(variance, rel=1e-5, abs=1e-8)
        expected = errors / (math.sqrt(variance + mean**2) + 1e-8)
        assert torch.allclose(result, expected, rtol=1e-5, atol=1e-6), "eligible RND normalization differs from independent pooled moments"
        self.current_normalized = {coordinate: float(value) for (coordinate, _), value in zip(self.current, expected, strict=True)}

    def reconcile_reward(self, state) -> None:
        env = self.population.env
        drive = env.level.drive
        assert env.level.learner.intrinsic.base_weight == 0.1
        assert env.level.learner.intrinsic.weight == "where(energy >= 0.2, 1.0, 0.0)"
        # A lethal ending pays its 0.0 terminal term, so ``extrinsic`` below is zero on an authored terminal.
        assert [(term.kind, getattr(term, "terminal", None), term.when, term.value) for term in drive.extrinsic] == [
            ("step", None, "true", "0.01 + 0.5 * energy + 0.5 * health"),
            ("terminal", "energy_lethal_min", "true", "0.0"),
            ("terminal", "health_lethal_min", "true", "0.0"),
        ]
        components = state.info["reward_components"]
        active_agents = set()
        for coordinate, _ in self.current:
            agent = coordinate[2]
            active_agents.add(agent)
            energy = float(env.vfs_registry.agent_state()[agent, env.vfs_registry.agent_state_columns["energy"]])
            health = float(env.vfs_registry.agent_state()[agent, env.vfs_registry.agent_state_columns["health"]])
            authored_terminal = bool(state.info["newly_terminal"][agent])
            raw_weighted = self.current_normalized[coordinate] * 0.1
            modifier = 0.0 if 0.0 <= energy < 0.2 else 1.0
            intrinsic = 0.0 if authored_terminal else raw_weighted * modifier * self.current_scale
            extrinsic = 0.0 if authored_terminal else math.fsum((0.01, 0.5 * energy, 0.5 * health))
            assert env.substrate.distance_metric == "manhattan"
            distance = sum(
                abs(a - b) for a, b in zip(env.positions[agent].tolist(), env.affordance_layout["EAT"][agent].tolist(), strict=True)
            )
            shaping = 0.0 if authored_terminal else max(0.0, min(0.01, 0.01 * (1.0 - distance / 5.0)))
            for name, expected in (
                ("extrinsic", extrinsic),
                ("intrinsic", intrinsic),
                ("intrinsic_raw", raw_weighted),
                ("runtime_intrinsic_scale", self.current_scale),
                ("shaping", shaping),
            ):
                assert float(components[name][agent]) == pytest.approx(expected, rel=1e-5, abs=1e-6), (coordinate, name)
            assert float(state.info["intrinsic_weight"][agent]) == modifier
            assert float(state.rewards[agent]) == pytest.approx(math.fsum((extrinsic, intrinsic, shaping)), rel=1e-5, abs=1e-6)
        for agent in set(range(env.num_agents)) - active_agents:
            assert state.rewards[agent] == 0.0
            assert state.info["intrinsic_weight"][agent] == 0.0
            assert all(component[agent] == 0.0 for component in components.values())

    def predictor(self, observations: torch.Tensor) -> None:
        expected = self.pending[: len(observations)]
        del self.pending[: len(observations)]
        assert len(expected) == len(observations)
        for (coordinate, predecessor), row in zip(expected, observations, strict=True):
            assert torch.equal(predecessor, row), "predictor row does not match its actual queued coordinate"
            self.trained.append((coordinate, row_digest(row)))

    @contextmanager
    def observe(self):
        """Observe backend calls within the actual BANK-owned service operation."""
        from townlet.exploration.rnd import RNDExploration

        compute_reward = RNDExploration.compute_intrinsic_rewards
        admit = RNDExploration.admit_and_service

        def compute(rnd, observations, *, update_stats):
            result = compute_reward(rnd, observations, update_stats=update_stats)
            if update_stats:
                self.normalize(observations)
                self.reconcile_normalization(rnd, observations, result)
                self.normalized_inputs.extend(row.detach().clone() for row in observations)
            return result

        def service(rnd, observations, *, vector_tick):
            assert len(rnd.obs_buffer) == len(self.pending)
            for (_, expected), actual in zip(self.pending, rnd.obs_buffer, strict=True):
                assert torch.equal(expected, actual)
            for (coordinate, expected), actual in zip(self.current, observations, strict=True):
                assert torch.equal(expected, actual), "predictor admitted an ineligible or changed predecessor"
                self.admitted.append((coordinate, row_digest(actual)))
            self.pending.extend(self.current)

            def predictor_hook(module, args):
                if torch.is_grad_enabled():
                    self.predictor(args[0])
                    self.predictor_inputs.extend(row.detach().clone() for row in args[0])

            trained_before = len(self.trained)
            with (
                rnd.predictor_network.register_forward_pre_hook(predictor_hook),
                patch.object(rnd.optimizer, "step", wraps=rnd.optimizer.step) as updates,
            ):
                receipt = admit(rnd, observations, vector_tick=vector_tick)
            consumed = len(self.trained) - trained_before
            assert (receipt.admitted_rows, receipt.consumed_rows, receipt.dropped_rows) == (len(observations), consumed, 0)
            assert receipt.optimizer_updates == updates.call_count
            self.optimizer_updates += updates.call_count
            for (_, expected), actual in zip(self.pending, rnd.obs_buffer, strict=True):
                assert torch.equal(expected, actual)
            return receipt

        with (
            patch.object(RNDExploration, "compute_intrinsic_rewards", new=compute),
            patch.object(RNDExploration, "admit_and_service", new=service),
        ):
            yield

    def verify_learning(self, expected_rows):
        after = self.rnd_snapshot()
        assert self.optimizer_updates > 0
        assert after["predictor_service"]["optimizer_updates"] == self.optimizer_updates
        assert len(after["predictor_service"]["pending_observations"]) == 0
        assert after["reward_rms_count"] - self.initial_rms[2] == pytest.approx(expected_rows)
        assert any(not torch.equal(before, after["predictor_network"][key]) for key, before in self.predictor_before.items())


@pytest.mark.parametrize("mode", ["standard", "per", "recurrent"])
def test_one_episode_ingests_seven_owned_predecessors_and_normalizes_seven_successors(tmp_path: Path, mode: str) -> None:
    rig = make_lane_population(
        tmp_path / "pack",
        mode=mode,
        num_agents=2,
        lifespan=20,
        batch_size=128,
        sequence_length=1,
        rnd_batch_size=7,
        double_dqn=False,
    )
    population = rig.population
    admission = AdmissionWitness(rig)
    expected_predecessors = []
    expected_successors = []
    phantom_successors = []
    with admission.observe(), controlled_action_schedule(population.exploration, population.env, schedule_for((2, 5))):
        for tick in range(1, 6):
            active = ~population.env.dones.clone()
            predecessor = population.current_obs.clone()
            admission.enter_step(0, tick, active, predecessor)
            state = population.step_population(population.env)
            admission.reconcile_reward(state)
            for agent in range(2):
                identity = (0, tick, agent)
                if bool(active[agent]):
                    expected_predecessors.append((identity, row_digest(predecessor[agent])))
                    expected_successors.append((identity, row_digest(state.observations[agent])))
                else:
                    phantom_successors.append((identity, row_digest(state.observations[agent])))
    assert len(expected_predecessors) == 7
    assert len(admission.predictor_inputs) == 7
    assert_admitted_rows(expected_predecessors, admission.predictor_inputs)
    assert admission.admitted == expected_predecessors
    assert admission.trained == expected_predecessors
    assert admission.normalized == expected_successors
    assert len(admission.normalized_inputs) == 7
    assert_admitted_rows(expected_successors, admission.normalized_inputs)
    admission.verify_learning(7)
    # A dead agent's row is frozen, so a frozen terminal successor equals every
    # later dead successor of the same agent by digest. Digests alone cannot
    # separate the roles; the ledger coordinate (episode, tick, agent) can.
    eligible = set(expected_successors)
    qualify_coordinate_exclusion(eligible, set(phantom_successors))
    # Corrupt a retained role witness with a real eligible coordinate: the
    # exclusion claim must then refuse rather than subtract the shared row.
    corrupted_phantoms = set(phantom_successors) | {next(iter(eligible))}
    with pytest.raises(ValueError, match="ambiguous"):
        qualify_coordinate_exclusion(eligible, corrupted_phantoms)


def qualify_coordinate_exclusion(eligible: set[tuple[tuple[int, int, int], str]], phantom: set[tuple[tuple[int, int, int], str]]) -> None:
    if eligible & phantom:
        raise ValueError("Eligibility proof is ambiguous: a phantom row shares a ledger coordinate with an eligible row")


@pytest.mark.parametrize("mode,sequence_length", [("standard", 1), ("per", 1), ("recurrent", 1), ("recurrent", 2)])
@pytest.mark.parametrize("double_dqn", [False, True])
@pytest.mark.parametrize("ending", ["terminal", "cap"])
def test_real_learners_keep_terminal_and_truncation_targets(
    tmp_path: Path, mode: str, sequence_length: int, double_dqn: bool, ending: str
) -> None:
    qualify_real_learner(
        tmp_path, mode=mode, sequence_length=sequence_length, double_dqn=double_dqn, ending=ending, corrupt_truncation=False
    )


def qualify_real_learner(
    tmp_path: Path, *, mode: str, sequence_length: int, double_dqn: bool, ending: str, corrupt_truncation: bool
) -> None:
    torch.manual_seed(98)
    random.seed(98)
    np.random.seed(98)
    rig = make_lane_population(
        tmp_path / "pack",
        mode=mode,
        num_agents=2,
        lifespan=20,
        batch_size=2,
        replay_min_size=2,
        sequence_length=sequence_length,
        rnd_batch_size=7,
        double_dqn=double_dqn,
    )
    population = rig.population
    admission = AdmissionWitness(rig)
    online_before = [parameter.detach().clone() for parameter in population.q_network.parameters()]
    with torch.no_grad():
        for parameter in population.target_network.parameters():
            parameter.zero_()
        output = [module for module in population.target_network.modules() if isinstance(module, nn.Linear)][-1]
        output.bias.fill_(3.0)
    batches = []
    targets = []
    target_inputs = []
    predecessor_ledger = []
    successor_ledger = []
    cut_rows = set()
    sampler_calls = 0

    def target_hook(module, args):
        target_inputs.append(args[0].detach().clone())

    original_loss = population._learner._loss_values

    def capture_loss(prediction, target):
        assert len(batches) == len(targets) + 1
        batch = batches[-1]
        if mode == "recurrent":
            full_target = torch.zeros_like(batch["rewards"])
            full_target[batch["loss_mask"]] = target.detach()
            targets.append(full_target)
        else:
            targets.append(target.detach().clone())
        return original_loss(prediction, target)

    replay = population.replay_buffer
    replay_type = type(replay)
    original_sample = replay_type.sample_batch

    def sample(buffer, request, *, lineage):
        nonlocal sampler_calls
        sampler_calls += 1
        readiness = buffer.readiness(request)
        assert readiness.ready
        assert readiness.retained_transitions >= 2
        batch = original_sample(buffer, request, lineage=lineage)
        batches.append(
            {
                key: getattr(batch, key).detach().clone()
                for key in ("observations", "actions", "rewards", "dones", "next_observations", "next_action_masks", "lengths", "loss_mask")
            }
        )
        return batch

    with ExitStack() as stack:
        stack.enter_context(population.target_network.register_forward_pre_hook(target_hook))
        stack.enter_context(patch.object(population._learner, "_loss_values", side_effect=capture_loss))
        stack.enter_context(patch.object(replay_type, "sample_batch", new=sample))
        stack.enter_context(admission.observe())
        q_steps = stack.enter_context(patch.object(population.optimizer, "step", wraps=population.optimizer.step))
        for episode in range(9):
            if episode:
                rig.complete()
                rig.enter(episode)
            schedule = schedule_for((2, 5))
            if ending == "cap":
                schedule[-1] = ("WAIT", "WAIT")
            with controlled_action_schedule(population.exploration, population.env, schedule):
                for tick in range(1, 6):
                    active = ~population.env.dones.clone()
                    predecessor = population.current_obs.clone()
                    admission.enter_step(episode, tick, active, predecessor)
                    state = population.step_population(population.env)
                    admission.reconcile_reward(state)
                    for agent in range(2):
                        if bool(active[agent]):
                            identity = (episode, tick, agent)
                            predecessor_ledger.append((identity, row_digest(predecessor[agent])))
                            successor_ledger.append((identity, row_digest(state.observations[agent])))
                            if ending == "cap" and agent == 1 and tick == 5:
                                cut_rows.add(row_digest(predecessor[agent]))
            if ending == "cap":
                population.flush_episode(1, reason="cap")
                replay = population.replay_buffer
                if corrupt_truncation:
                    if isinstance(replay, SequentialReplayBuffer):
                        replay.episodes[-1]["dones"][-1] = True
                    else:
                        replay.dones[len(replay) - 1] = True
        assert q_steps.call_count > 0
        assert q_steps.call_count == sampler_calls == population.training_step_counter
    assert len(predecessor_ledger) == 63
    assert len(successor_ledger) == 63
    assert len(admission.predictor_inputs) == 63
    assert_admitted_rows(predecessor_ledger, admission.predictor_inputs)
    assert_admitted_rows(successor_ledger, admission.normalized_inputs)
    assert admission.admitted == predecessor_ledger
    assert admission.trained == predecessor_ledger
    assert admission.normalized == successor_ledger
    admission.verify_learning(63)
    assert sampler_calls > 0 and len(batches) == len(targets)
    assert any(not torch.equal(before, after) for before, after in zip(online_before, population.q_network.parameters(), strict=True))
    terminal_rows = 0
    truncated_rows = 0
    ordinary_rows = 0
    for batch, actual in zip(batches, targets, strict=True):
        expected = batch["rewards"] + population.learner_config.algorithm.gamma * 3.0 * (~batch["dones"]).float()
        selected = batch["loss_mask"] if mode == "recurrent" else torch.ones_like(batch["dones"], dtype=torch.bool)
        assert torch.allclose(actual[selected], expected[selected], atol=1e-6)
        observations = batch["observations"].reshape(-1, population.env.observation_dim)[selected.flatten()]
        assert all(row_digest(row) in {digest for _, digest in predecessor_ledger} for row in observations)
        terminal_rows += int(batch["dones"][selected].sum())
        truncated_mask = torch.tensor([row_digest(row) in cut_rows for row in observations])
        truncated_rows += int(truncated_mask.sum())
        if truncated_mask.any():
            assert torch.allclose(
                actual[selected][truncated_mask],
                batch["rewards"][selected][truncated_mask] + population.learner_config.algorithm.gamma * 3.0,
                atol=1e-6,
            ), "truncation target lost the final-successor bootstrap"
        ordinary_rows += sum(
            not bool(done) and row_digest(row) not in cut_rows for row, done in zip(observations, batch["dones"][selected], strict=True)
        )
        successors = batch["next_observations"].reshape(-1, population.env.observation_dim)[selected.flatten()]
        for successor in successors:
            assert any(
                torch.equal(successor, row) for observed in target_inputs for row in observed.reshape(-1, population.env.observation_dim)
            )
        if mode == "recurrent":
            real = torch.arange(batch["observations"].shape[1], device=batch["lengths"].device)[None, :] < batch["lengths"][:, None]
            assert not bool((batch["loss_mask"] & ~real).any()), "padding entered the real optimizer objective"
    assert ordinary_rows > 0
    if ending == "terminal":
        assert terminal_rows > 0
    else:
        assert truncated_rows > 0
        assert any(
            not bool(done) and row_digest(row) in cut_rows
            for batch in batches
            for row, done in zip(
                batch["observations"].reshape(-1, population.env.observation_dim)[batch["loss_mask"].flatten()],
                batch["dones"].flatten()[batch["loss_mask"].flatten()],
                strict=True,
            )
        )


@pytest.mark.parametrize("corruption", ["post_step_eligibility", "ghost_admission", "repeated_completion"])
def test_real_population_negative_controls_fail_independent_conformance(tmp_path: Path, corruption: str) -> None:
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
    env = population.env
    original_step = env.step
    original_finalize = population._finalize_episode
    reported_winners = torch.full_like(env.dones, -1, dtype=torch.int64)

    def step(actions, *, vector_step):
        observation, rewards, dones, info = original_step(actions, vector_step=vector_step)
        if corruption == "post_step_eligibility":
            info["active_on_entry"] = ~dones.clone()
        elif corruption == "ghost_admission":
            info["active_on_entry"] = torch.ones_like(dones)
        elif corruption == "repeated_completion":
            # Forge both readings so the duplicate reaches the downstream
            # conformance check rather than failing for missing terminal identity.
            reported_winners.copy_(torch.where(info["newly_terminal"], info["terminal"], reported_winners))
            info["newly_terminal"] = dones.clone()
            info["terminal"] = reported_winners.clone()
            env._terminal_winner = info["terminal"]
        return observation, rewards, dones, info

    def finalize(agent_idx, reason):
        if corruption == "repeated_completion":
            population.episode_completed[agent_idx] = False
        return original_finalize(agent_idx, reason)

    ledger = torch.zeros(2, dtype=torch.long)
    with (
        patch.object(env, "step", side_effect=step),
        patch.object(population, "_finalize_episode", side_effect=finalize),
        controlled_action_schedule(population.exploration, env, schedule_for((2, 5))),
    ):
        if corruption in {"post_step_eligibility", "ghost_admission"}:
            # The terminal predecessor is eligible at tick 2. A ghost appears
            # at tick 3. Neither bad handoff may reach the replay or predictor.
            failed_tick = 2 if corruption == "post_step_eligibility" else 3
            for _ in range(failed_tick - 1):
                ledger += (~env.dones).long()
                population.step_population(env)
            accepted_rows = int(ledger.sum())
            assert len(population.replay_buffer) == accepted_rows == population.clock_ledger.predictor_admitted_rows
            with pytest.raises(ValueError, match="ENV handoff changed the owned canonical transition"):
                population.step_population(env)
            assert env.global_tick == failed_tick
            assert len(population.replay_buffer) == accepted_rows == population.clock_ledger.predictor_admitted_rows
            with pytest.raises(RuntimeError, match="quarantined"):
                population.step_population(env)
            return
        for _ in range(5):
            ledger += (~env.dones).long()
            population.step_population(env)
    assert ledger.tolist() == [2, 5]
    actual = [(event.outcome.agent_idx, event.outcome.survival_time) for event in population.completed_outcomes]
    assert actual == [(0, 2), (0, 2), (0, 2), (0, 2), (1, 5)]
    with pytest.raises(ValueError, match="duplicate|Duplicate|order/membership"):
        rig.complete()
    assert rig.runtime.checkpoint_state()["bank"]["shared_backend"]["native"]["measure_history"] == []


def test_real_truncation_done_corruption_fails_actual_loss_target(tmp_path: Path) -> None:
    with pytest.raises(AssertionError, match="truncation target"):
        qualify_real_learner(tmp_path, mode="standard", sequence_length=1, double_dqn=True, ending="cap", corrupt_truncation=True)
