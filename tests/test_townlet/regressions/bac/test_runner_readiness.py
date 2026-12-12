"""Real runner policy propagation and retained-replay readiness contracts.

The ownership/eager-policy cases catch the missing explicit runner policy. The
warmup, cadence, zero-gamma and window cases protect behavior already supplied by
the population adapter. Every observer calls the original implementation once.
"""

from __future__ import annotations

import copy
import functools
import math
import shutil
from collections.abc import Mapping
from itertools import groupby
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from tests.test_townlet.regressions.fixtures.replay_config import with_priority
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.runner import DemoRunner
from townlet.population.vectorized import VectorizedPopulation
from townlet.training.dqn_learner import DQNLearner
from townlet.training.sequential_replay_buffer import SEQUENTIAL_PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError


def _last_update_loss(population) -> float:
    """The loss of the population's last optimizer update in this batch episode (episode telemetry)."""
    learner = population.episode_telemetry.learner
    assert learner.last is not None, "the batch episode made no optimizer update"
    return float(learner.last[learner.fields.index("loss")])


PACKS = Path(__file__).resolve().parents[4] / "configs" / "test" / "bac_remediation"
LEVEL = "L0_0_minimal"
LAWS = ("successive_without_replacement", "independent_with_replacement")


def _finite(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, Mapping):
        return all(_finite(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return all(_finite(item) for item in value)
    return not isinstance(value, float) or math.isfinite(value)


def _weights(network: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in network.state_dict().items()}


def _equal_weights(left: Mapping[str, torch.Tensor], right: Mapping[str, torch.Tensor]) -> bool:
    return left.keys() == right.keys() and all(torch.equal(value, right[name]) for name, value in left.items())


class RunnerAudit:
    """Observe the actual runner's construction, sampling and successful clocks."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch):
        self.construction: dict[str, Any] = {}
        self.steps: list[dict[str, Any]] = []
        self.opportunities: list[dict[str, Any]] = []
        self.samples: list[dict[str, Any]] = []
        self.losses: list[dict[str, Any]] = []
        self.optimizer_steps: list[dict[str, Any]] = []
        self.scheduler_steps: list[int] = []
        self.target_copies: list[tuple[int, int]] = []
        self.beta_ticks: list[tuple[int | None, int]] = []
        self.population: VectorizedPopulation | None = None
        original_load = DemoRunner.load_checkpoint
        original_step = VectorizedPopulation.step_population
        original_learn = VectorizedPopulation._learn
        original_loss = DQNLearner._loss_values

        def observe_load(runner):
            loaded = original_load(runner)
            assert loaded is None, "The private fixture must start without a checkpoint"
            population = runner.population
            assert population is not None
            self.population = population
            self.construction = {
                "replay": population.replay_buffer.serialize(),
                "brain": population.brain_config.model_dump(),
                "q": _weights(population.q_network),
                "target": _weights(population.target_network),
                "scheduler": copy.deepcopy(population.scheduler.state_dict()),
                "lr": population.optimizer.param_groups[0]["lr"],
                "learner": population.learner_config.model_dump(),
                "origins": dict(runner.resolved_launch.declaration_origins),
            }
            self._observe_owned_components(monkeypatch, population)
            return loaded

        def observe_step(population, environment):
            retained_before = population.replay_buffer.retained_transitions
            updates_before = population.training_step_counter
            state = original_step(population, environment)
            self.steps.append(
                {
                    "tick": population.total_steps,
                    "retained_before": retained_before,
                    "retained_after": population.replay_buffer.retained_transitions,
                    "updates_before": updates_before,
                    "updates_after": population.training_step_counter,
                    "eligible": int(state.info["active_on_entry"].sum().item()),
                }
            )
            return state

        def observe_learn(population):
            request = population._replay_request()
            readiness = population.replay_buffer.readiness(request)
            before = population.training_step_counter
            original_learn(population)
            self.opportunities.append(
                {
                    "tick": population.total_steps,
                    "request": request,
                    "retained": readiness.retained_transitions,
                    "sampleable": readiness.sampleable_units,
                    "reason": readiness.reason,
                    "ready": readiness.ready,
                    "before": before,
                    "after": population.training_step_counter,
                    # Read only where this opportunity updated; the audit checks loss on those rows.
                    "loss": _last_update_loss(population) if population.training_step_counter > before else None,
                    "lr": population.optimizer.param_groups[0]["lr"],
                }
            )

        def observe_loss(learner, predictions, targets):
            result = original_loss(learner, predictions, targets)
            population = self.population
            assert population is not None and learner is population._learner
            sample = self.samples[-1]
            assert sample["tick"] == population.total_steps
            self.losses.append(
                {"tick": population.total_steps, "targets": targets.detach().cpu().clone(), "rewards": sample["loss_rewards"]}
            )
            return result

        monkeypatch.setattr(DemoRunner, "load_checkpoint", observe_load)
        monkeypatch.setattr(VectorizedPopulation, "step_population", observe_step)
        monkeypatch.setattr(VectorizedPopulation, "_learn", observe_learn)
        monkeypatch.setattr(DQNLearner, "_loss_values", observe_loss)

    def _observe_owned_components(self, monkeypatch, population):
        replay_class = type(population.replay_buffer)
        original_sample = replay_class.sample_batch
        original_optimizer = population.optimizer.step
        scheduler_class = type(population.scheduler)
        original_scheduler = scheduler_class.step
        original_target = population.target_network.load_state_dict

        def observe_sample(buffer, request, *, lineage):
            batch = original_sample(buffer, request, lineage=lineage)
            assert buffer is population.replay_buffer
            selected_rewards = batch.rewards[batch.loss_mask] if population.is_recurrent else batch.rewards
            self.samples.append(
                {
                    "tick": population.total_steps,
                    "request": request,
                    "mode": getattr(batch.sampling, "mode", None),
                    "weights": batch.weights.detach().cpu().clone(),
                    "lengths": batch.lengths.detach().cpu().clone(),
                    "loss_rewards": selected_rewards.detach().cpu().clone(),
                    "recorded": batch.legality_recorded[batch.loss_mask].detach().cpu().clone(),
                    "unit_ids": batch.unit_ids.detach().cpu().clone(),
                }
            )
            return batch

        @functools.wraps(original_optimizer)
        def observe_optimizer(*args, **kwargs):
            before = _weights(population.q_network)
            if not self.optimizer_steps:
                assert _equal_weights(before, self.construction["q"]), "Warmup changed online weights before optimization"
                assert _equal_weights(_weights(population.target_network), self.construction["target"])
            result = original_optimizer(*args, **kwargs)
            after = _weights(population.q_network)
            self.optimizer_steps.append(
                {
                    "tick": population.total_steps,
                    "changed": not _equal_weights(before, after),
                    "finite": _finite(after) and _finite(population.optimizer.state_dict()),
                }
            )
            return result

        @functools.wraps(original_scheduler)
        def observe_scheduler(scheduler, *args, **kwargs):
            result = original_scheduler(scheduler, *args, **kwargs)
            if scheduler is population.scheduler:
                self.scheduler_steps.append(population.total_steps)
            return result

        def observe_target(*args, **kwargs):
            result = original_target(*args, **kwargs)
            self.target_copies.append((population.total_steps, population.training_step_counter))
            assert _equal_weights(_weights(population.target_network), _weights(population.q_network))
            return result

        monkeypatch.setattr(replay_class, "sample_batch", observe_sample)
        monkeypatch.setattr(population.optimizer, "step", observe_optimizer)
        monkeypatch.setattr(scheduler_class, "step", observe_scheduler)
        monkeypatch.setattr(population.target_network, "load_state_dict", observe_target)
        if population.use_per and population.is_recurrent:
            original_pace = replay_class.set_completed_episodes

            def observe_sequence_pace(buffer, tick):
                result = original_pace(buffer, tick)
                self.beta_ticks.append((None, tick))
                return result

            monkeypatch.setattr(replay_class, "set_completed_episodes", observe_sequence_pace)
        elif population.use_per:
            original_pace = replay_class.anneal_beta

            def observe_flat_pace(buffer, total_steps, current_step):
                result = original_pace(buffer, total_steps, current_step)
                self.beta_ticks.append((total_steps, current_step))
                return result

            monkeypatch.setattr(replay_class, "anneal_beta", observe_flat_pace)


def _make_pack(
    destination: Path,
    *,
    family: str,
    budget: int,
    minimum: int,
    batch_size: int,
    frequency: int,
    capacity: int,
    sequence_length: int,
    prioritized: bool,
    gamma: float,
    replay_updates: Mapping[str, str],
) -> dict[str, str]:
    """Copy authored YAML DATA only; the production compiler consumes this pack."""
    source_root = PACKS / family
    for source in source_root.rglob("*.yaml"):
        target = destination / source.relative_to(source_root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    level_dir = destination / "levels" / LEVEL
    document = read_level_documents(level_dir)
    learner = document["learner"]
    learner["optimizer"].update(learning_rate=0.001, schedule={"type": "step_decay", "step_size": 2, "gamma": 0.5})
    document["run"]["identity"].update(worlds=1, episodes=budget + 14)
    document["curriculum"]["episode"]["time_limit"] = 2
    learner["algorithm"].update(gamma=gamma, target_sync_updates=2)
    learner["update"]["train_frequency"] = frequency
    replay = learner["replay"]
    replay.update(capacity=capacity, batch_size=batch_size, min_size=minimum)
    if family == "recurrent":
        learner["update"]["sequence_length"] = sequence_length
    updates = dict(replay_updates)
    if prioritized:
        pack_law = "independent_with_replacement" if family in ("dueling", "recurrent") else "successive_without_replacement"
        with_priority(learner, alpha=0.6, beta=0.4, annealing=True, sampling_mode=updates.pop("sampling_mode", pack_law))
        if family == "recurrent" and "sequence_objective" in updates:
            objective = updates.pop("sequence_objective")
            replay["sequence_objective"] = {"type": objective}
            if objective == "window_mean":
                replay["sequence_objective"]["priority_reduction"] = updates.pop("priority_reduction", "max_abs")
    else:
        updates.pop("sampling_mode", None)
        updates.pop("priority_reduction", None)
    if family != "recurrent":
        updates = {}
    replay.update(updates)
    write_level_documents(level_dir, document)
    return replay


def _run(
    tmp_path,
    monkeypatch,
    *,
    family,
    budget,
    minimum,
    batch_size=1,
    frequency=1,
    capacity=1024,
    sequence_length=3,
    prioritized=True,
    gamma=0.5,
    replay_updates=None,
):
    pack = tmp_path / "authored-pack"
    expected_options = _make_pack(
        pack,
        family=family,
        budget=budget,
        minimum=minimum,
        batch_size=batch_size,
        frequency=frequency,
        capacity=capacity,
        sequence_length=sequence_length,
        prioritized=prioritized,
        gamma=gamma,
        replay_updates={} if replay_updates is None else replay_updates,
    )
    audit = RunnerAudit(monkeypatch)
    with DemoRunner(
        config_dir=pack,
        world_roster=WorldRosterDeclaration(("readiness-world",)),
        level_name=LEVEL,
        db_path=tmp_path / "demo.db",
        checkpoint_dir=tmp_path / "checkpoints",
        max_episodes=budget + 3,
        max_environment_steps=budget,
    ) as runner:
        runner.run()
    assert runner.population is not None
    assert runner.population.total_steps == budget
    assert runner.completed_live_agent_steps == budget
    assert len(audit.steps) == budget
    assert all(row["eligible"] == 1 for row in audit.steps)
    return runner, audit, expected_options


def _assert_real_learning(runner, audit):
    population = runner.population
    assert population is not None
    assert audit.optimizer_steps, "This witness must reach the real Q optimizer"
    assert population.training_step_counter == len(audit.optimizer_steps) == len(audit.samples)
    assert all(row["changed"] and row["finite"] for row in audit.optimizer_steps)
    assert all(math.isfinite(row["loss"]) for row in audit.opportunities if row["after"] > row["before"])
    assert [row["tick"] for row in audit.optimizer_steps] == audit.scheduler_steps
    assert all(bool(sample["recorded"].all()) and bool(torch.isfinite(sample["weights"]).all()) for sample in audit.samples)
    assert all(bool((sample["weights"] > 0).all()) for sample in audit.samples)
    assert audit.construction["brain"] == runner.compiled.get_level(runner.level_name).brain.model_dump()
    assert audit.construction["learner"] == runner.compiled.get_level(runner.level_name).learner.model_dump()
    assert audit.construction["origins"] == dict(runner.resolved_launch.declaration_origins)
    assert population.learner_config.optimizer.learning_rate == 0.001
    assert population.learner_config.algorithm.target_sync_updates == 2
    for row in audit.opportunities:
        assert row["after"] - row["before"] == int(row["ready"])
    assert [row["tick"] for row in audit.samples] == [row["tick"] for row in audit.optimizer_steps]


def _assert_beta_follows_episodes(runner, audit, budget):
    """Beta reads completed batch episodes over the declared max_episodes, never the launch limits."""
    population = runner.population
    assert population is not None
    declared = budget + 14
    completed = population.clock_ledger.completed_batch_episodes
    assert 0 < completed < declared
    ticks = [tick for tick, _ in groupby(tick for _, tick in audit.beta_ticks)]
    assert ticks == list(range(completed + 1))
    state = population.replay_buffer.serialize()
    if population.is_recurrent:
        policy = state["priority_state"]
        assert policy["completed_episodes"] == completed
        assert policy["beta_episode_horizon"] == declared
    else:
        policy = state
        assert {horizon for horizon, _ in audit.beta_ticks} == {declared}
    assert policy["beta"] == pytest.approx(0.4 + 0.6 * completed / declared)


@pytest.mark.parametrize("law", LAWS)
def test_real_runner_owned_sampling_identity(tmp_path, monkeypatch, law):
    """A global-NumPy replay owner violates the explicit authored runner stream."""
    runner, audit, options = _run(
        tmp_path,
        monkeypatch,
        family="feedforward",
        budget=8,
        minimum=2,
        batch_size=2,
        replay_updates={"sampling_mode": law},
    )
    _assert_real_learning(runner, audit)
    _assert_beta_follows_episodes(runner, audit, 8)
    assert runner.compiled.get_level(runner.level_name).learner.replay.model_dump() == options
    initial = audit.construction["replay"]
    assert initial["sampling_rng"]["ownership"] == "owned_numpy_generator", "Runner replay must own its authored sampling stream"
    assert initial["sampling_rng"]["bit_generator"] == "PCG64"
    assert initial["sampling_rng"]["state"] == np.random.Generator(np.random.PCG64(42)).bit_generator.state
    assert initial["sampling_origin"] == "authored"
    assert initial["sampling_mode"] == law
    assert all(sample["mode"] == law for sample in audit.samples)
    final = runner.population.replay_buffer.serialize()
    assert final["sampling_rng"]["ownership"] == "owned_numpy_generator"
    assert final["sampling_rng"]["state"] != initial["sampling_rng"]["state"]
    setup = runner.population._replay_setup
    assert setup is not None
    assert setup.horizon == 22  # the declared max_episodes, not the launch limit


@pytest.mark.parametrize("family", ("feedforward", "recurrent"))
def test_real_runner_warmup1000(tmp_path, monkeypatch, family):
    """A batch-sized or pending-prefix warmup would cause an early Q update."""
    runner, audit, _ = _run(
        tmp_path,
        monkeypatch,
        family=family,
        budget=1004,
        minimum=1000,
        batch_size=2,
        replay_updates={"sequence_mode": "adaptive_prefix", "sequence_objective": "anchor_transition"},
    )
    _assert_real_learning(runner, audit)
    _assert_beta_follows_episodes(runner, audit, 1004)
    assert any(row["retained_before"] == 2 and row["updates_before"] == 0 for row in audit.steps)
    assert all(row["request"].min_transitions == 1000 for row in audit.opportunities)
    cold = [row for row in audit.opportunities if row["retained"] < 1000]
    assert cold and all(row["reason"] == "warmup" and row["before"] == row["after"] == 0 for row in cold)
    first_ready = next(row for row in audit.opportunities if row["ready"])
    assert first_ready["retained"] >= 1000 and first_ready["sampleable"] >= 2
    assert first_ready["before"] == 0 and first_ready["after"] == 1
    assert audit.optimizer_steps[0]["tick"] == first_ready["tick"]
    assert all(sample["request"].min_transitions == 1000 for sample in audit.samples)
    if family == "recurrent":
        assert first_ready["tick"] > 1000, "Pending current-episode rows must not satisfy retained warmup"


@pytest.mark.parametrize("law", LAWS)
def test_real_runner_recurrent_per(tmp_path, monkeypatch, law):
    """The authored recurrent PER policy must exist eagerly and actually learn."""
    runner, audit, options = _run(
        tmp_path,
        monkeypatch,
        family="recurrent",
        budget=10,
        minimum=2,
        batch_size=3,
        capacity=16,
        replay_updates={"sampling_mode": law},
    )
    _assert_real_learning(runner, audit)
    _assert_beta_follows_episodes(runner, audit, 10)
    population = runner.population
    assert population.is_recurrent and population.use_per
    assert population.brain_config.memory.type == "lstm"
    assert population.learner_config.replay.type == "sequential_prioritized"
    assert all(sample["mode"] == law for sample in audit.samples)
    assert all(sample["request"].sequence_length == 3 for sample in audit.samples)
    assert all(bool((sample["lengths"] >= 1).all()) and bool((sample["lengths"] <= 2).all()) for sample in audit.samples)
    initial = audit.construction["replay"]
    assert (
        initial.get("format_version") == SEQUENTIAL_PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION
    ), "Runner must construct its selected captured recurrent PER, before rollout"
    assert initial["replay_options"]["sampling_mode"] == options["sampling_mode"]
    assert initial["replay_options"]["sequence_mode"] == options["sequence_mode"]
    assert initial["replay_options"]["retention_mode"] == options["retention_mode"]
    assert initial["replay_options"]["sequence_objective"] == options["sequence_objective"]
    assert initial["num_transitions"] == 0
    priority = initial["priority_state"]
    assert priority["sampling_mode"] == law
    assert priority["origin"] == "authored"
    assert priority["rng"]["bit_generator"] == "PCG64"
    assert priority["rng"]["state"] == np.random.Generator(np.random.PCG64(42)).bit_generator.state
    assert priority["completed_episodes"] == 0
    assert priority["beta_episode_horizon"] == 24
    if law == "independent_with_replacement":
        first = next(row for row in audit.opportunities if row["ready"])
        assert first["sampleable"] == 2 and first["request"].batch_size == 3
    else:
        assert any(row["reason"] == "batch_unavailable" and row["sampleable"] == 2 for row in audit.opportunities)


@pytest.mark.parametrize("family,prioritized", (("feedforward", False), ("dueling", True), ("token_set", True), ("recurrent", True)))
def test_real_runner_family_cadence_and_zero_gamma(tmp_path, monkeypatch, family, prioritized):
    """Vector ticks schedule attempts; successful updates alone advance LR/target."""
    runner, audit, options = _run(
        tmp_path,
        monkeypatch,
        family=family,
        budget=15,
        minimum=4,
        frequency=3,
        capacity=32,
        prioritized=prioritized,
        gamma=0.0,
    )
    _assert_real_learning(runner, audit)
    assert [row["tick"] for row in audit.opportunities] == [3, 6, 9, 12, 15]
    assert [row["tick"] for row in audit.optimizer_steps] == [6, 9, 12, 15]
    assert audit.scheduler_steps == [6, 9, 12, 15]
    assert audit.target_copies == [(9, 2), (15, 4)]
    successes = [row for row in audit.opportunities if row["after"] > row["before"]]
    assert [row["lr"] for row in successes] == pytest.approx([0.001, 0.0005, 0.0005, 0.00025])
    assert runner.population.scheduler.last_epoch - audit.construction["scheduler"]["last_epoch"] == 4
    assert all(row["request"].min_transitions == 4 for row in audit.opportunities)
    assert runner.population.learner_config.algorithm.gamma == runner.compiled.get_level(runner.level_name).learner.algorithm.gamma == 0.0
    assert runner.population.brain_config.memory.type == ("lstm" if family == "recurrent" else "none")
    assert runner.population.learner_config.replay.capacity == 32
    assert runner.compiled.get_level(runner.level_name).learner.replay.model_dump() == options
    assert len(audit.losses) == 4
    for row in audit.losses:
        torch.testing.assert_close(row["targets"], row["rewards"], rtol=0, atol=0)
    if prioritized:
        _assert_beta_follows_episodes(runner, audit, 15)
    else:
        assert audit.beta_ticks == []


def test_capacity1_full_window_refuses_at_compile(tmp_path):
    """Capacity1/L8 cannot hold a full window: the declaration is refused, not run to zero updates."""
    pack = tmp_path / "authored-pack"
    _make_pack(
        pack,
        family="recurrent",
        budget=8,
        minimum=1,
        batch_size=1,
        frequency=1,
        capacity=1,
        sequence_length=8,
        prioritized=True,
        gamma=0.5,
        replay_updates={"sequence_mode": "fixed_full", "retention_mode": "transition_tail", "sequence_objective": "anchor_transition"},
    )
    message = r"RECURRENT_REPLAY_UNTRAINABLE.*sequence_length \(8\) at .* exceeds learner\.replay\.capacity \(1\)"
    with pytest.raises(CompilationError, match=message):
        UniverseCompiler().compile(pack, use_cache=False)


def test_real_runner_window_diagnostic(tmp_path, monkeypatch):
    """A real one-step prefix remains usable at capacity 1."""
    runner, audit, _ = _run(
        tmp_path,
        monkeypatch,
        family="recurrent",
        budget=8,
        minimum=1,
        capacity=1,
        sequence_length=8,
        replay_updates={
            "sequence_mode": "adaptive_prefix",
            "retention_mode": "transition_tail",
            "sequence_objective": "anchor_transition",
        },
    )
    _assert_beta_follows_episodes(runner, audit, 8)
    assert runner.population.replay_buffer.retained_transitions == 1
    _assert_real_learning(runner, audit)
    assert all(torch.equal(sample["lengths"], torch.ones(1, dtype=torch.long)) for sample in audit.samples)
    assert all(row["retained"] == row["sampleable"] == 1 for row in audit.opportunities if row["ready"])
