"""Learning-path regressions driven through the real runner and compiler."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import append_rules, read_level_documents, write_level_documents
from tests.test_townlet.helpers.meter_variables import edit_meter_variable
from tests.test_townlet.regressions.bac.test_shutdown_discards_open_episode import _same as _same_checkpoint
from tests.test_townlet.regressions.fixtures.replay_config import with_priority
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.database import read_checkpoint_frontier
from townlet.demo.runner import DemoRunner
from townlet.population.vectorized import VectorizedPopulation
from townlet.training import dqn_learner
from townlet.training.checkpoint_utils import load_checkpoint_for_mode, persist_checkpoint_digest, validate_demo_continuation_fields
from townlet.training.dqn_learner import DQNLearner
from townlet.training.load_modes import select_latest_checkpoint
from townlet.training.q_targets import legal_td_target
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError, CompilationErrorCollector
from townlet.universe.raw_configs_v21 import CurriculumLevel
from townlet.universe.validation.semantics import _learner_cross_checks

PACKS = Path(__file__).resolve().parents[4] / "configs/test/bac_remediation"
LEVEL = "L0_0_minimal"


def _pack(
    dest: Path,
    family: str,
    *,
    brain=None,
    prioritized: bool = False,
    training=None,
    worlds: int = 1,
    minimum: int = 4,
    batch: int = 2,
    capacity: int = 1024,
    sequence: int = 3,
    max_steps: int = 5,
    episodes: int = 100,
) -> Path:
    shutil.copytree(PACKS / family, dest, ignore=shutil.ignore_patterns(".compiled"))
    brain_path = dest / "brain.yaml"
    document = yaml.safe_load(brain_path.read_text())["brain"]
    if brain is not None:
        brain(document)
    brain_path.write_text(yaml.safe_dump({"brain": document}, sort_keys=False))
    level_dir = dest / "levels" / LEVEL
    document = read_level_documents(level_dir)
    block = document["learner"]
    document["run"]["identity"].update(worlds=worlds, episodes=episodes)
    document["curriculum"]["episode"]["time_limit"] = max_steps
    block["replay"].update(capacity=capacity, batch_size=batch, min_size=minimum)
    if family == "recurrent":
        block["update"]["sequence_length"] = sequence
    if prioritized:
        law = "independent_with_replacement" if family in ("dueling", "recurrent") else "successive_without_replacement"
        with_priority(block, alpha=0.6, beta=0.4, annealing=True, sampling_mode=law)
    block["update"]["train_frequency"] = 1
    if training is not None:
        training(block)
    write_level_documents(level_dir, document)
    return dest


def _runner(pack: Path, work: Path, *, worlds: int = 1, max_episodes: int | None = None, max_environment_steps: int | None = None):
    return DemoRunner(
        config_dir=pack,
        world_roster=WorldRosterDeclaration(tuple(f"w{i}" for i in range(worlds))),
        level_name=LEVEL,
        db_path=work / "demo.db",
        checkpoint_dir=work / "ckpt",
        max_episodes=max_episodes,
        max_environment_steps=max_environment_steps,
    )


def _run(pack: Path, work: Path, *, stop_at: int | None = None, **kwargs):
    work.mkdir(parents=True, exist_ok=True)
    runner = _runner(pack, work, **kwargs)
    with runner:
        if stop_at is None:
            runner.run()
        else:
            complete = runner._complete_training_episode

            def stop():
                complete()
                if runner.population.clock_ledger.completed_batch_episodes == stop_at:
                    runner.should_shutdown = True

            with patch.object(runner, "_complete_training_episode", side_effect=stop):
                runner.run()
    return runner


def _weights(network: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in network.state_dict().items()}


def _same(left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]) -> bool:
    return left.keys() == right.keys() and all(torch.equal(left[key], right[key]) for key in left)


def _double_dqn(block):
    block["algorithm"]["double"] = True


def _dropout(family: str):
    def edit(brain):
        if family == "recurrent":
            brain["memory"].update(num_layers=2, dropout=0.5)
        elif family == "token_set":
            brain["head"]["dropout"] = 0.5
        else:
            brain["encoder"]["dropout"] = 0.5

    return edit


def _die_early(root: Path) -> None:
    edit_meter_variable(root, "energy", initial_value=0.03)


def _die_on_second_tick(root: Path) -> None:
    rule = {
        "id": "end_at_tick_two",
        "phase": "after_effects",
        "condition": "tick >= 1",  # Transition rules read the tick before it advances.
        "writes": [
            {
                "variable_id": "energy",
                "expression": "0.0",
                "composition": "overwrite",
                "condition": None,
                "clamp": None,
                "effect": None,
            }
        ],
    }
    append_rules(root, [rule], path=root / "levels" / LEVEL / "rules.yaml")


def _beta(population: VectorizedPopulation) -> float:
    state = population.replay_buffer.serialize()
    return state["priority_state"]["beta"] if population.is_recurrent else state["beta"]


@pytest.mark.parametrize("family", ["feedforward", "dueling", "recurrent", "token_set"])
def test_rollout_selects_actions_in_eval_mode(tmp_path, monkeypatch, family):
    """Dropout belongs to the learning update: the same observation must give the same rollout Q."""
    rows = []
    original = VectorizedPopulation._rollout_q

    def observed(self, eligible):
        hidden = None if self.rollout_hidden is None else (self.rollout_hidden[0].clone(), self.rollout_hidden[1].clone())
        first = original(self, eligible)
        with torch.no_grad():
            if self.is_recurrent:
                second = self.q_network(self.current_obs.unsqueeze(1), hidden)[0][:, 0]
            else:
                second = self.q_network(self.current_obs)
        rows.append((self.q_network.training, self.target_network.training, torch.equal(first, second)))
        return first

    monkeypatch.setattr(VectorizedPopulation, "_rollout_q", observed)
    runner = _run(_pack(tmp_path / "pack", family, brain=_dropout(family)), tmp_path / "work", max_episodes=4)
    assert runner.population.training_step_counter > 0, "control: the learner must have updated between rollout steps"
    assert rows and all(row == (False, False, True) for row in rows)


@pytest.mark.parametrize("family", ["feedforward", "recurrent", "token_set"])
def test_resume_with_dropout_is_bit_exact(tmp_path, family):
    pack = _pack(tmp_path / "pack", family, brain=_dropout(family), training=_double_dqn, worlds=2, episodes=6)
    whole = _run(pack, tmp_path / "whole", worlds=2)
    _run(pack, tmp_path / "split", worlds=2, stop_at=3)
    resumed = _run(pack, tmp_path / "split", worlds=2)
    assert resumed.population.clock_ledger.completed_batch_episodes == 6
    assert resumed.population.training_step_counter == whole.population.training_step_counter > 0
    assert _same(_weights(whole.population.q_network), _weights(resumed.population.q_network))
    assert _same(_weights(whole.population.target_network), _weights(resumed.population.target_network))


def test_resume_after_replay_wrap_is_bit_exact(tmp_path):
    pack = _pack(tmp_path / "pack", "feedforward", worlds=2, capacity=100, max_steps=9, episodes=7)
    whole = _run(pack, tmp_path / "whole", worlds=2)
    first = _run(pack, tmp_path / "split", worlds=2, stop_at=6)
    cut = first._last_native_checkpoint
    live_replay = first.population.replay_buffer
    assert cut["completed_live_agent_steps"] == 108
    assert (live_replay.size, live_replay.position, live_replay.has_wrapped) == (100, 8, True)

    resumed = _run(pack, tmp_path / "split", worlds=2)
    assert resumed._loaded_model.checkpoint.next_episode == 6
    expected = whole._last_native_checkpoint["population_state"]
    actual = resumed._last_native_checkpoint["population_state"]
    assert actual["clock_ledger"]["optimizer_updates"] > cut["population_state"]["clock_ledger"]["optimizer_updates"]
    for key in ("q_network", "target_network", "optimizer", "exploration_state", "replay_buffer"):
        _same_checkpoint(expected[key], actual[key], key)


@pytest.mark.parametrize("family", ["feedforward", "recurrent"])
def test_per_beta_anneals_over_declared_episodes(tmp_path, monkeypatch, family):
    """Early deaths do not stall beta: updates in the last declared episode sample at 1 - (1 - beta0)/N."""
    sampled = []
    update = VectorizedPopulation._update

    def observed(self, batch):
        sampled.append((self.clock_ledger.completed_batch_episodes, _beta(self)))
        return update(self, batch)

    monkeypatch.setattr(VectorizedPopulation, "_update", observed)
    pack = _pack(tmp_path / "pack", family, prioritized=True, minimum=2, max_steps=10, episodes=12)
    _die_early(pack)
    population = _run(pack, tmp_path / "work").population
    assert population.clock_ledger.completed_batch_episodes == 12
    assert population.total_steps < 12 * 10, "control: episodes must end before the step limit"
    assert sampled and all(beta == pytest.approx(0.4 + 0.6 * episodes / 12) for episodes, beta in sampled)
    assert max(beta for _, beta in sampled) == pytest.approx(1.0 - 0.6 / 12), "the last declared episode samples one step short of 1.0"
    assert _beta(population) == 1.0, "the completed run's saved beta"


@pytest.mark.parametrize("family", ["feedforward", "recurrent"])
def test_per_schedule_ignores_stop_limit_and_extension(tmp_path, family):
    """Run-to-8 and run-to-3-then-extend-to-8 are the same learner; the declared run horizon does not change."""
    pack = _pack(tmp_path / "pack", family, prioritized=True, worlds=2, episodes=20)
    whole = _run(pack, tmp_path / "whole", worlds=2, max_episodes=8)
    first = _run(pack, tmp_path / "split", worlds=2, max_episodes=3)
    assert first.population.clock_ledger.completed_batch_episodes == 3
    assert _beta(first.population) == pytest.approx(0.4 + 0.6 * 3 / 20)
    resumed = _run(pack, tmp_path / "split", worlds=2, max_episodes=8)
    assert resumed.population.clock_ledger.completed_batch_episodes == 8
    assert _beta(whole.population) == _beta(resumed.population) == pytest.approx(0.4 + 0.6 * 8 / 20)
    assert resumed.population.training_step_counter == whole.population.training_step_counter > 0
    assert _same(_weights(whole.population.q_network), _weights(resumed.population.q_network))


def _compile(pack: Path):
    return UniverseCompiler().compile(pack, use_cache=False)


def _replay_options(**updates):
    def edit(block):
        block["replay"].update(updates)

    return edit


def test_recurrent_replay_with_an_oversized_window_refuses_at_compile(tmp_path):
    geometry = dict(training=_replay_options(sequence_mode="fixed_full"), capacity=4, minimum=2, sequence=8, max_steps=9)
    pack = _pack(tmp_path / "pack", "recurrent", **geometry)
    with pytest.raises(CompilationError, match=r"sequence_length \(8\) at .* exceeds learner.replay.capacity \(4\)") as refusal:
        _compile(pack)
    assert "learner.yaml" in str(refusal.value)
    _compile(_pack(tmp_path / "flat", "feedforward", **{key: value for key, value in geometry.items() if key != "training"}))


def test_run_that_never_updates_fails_loudly(tmp_path):
    """A finished run whose replay never became ready is a failure, not a quiet success."""
    edit = _replay_options(sequence_mode="fixed_full", retention_mode="transition_tail")
    pack = _pack(tmp_path / "pack", "recurrent", training=edit, minimum=2, sequence=8, max_steps=10, episodes=12)
    _die_early(pack)
    runner = _runner(pack, tmp_path / "work")
    with runner, pytest.raises(RuntimeError, match=r"zero optimizer updates: replay window_unavailable.*run\.yaml"):
        runner.run()
    assert runner._terminal_status == "failed"
    assert runner.population.clock_ledger.completed_batch_episodes == 12
    assert runner.population.clock_ledger.eligible_transitions >= 2


def test_whole_episode_retention_below_the_eviction_bound_trains(tmp_path):
    """min_size above capacity - max_steps + 1 is reachable in practice and must not be refused."""
    edit = _replay_options(sequence_mode="adaptive_prefix", retention_mode="whole_episode")
    pack = _pack(tmp_path / "pack", "recurrent", training=edit, capacity=10, minimum=6, max_steps=6, episodes=8)
    assert _run(pack, tmp_path / "work").population.training_step_counter > 0


def test_whole_episode_retention_can_train_when_terminals_precede_the_step_cap(tmp_path):
    options = _replay_options(sequence_mode="fixed_full", retention_mode="whole_episode")
    pack = _pack(tmp_path / "pack", "recurrent", training=options, capacity=8, minimum=2, sequence=2, max_steps=9, episodes=2)
    _die_on_second_tick(pack)
    _compile(pack)
    runner = _run(pack, tmp_path / "work")
    assert runner.population.total_steps == 4
    assert runner.population.training_step_counter > 0


def test_declared_run_that_never_warms_up_fails(tmp_path):
    """Whatever keeps the learner from updating, completing the declared episodes with zero updates is a failure."""
    pack = _pack(tmp_path / "pack", "feedforward", minimum=100, max_steps=10, episodes=12)
    _die_early(pack)
    runner = _runner(pack, tmp_path / "work")
    with runner, pytest.raises(RuntimeError, match=r"declared 12 episodes with zero optimizer updates: replay warmup.*run\.yaml"):
        runner.run()
    assert runner._terminal_status == "failed"
    assert runner.population.replay_buffer.retained_transitions < 100, "control: early deaths keep replay below min_size"
    assert read_checkpoint_frontier(runner.db_path).next_episode == runner.current_episode == 12


def test_launch_limited_run_is_not_judged(tmp_path):
    """A stop limit below the declared episodes ends an invocation, not the run."""
    pack = _pack(tmp_path / "pack", "feedforward", minimum=100, max_steps=10, episodes=12)
    _die_early(pack)
    runner = _run(pack, tmp_path / "work", max_episodes=2)
    assert runner._terminal_status == "completed" and runner.population.training_step_counter == 0


def test_checkpoint_refuses_failed_verdict_before_declared_horizon(tmp_path):
    pack = _pack(tmp_path / "pack", "feedforward", minimum=100, max_steps=10, episodes=12)
    _die_early(pack)
    runner = _run(pack, tmp_path / "work", max_episodes=2)
    run_id = runner.training_run.run_id
    checkpoint = select_latest_checkpoint(runner.checkpoint_dir, run_id=run_id)
    assert checkpoint is not None and checkpoint.next_episode == 2
    assert runner.population.clock_ledger.optimizer_updates == 0
    payload = load_checkpoint_for_mode(checkpoint.path, source_run_id=run_id, requested_mode="learned_fresh_episode")
    assert payload["declared_horizon_verdict"] == {"status": "pending"}
    payload["declared_horizon_verdict"] = {"status": "failed", "diagnosis": "spurious failure"}
    torch.save(payload, checkpoint.path)
    persist_checkpoint_digest(checkpoint.path)

    with pytest.raises(ValueError, match="declared_horizon_verdict"):
        load_checkpoint_for_mode(checkpoint.path, source_run_id=run_id, requested_mode="learned_fresh_episode")


@pytest.mark.parametrize(
    "status,completed,updates",
    [("passed", 2, 1), ("exempt", 2, 0), ("pending", 3, 0), ("failed", 3, 1), ("passed", 3, 0)],
)
def test_checkpoint_verdict_must_match_saved_episode_and_update_clocks(status, completed, updates):
    verdict = {"status": status}
    if status == "failed":
        verdict["diagnosis"] = "no updates"
    payload = {
        "declared_horizon_verdict": verdict,
        "episode": completed,
        "completed_live_agent_steps": 10,
        "epsilon": 0.5,
        "run_identity": {"seed": 42, "worlds": 1, "episodes": 3},
        "population_state": {
            "clock_ledger": {"completed_batch_episodes": completed, "optimizer_updates": updates, "eligible_transitions": 10},
            "exploration_state": {"selector": {"epsilon": 0.5}},
        },
    }
    with pytest.raises(ValueError, match="declared_horizon_verdict"):
        validate_demo_continuation_fields(payload)


@pytest.mark.parametrize("ends_at_terminal", [False, True])
def test_only_budget_cut_completion_is_exempt_from_zero_update_rule(tmp_path, monkeypatch, ends_at_terminal):
    def cadence(block):
        block["update"]["train_frequency"] = 5

    pack = _pack(tmp_path / "pack", "feedforward", training=cadence, minimum=1, max_steps=5, episodes=1)
    budget = 2 if ends_at_terminal else 1
    if ends_at_terminal:
        _die_on_second_tick(pack)
    runner = _runner(pack, tmp_path / "work", max_environment_steps=budget)
    with runner:
        if ends_at_terminal:
            with pytest.raises(RuntimeError, match="zero optimizer updates"):
                runner.run()
        else:
            runner.run()
    assert runner.population.clock_ledger.completed_batch_episodes == 1
    assert runner.population.training_step_counter == 0
    assert runner.completed_live_agent_steps == budget
    assert runner._terminal_status == ("failed" if ends_at_terminal else "completed")

    run_id = runner.training_run.run_id
    checkpoint = select_latest_checkpoint(runner.checkpoint_dir, run_id=run_id)
    assert checkpoint is not None and checkpoint.next_episode == 1
    payload = load_checkpoint_for_mode(checkpoint.path, source_run_id=run_id, requested_mode="learned_fresh_episode")
    verdict = payload["declared_horizon_verdict"]
    if ends_at_terminal:
        assert verdict["status"] == "failed" and "zero optimizer updates" in verdict["diagnosis"]
    else:
        assert verdict == {"status": "exempt"}

    def no_diagnosis(_population):
        pytest.fail("Reopening must use the saved judgement")

    monkeypatch.setattr(VectorizedPopulation, "zero_update_diagnosis", no_diagnosis)
    reopened = _runner(pack, tmp_path / "work", max_environment_steps=budget)
    with reopened:
        if ends_at_terminal:
            with pytest.raises(RuntimeError, match="zero optimizer updates"):
                reopened.run()
        else:
            reopened.run()
    assert reopened._terminal_status == runner._terminal_status
    assert reopened.current_episode == runner.current_episode == 1
    assert reopened.population.total_steps == runner.population.total_steps == budget


def test_extended_launch_cannot_train_past_failed_declared_horizon(tmp_path):
    def cadence(block):
        block["update"]["train_frequency"] = 5

    pack = _pack(tmp_path / "pack", "feedforward", training=cadence, minimum=1, max_steps=5, episodes=1)
    _die_on_second_tick(pack)
    runner = _runner(pack, tmp_path / "work", max_episodes=3)
    with runner, pytest.raises(RuntimeError, match="declared 1 episodes with zero optimizer updates"):
        runner.run()
    assert runner._terminal_status == "failed"
    assert runner.current_episode == 1
    assert runner.population.training_step_counter == 0
    reopened = _runner(pack, tmp_path / "work", max_episodes=3)
    with reopened, pytest.raises(RuntimeError, match="declared 1 episodes with zero optimizer updates"):
        reopened.run()
    assert reopened._terminal_status == "failed"
    assert reopened.current_episode == 1 and reopened.population.total_steps == 2


@pytest.mark.parametrize(
    "episodes,worlds,frequency,upper_bound",
    [(1, 1, 1, 0), (1, 2, 1, 4), (2, 1, 1, 5), (2, 2, 3, 13)],
)
def test_recurrent_replay_bound_counts_only_episodes_available_before_the_last_training_tick(
    tmp_path, episodes, worlds, frequency, upper_bound
):
    def cadence(block):
        block["update"]["train_frequency"] = frequency

    geometry = dict(episodes=episodes, worlds=worlds, batch=1, max_steps=5, training=cadence)
    with pytest.raises(
        CompilationError, match=rf"{upper_bound} retained transitions at most through the last usable learner tick"
    ) as refusal:
        _compile(_pack(tmp_path / "impossible", "recurrent", minimum=upper_bound + 1, **geometry))
    assert "learner.yaml" in str(refusal.value)
    if upper_bound:
        _compile(_pack(tmp_path / "reachable", "recurrent", minimum=upper_bound, **geometry))
    _compile(_pack(tmp_path / "flat", "feedforward", minimum=upper_bound + 1, **geometry))


@pytest.mark.parametrize("prioritized", [False, True])
def test_recurrent_replay_can_draw_a_batch_larger_than_the_available_rows_with_replacement(tmp_path, prioritized):
    updates = {"sequence_mode": "adaptive_prefix"}
    if prioritized:
        updates["sampling_mode"] = "independent_with_replacement"
    options = _replay_options(**updates)
    pack = _pack(tmp_path / "pack", "recurrent", prioritized=prioritized, training=options, minimum=1, batch=6, capacity=5, episodes=2)
    assert _run(pack, tmp_path / "work").population.training_step_counter > 0


def test_recurrent_prioritized_refuses_impossible_batch_without_replacement(tmp_path):
    options = _replay_options(sequence_mode="fixed_full", sampling_mode="successive_without_replacement")
    pack = _pack(tmp_path / "pack", "recurrent", prioritized=True, training=options, minimum=1, episodes=2, sequence=3, batch=4)
    with pytest.raises(CompilationError, match="at most 3 sampleable units"):
        _compile(pack)


def test_recurrent_prioritized_can_train_at_the_available_batch_bound(tmp_path):
    options = _replay_options(sequence_mode="fixed_full", sampling_mode="successive_without_replacement")
    pack = _pack(tmp_path / "pack", "recurrent", prioritized=True, training=options, minimum=1, episodes=2, sequence=3, batch=3)

    assert _run(pack, tmp_path / "work").population.training_step_counter > 0


def test_recurrent_full_window_must_fit_before_the_last_training_tick(tmp_path):
    options = _replay_options(sequence_mode="fixed_full")
    pack = _pack(tmp_path / "pack", "recurrent", training=options, worlds=2, minimum=1, sequence=5, episodes=1)
    with pytest.raises(CompilationError, match=r"no full window.*before the last training tick"):
        _compile(pack)


@pytest.mark.parametrize("retention", ["whole_episode", "transition_tail"])
def test_full_window_replay_refuses_warmup_that_only_counts_short_fragments(tmp_path, retention):
    options = _replay_options(sequence_mode="fixed_full", retention_mode=retention)
    geometry = dict(training=options, sequence=2, batch=4, max_steps=2, episodes=4)
    with pytest.raises(CompilationError, match=r"2 eligible transitions at most.*learner\.replay\.min_size \(3\)") as refusal:
        _compile(_pack(tmp_path / "impossible", "recurrent", capacity=3, minimum=3, **geometry))
    assert "learner.yaml" in str(refusal.value)

    _compile(_pack(tmp_path / "reachable", "recurrent", capacity=3, minimum=2, **geometry))
    _compile(_pack(tmp_path / "two-windows", "recurrent", capacity=4, minimum=3, **geometry))


@pytest.mark.parametrize(
    "frequency,diagnosis",
    [(1, "replay became ready only after the last training tick.*identity.episodes"), (3, "no training tick was reached.*train_frequency")],
)
def test_final_episode_can_make_replay_ready_too_late_to_update(tmp_path, frequency, diagnosis):
    def cadence(block):
        block["update"]["train_frequency"] = frequency

    pack = _pack(tmp_path / "pack", "recurrent", training=cadence, minimum=2, max_steps=10, episodes=2)
    _die_early(pack)
    runner = _runner(pack, tmp_path / "work")
    with runner, pytest.raises(RuntimeError, match=diagnosis + r".*run\.yaml"):
        runner.run()
    assert runner._terminal_status == "failed"
    assert runner.population.clock_ledger.completed_batch_episodes == 2
    assert runner.population.replay_buffer.readiness(runner.population._replay_request()).ready


@pytest.mark.parametrize(
    "geometry,located",
    [
        (
            dict(minimum=500, max_steps=5, episodes=2),
            r"10 retained transitions at most through the last usable learner tick.*min_size \(500\)",
        ),
        (
            dict(worlds=2, episodes=1, max_steps=5, train_frequency=3, minimum=7, batch=1),
            r"6 retained transitions at most through the last usable learner tick.*min_size \(7\)",
        ),
        (
            dict(max_steps=5, episodes=3, train_frequency=1000),
            r"cannot reach learner\.update\.train_frequency \(1000\)",
        ),
        (
            dict(capacity=16, batch=32, minimum=2),
            r"at most 16 sampleable units, fewer than .*replay\.batch_size \(32\).*without replacement",
        ),
    ],
)
def test_run_that_cannot_update_by_arithmetic_refuses_at_compile(tmp_path, geometry, located):
    frequency = geometry.pop("train_frequency", 1)

    def edit(block):
        block["update"]["train_frequency"] = frequency

    pack = _pack(tmp_path / "pack", "feedforward", training=edit, **geometry)
    with pytest.raises(CompilationError, match=located) as refusal:
        _compile(pack)
    assert "learner.yaml" in str(refusal.value)


@pytest.mark.parametrize("capacity", [8, 16])
def test_flat_prioritized_replay_can_train_with_replacement_above_available_rows(tmp_path, capacity):
    def edit(block):
        block["update"]["train_frequency"] = 2
        block["replay"]["sampling_mode"] = "independent_with_replacement"

    pack = _pack(
        tmp_path / "pack",
        "feedforward",
        prioritized=True,
        training=edit,
        worlds=2,
        episodes=2,
        max_steps=2,
        minimum=1,
        batch=9,
        capacity=capacity,
    )
    _compile(pack)
    assert _run(pack, tmp_path / "work", worlds=2).population.training_step_counter == 2


def test_cosine_floor_above_the_learning_rate_refuses_at_compile(tmp_path):
    def cosine(learner):
        learner["optimizer"]["schedule"] = {"type": "cosine", "t_max": 5, "eta_min": 0.5}

    pack = _pack(tmp_path / "pack", "feedforward", training=cosine)
    with pytest.raises(CompilationError, match=r"optimizer\.schedule\.eta_min must not exceed optimizer\.learning_rate"):
        _compile(pack)


@pytest.mark.parametrize("prioritized", [False, True])
def test_flat_replay_capacity_refuses_below_one_vector_tick(tmp_path, prioritized):
    pack = _pack(
        tmp_path / "pack", "feedforward", prioritized=prioritized, worlds=5, capacity=4, minimum=2, batch=2, max_steps=1, episodes=1
    )
    with pytest.raises(CompilationError, match="FLAT_REPLAY_CAPACITY_BELOW_POPULATION") as refusal:
        _compile(pack)
    message = str(refusal.value)
    assert re.search(r"replay.capacity \(4\) at .*learner.yaml:\d+", message)
    assert re.search(r"run.identity.worlds \(5\) at .*run.yaml:\d+", message)


def test_flat_replay_diagnostic_accounts_for_retention_capacity(tmp_path):
    pack = _pack(tmp_path / "pack", "feedforward", worlds=5, capacity=6, max_steps=1, episodes=2)
    level = _compile(pack).get_level(LEVEL)
    # The schema already rejects min_size > capacity. Exercise the semantic diagnostic directly.
    buffer = level.learner.replay.model_copy(update={"min_size": 7})
    learner = level.learner.model_copy(update={"replay": buffer})

    errors = CompilationErrorCollector(stage="semantics")
    raw_level = CurriculumLevel(name=LEVEL, family_values={**level.family_values, "learner": learner}, curriculum=level.curriculum)
    _learner_cross_checks(raw_level, brain=level.brain, directory=pack, source_map=None, errors=errors)
    with pytest.raises(CompilationError, match="6 retained transitions at most .*fewer than learner.replay.min_size \\(7\\)"):
        errors.check_and_raise()


def test_nonfinite_gradient_stops_the_update(tmp_path, monkeypatch):
    """A NaN loss must not reach the optimizer as a silently clipped step."""
    original = DQNLearner._loss_values

    def poisoned(self, predictions, targets):
        return original(self, predictions, targets) * float("nan")

    monkeypatch.setattr(DQNLearner, "_loss_values", poisoned)
    pack = _pack(tmp_path / "pack", "feedforward")
    with pytest.raises(RuntimeError, match="non-finite"):
        _run(pack, tmp_path / "work", max_episodes=4)


@pytest.mark.parametrize("family", ["feedforward", "recurrent", "token_set"])
def test_double_dqn_selects_successor_actions_without_dropout(tmp_path, monkeypatch, family):
    """Only the gradient-carrying prediction forward sees a dropout mask; action selection does not."""
    online_modes, target_modes = set(), set()
    pack = _pack(tmp_path / "pack", family, brain=_dropout(family), training=_double_dqn)
    runner = _runner(pack, tmp_path / "work", max_episodes=4)
    load = DemoRunner.load_checkpoint

    def observe(target):
        result = load(target)
        for network, modes in ((target.population.q_network, online_modes), (target.population.target_network, target_modes)):
            for layer in network.modules():
                if isinstance(layer, torch.nn.Dropout):
                    layer.register_forward_hook(lambda module, *_, seen=modes: seen.add((module.training, torch.is_grad_enabled())))
        return result

    monkeypatch.setattr(DemoRunner, "load_checkpoint", observe)
    with runner:
        runner.run()
    assert runner.population.training_step_counter > 0
    assert online_modes == {(True, True), (False, False)}
    assert target_modes == {(False, False)}


def test_flat_double_dqn_restores_training_mode_when_successor_forward_raises(tmp_path, monkeypatch):
    update = VectorizedPopulation._update

    def reject_successor(module, _inputs, _output):
        if not module.training:
            raise RuntimeError("successor forward failed")

    def observe_update(population, batch):
        online = population.q_network
        assert online.training
        hook = online.register_forward_hook(reject_successor)
        try:
            update(population, batch)
        finally:
            hook.remove()
            # Check before the outer learner returns the network to rollout mode.
            assert online.training

    monkeypatch.setattr(VectorizedPopulation, "_update", observe_update)
    pack = _pack(tmp_path / "pack", "feedforward", brain=_dropout("feedforward"), training=_double_dqn)
    with pytest.raises(RuntimeError, match="successor forward failed"):
        _run(pack, tmp_path / "work", max_episodes=1)


@pytest.mark.parametrize("dropout", [0.0, 0.5])
def test_recurrent_double_dqn_selection_uses_an_eval_prefix(tmp_path, monkeypatch, dropout):
    def brain(doc):
        doc["memory"].update(num_layers=2, dropout=dropout)

    def training(block):
        _double_dqn(block)
        _replay_options(sequence_mode="fixed_full")(block)

    checked = False
    update = VectorizedPopulation._update

    def check_update(self, batch):
        nonlocal checked
        if checked:
            return update(self, batch)
        online = self.q_network
        assert online.training and batch.lengths.tolist() == [3, 3]
        selections = []
        eval_sequences = []

        def observe_target(rewards, dones, selector, target, legal, **kwargs):
            selections.append((selector.clone(), legal.clone(), dones.clone()))
            return legal_td_target(rewards, dones, selector, target, legal, **kwargs)

        def observe_forward(module, inputs, _output):
            if not module.training:
                assert not torch.is_grad_enabled()
                eval_sequences.append(inputs[0].clone())

        hook = online.register_forward_hook(observe_forward)
        try:
            with torch.random.fork_rng(devices=[]), patch.object(dqn_learner, "legal_td_target", new=observe_target):
                torch.manual_seed(11)
                prediction_a, target_a, _ = self._learner._recurrent_predictions(batch)
                selected_a = selections.copy()
                selections.clear()
                torch.manual_seed(37)
                prediction_b, target_b, _ = self._learner._recurrent_predictions(batch)
        finally:
            hook.remove()

        assert online.training
        assert torch.equal(target_a, target_b)
        assert len(selected_a) == len(selections) == 3
        assert all(torch.equal(q_a, q_b) for (q_a, _, _), (q_b, _, _) in zip(selected_a, selections, strict=True))
        expected_sequence = torch.cat((batch.observations[:, :1], batch.next_observations), dim=1)
        assert len(eval_sequences) == 2
        assert all(torch.equal(sequence, expected_sequence) for sequence in eval_sequences)
        if dropout:
            assert not torch.equal(prediction_a, prediction_b), "control: the training forward must see different dropout"
        else:
            assert torch.equal(prediction_a, prediction_b)
            # At 7ba9717364, selection branched from the training-mode hidden state.
            hidden = online.initial_hidden(len(batch.lengths), self.device)
            with torch.no_grad():
                for t, (eval_q, legal, dones) in enumerate(selected_a):
                    _, hidden = online(batch.observations[:, t : t + 1], hidden)
                    legacy_q, _ = online(batch.next_observations[:, t : t + 1], hidden)
                    legacy_actions = legacy_q[:, 0].masked_fill(~legal, -torch.inf).argmax(dim=1)
                    eval_actions = eval_q.masked_fill(~legal, -torch.inf).argmax(dim=1)
                    assert torch.equal(legacy_actions[~dones], eval_actions[~dones])
        checked = True
        return update(self, batch)

    monkeypatch.setattr(VectorizedPopulation, "_update", check_update)
    pack = _pack(tmp_path / "pack", "recurrent", brain=brain, training=training, episodes=2)
    runner = _run(pack, tmp_path / "work")
    assert checked and runner.population.training_step_counter > 0


@pytest.mark.parametrize("family", ["feedforward", "recurrent"])
def test_replay_kind_refuses_memory_slot_mismatch(tmp_path, family):
    def wrong_kind(training):
        policy = training["replay"]
        if family == "feedforward":
            training["update"]["sequence_length"] = 2
            policy.update(
                type="sequential_uniform",
                sequence_mode="fixed_full",
                retention_mode="whole_episode",
                sequence_objective="window_mean",
            )
        else:
            training["update"]["sequence_length"] = None
            for field in ("sequence_mode", "retention_mode", "sequence_objective"):
                policy.pop(field)
            policy["type"] = "uniform"

    pack = _pack(tmp_path / "pack", family, training=wrong_kind)
    with pytest.raises(CompilationError, match="REPLAY_KIND_INCOMPATIBLE") as refusal:
        _compile(pack)
    assert re.search(r"replay.type .*learner.yaml:\d+", str(refusal.value))
    assert re.search(r"memory.type .*brain.yaml:\d+", str(refusal.value))
