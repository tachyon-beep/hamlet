"""A practice change reaches replay and the learner once, at an accepted batch, and survives a restart."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest
import torch

from tests.test_townlet.helpers.checkpoint_publication import assert_checkpoint_equal
from tests.test_townlet.regressions.bac.test_learning_path import _pack, _run, _runner
from tests.test_townlet.regressions.fixtures.replay_trace import LEARNERS, RECORDING, learner_run, scaled, weights
from townlet.demo.runner import DemoRunner
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.population.vectorized import VectorizedPopulation

CHANGE, STOP, EPISODES = 3, 5, 8


def keep_priorities(priority, stage, maximum):
    return priority


def reset_priorities(priority, stage, maximum):
    return torch.ones_like(priority)


# rule -> eligibility after the change, priority rule, whether the reward scale continues
RULES = {
    "active_only_restarting": ((False, True), reset_priorities, False),
    "active_only_keeping": ((False, True), keep_priorities, True),
    "everything_keeping": (None, keep_priorities, True),
}


def change(name, rule):
    eligible, priority, keep = RULES[rule]
    if not LEARNERS[name][1]:
        priority = None
    return dict(active_stage=1, eligible=eligible, priority_rule=priority, keep_reward_scale=keep)


def practised(root, name, rule, *, work, stop_at=None, training=scaled, applied=None):
    """Run the real runner, applying the change where an accepted batch is complete and not yet captured."""
    family, prioritized = LEARNERS[name]
    pack = root / "pack"
    if not pack.exists():
        _pack(pack, family, training=training, worlds=2, episodes=EPISODES, capacity=48, prioritized=prioritized)
    release, load, update = VectorizedHamletEnv.install_boundary_release, DemoRunner.load_checkpoint, VectorizedPopulation._update
    updates, held = [], {}

    def accept(env, *args):
        release(env, *args)
        population = held["population"]
        if population.clock_ledger.completed_batch_episodes == CHANGE:
            population.apply_practice_change(**change(name, rule))
            if applied is not None:
                applied.append((population.training_step_counter, population._learner.reward_scale))

    def restore(runner):
        episode = load(runner)
        held["population"] = runner.population
        if episode is not None and episode >= CHANGE:
            runner.population.restore_practice(active_stage=1, eligible=RULES[rule][0])
        return episode

    def observed(population, batch):
        update(population, batch)
        record = {"units": batch.unit_ids.tolist(), "rewards": batch.rewards.tolist(), "td_error": population.last_td_error}
        updates.append((population.training_step_counter, population.practice_stage, record))

    with (
        patch.object(VectorizedHamletEnv, "install_boundary_release", accept),
        patch.object(DemoRunner, "load_checkpoint", restore),
        patch.object(VectorizedPopulation, "_update", observed),
    ):
        runner = _run(pack, root / work, stop_at=stop_at)
    return runner, updates


@pytest.mark.parametrize("name", LEARNERS)
def test_learning_without_practice_matches_the_run_before_stages(name, tmp_path):
    expected = json.loads(RECORDING.read_text())["learners"][name]
    updates, runner = learner_run(name, tmp_path)
    assert [item["units"] for item in updates] == [item["units"] for item in expected["updates"]]
    assert [item["td_error"] for item in updates] == pytest.approx([item["td_error"] for item in expected["updates"]], rel=1e-4)
    assert list(weights(runner)) == pytest.approx(expected["weights"], rel=1e-4)
    assert runner.population.practice_stage == 0
    assert runner.population.replay_buffer.eligible_stages is None


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("name", LEARNERS)
def test_resume_at_the_higher_stage_continues_exactly(name, rule, tmp_path):
    whole, updates = practised(tmp_path, name, rule, work="whole")
    practised(tmp_path, name, rule, work="split", stop_at=STOP)
    resumed, later = practised(tmp_path, name, rule, work="split")
    assert resumed.population is not whole.population
    assert {stage for _, stage, _ in updates} == {0, 1} and {stage for _, stage, _ in later} == {1}
    assert len(later) > 5 and later == updates[-len(later) :]
    left, right = (run._last_native_checkpoint["population_state"] for run in (whole, resumed))
    for field in ("q_network", "target_network", "optimizer", "replay_buffer", "reward_transform"):
        assert_checkpoint_equal(right[field], left[field], field)


@pytest.mark.parametrize("keep", [True, False])
def test_reward_scale_continues_or_restarts_at_the_change(keep, tmp_path):
    rule, applied = ("active_only_keeping" if keep else "active_only_restarting"), []
    runner, _ = practised(tmp_path, "uniform", rule, work="run", applied=applied)
    ((updates, at_change),) = applied
    final, total = runner.population._learner.reward_scale, runner.population.training_step_counter
    assert 0 < updates < total
    origin = 0 if keep else updates
    assert at_change.origin_updates == final.origin_updates == origin
    assert at_change.count == (updates - origin) * 2 and final.count == (total - origin) * 2
    if not keep:
        assert at_change.sum_squares == 0.0


@pytest.fixture(params=LEARNERS)
def boundary(request, tmp_path):
    """The live population of a real run, inspected where practice may change."""
    family, prioritized = LEARNERS[request.param]
    pack = _pack(tmp_path / "pack", family, training=scaled, worlds=2, episodes=EPISODES, capacity=48, prioritized=prioritized)

    def visit(check, *, at=CHANGE, after=None):
        release, load, seen, held = VectorizedHamletEnv.install_boundary_release, DemoRunner.load_checkpoint, [], {}

        def accept(env, *args):
            release(env, *args)
            if held["population"].clock_ledger.completed_batch_episodes == at:
                check(held["population"])
                seen.append(True)

        def loaded(runner):
            held["population"] = runner.population
            return load(runner)

        (tmp_path / "work").mkdir()
        with (
            patch.object(VectorizedHamletEnv, "install_boundary_release", accept),
            patch.object(DemoRunner, "load_checkpoint", loaded),
            _runner(pack, tmp_path / "work") as runner,
        ):
            runner.run()
            assert seen == [True]
            if after is not None:
                after(runner.population)

    return request.param, visit


def snapshot(population):
    return (
        population.replay_buffer.serialize(),
        population.replay_buffer.eligible_stages,
        population.practice_stage,
        population._learner.reward_scale,
        population._checkpoint_revision,
    )


def test_refused_change_leaves_the_learner_unchanged(boundary):
    name, visit = boundary
    good = change(name, "active_only_restarting")
    faults = [
        ({"active_stage": 0, "eligible": None}, "already active"),
        ({"active_stage": 2}, "outside the 2 stage"),
        ({"active_stage": True}, "active_stage"),
        ({"eligible": (True,), "active_stage": 1}, "outside the 1 stage"),
        ({"keep_reward_scale": None}, "keep_reward_scale"),
        ({"keep_reward_scale": 1}, "must be a bool"),
        ({"priority_rule": None if good["priority_rule"] else keep_priorities}, "priority rule exactly when"),
    ]
    if good["priority_rule"]:
        faults.append(({"priority_rule": lambda p, s, m: p * float("nan")}, "finite positive"))

    def check(population):
        before = snapshot(population)
        for fault, message in faults:
            with pytest.raises(ValueError, match=message):
                population.apply_practice_change(**(good | fault))
            assert_checkpoint_equal(snapshot(population), before, "population")
        population.apply_practice_change(**good)
        assert population.practice_stage == 1 and population.replay_buffer.eligible_stages == (False, True)
        assert population._checkpoint_revision > before[-1]

    visit(check)


def test_change_waits_for_the_batch_to_end(tmp_path):
    pack = _pack(tmp_path / "pack", "recurrent", training=scaled, worlds=2, episodes=2, capacity=48)
    original, refused = VectorizedPopulation.step_population, []

    def stepped(population, envs):
        state = original(population, envs)
        if not refused and not bool(population.episode_completed.any()):
            for call in (
                lambda: population.apply_practice_change(**change("sequential_uniform", "active_only_keeping")),
                lambda: population.restore_practice(active_stage=1, eligible=None),
            ):
                with pytest.raises(RuntimeError, match="between batches"):
                    call()
                refused.append(population.practice_stage)
        return state

    with patch.object(VectorizedPopulation, "step_population", stepped):
        _run(pack, tmp_path / "work")
    assert refused == [0, 0]


def test_no_eligible_example_pauses_learning_and_names_the_rule(boundary):
    name, visit = boundary
    frozen = {}

    def check(population):
        arguments = change(name, "active_only_keeping") | {"eligible": (False, False, True)}
        population.apply_practice_change(**arguments)
        frozen.update(updates=population.training_step_counter, scale=population._learner.reward_scale)
        frozen["weights"] = {key: value.clone() for key, value in population.q_network.state_dict().items()}

    def after(population):
        assert population.training_step_counter == frozen["updates"] > 0
        assert population._learner.reward_scale == frozen["scale"]
        assert_checkpoint_equal(dict(population.q_network.state_dict()), frozen["weights"], "weights")
        message = population.zero_update_diagnosis()
        assert "no_eligible_examples" in message and "eligible=0" in message and "eligibility rule excludes" in message
        assert "Lower learner.replay" not in message

    visit(check, after=after)


@pytest.mark.parametrize("name", LEARNERS)
def test_rows_take_the_stage_active_when_they_were_collected(name, tmp_path):
    runner, _ = practised(tmp_path, name, "everything_keeping", work="run", stop_at=STOP)
    state = runner._last_native_checkpoint["population_state"]["replay_buffer"]
    if name.startswith("sequential"):
        found = [episode["collected_stage"] for episode in state["episodes"]]
    else:
        oldest = (state["position"] - len(state["collected_stage"])) % state["capacity"]
        found = torch.roll(state["collected_stage"], -oldest).tolist()
    assert found == sorted(found) and set(found) == {0, 1}
