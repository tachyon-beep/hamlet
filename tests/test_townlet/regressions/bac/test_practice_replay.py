"""A practice change reaches replay and the learner once, at an accepted batch, and survives a restart.

The changes here come from a compiled plan: the learner practises near for three batches and then moves to far.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import yaml

from tests.test_townlet.helpers.checkpoint_publication import assert_checkpoint_equal
from tests.test_townlet.helpers.command_pack import edit_yaml
from tests.test_townlet.helpers.practice import LEVEL, LEVEL_FILES, copy_counters
from tests.test_townlet.regressions.fixtures.replay_trace import LEARNERS, RECORDING, learner_run, scaled, weights
from townlet.demo.runner import DemoRunner
from townlet.population.vectorized import VectorizedPopulation

CHANGE, STOP, EPISODES = 3, 5, 8

# rule -> which examples far may use, its priority rule, whether the reward scale continues
RULES = {
    "active_only_restarting": ("collected_stage == active_stage", "1.0", "false"),
    "active_only_keeping": ("collected_stage == active_stage", "priority", "true"),
    "everything_keeping": ("true", "priority", "true"),
    "nothing_after_the_change": ("active_stage == 0", "priority", "true"),
}
RESUMED = [rule for rule in RULES if rule != "nothing_after_the_change"]
ELIGIBLE = {"active_only_restarting": (False, True), "active_only_keeping": (False, True), "everything_keeping": None}


BAC_PACKS = Path(__file__).resolve().parents[4] / "configs" / "test" / "bac_remediation"


def load_yaml(path):
    return yaml.safe_load(path.read_text())


def keep_priorities(priority, stage, maximum):
    return priority


def practice_pack(root, name, rule, *, episodes=EPISODES):
    """Two worlds that practise the two counters, with small batches and the replay type ``name``."""
    pack = root / "pack"
    if pack.exists():
        return pack
    copy_counters(root)
    family, prioritized = LEARNERS[name]
    eligible, priority, keep = RULES[rule]
    replay = {"type": name, "capacity": 48, "batch_size": 2, "min_size": 4}
    if family == "recurrent":
        objective = "anchor_transition"
        if prioritized:
            objective = {"type": objective}
        replay |= {"sequence_mode": "adaptive_prefix", "retention_mode": "transition_tail", "sequence_objective": objective}
    if prioritized:
        sampling = "independent_with_replacement" if family == "recurrent" else "successive_without_replacement"
        replay |= {"priority_alpha": 0.6, "priority_beta": 0.4, "priority_beta_annealing": True, "sampling_mode": sampling}

    # Keep the token encoder, memory and curiosity that the other learner regressions use.
    source = load_yaml(BAC_PACKS / family / "brain.yaml")["brain"]
    curiosity = load_yaml(BAC_PACKS / family / "levels" / "L0_0_minimal" / "learner.yaml")["learner"]["intrinsic"]
    curiosity["weight"] = "1.0"
    parts = {part: source[part] for part in ("encoder", "memory", "head")}
    edit_yaml(pack / "brain.yaml", lambda doc: doc["brain"].update(parts))

    def change(file, edit):
        edit_yaml(pack / LEVEL_FILES / f"{file}.yaml", lambda doc: edit(doc[file]))

    def learn(learner):
        scaled(learner)
        learner["intrinsic"] = curiosity
        learner["replay"] = replay
        learner["update"]["sequence_length"] = 3 if family == "recurrent" else None

    def plan(practice):
        practice["transitions"] = [{"from": "near", "to": "far", "order": 1, "when": f"batches_at_stage >= {CHANGE}"}]
        practice["replay"] = {"eligible": eligible, "priority": priority if prioritized else None, "keep_reward_scale": keep}

    change("learner", learn)
    change("practice", plan)
    change("run", lambda run: run["identity"].update(worlds=2, episodes=episodes))
    change("level", lambda level: level["episode"].update(time_limit=5))
    return pack


def launch(pack, work, *, stop_at=None, after=None):
    """Run the real runner, optionally shutting it down once ``stop_at`` batches are complete."""
    work.mkdir(parents=True, exist_ok=True)
    complete = DemoRunner._complete_training_episode

    def stop(runner):
        complete(runner)
        if runner.population.clock_ledger.completed_batch_episodes == stop_at:
            runner.should_shutdown = True

    with (
        patch.object(DemoRunner, "_complete_training_episode", stop),
        DemoRunner(pack, work / "demo.db", work / "ckpt", level_name=LEVEL) as runner,
    ):
        runner.run()
        if after is not None:
            after(runner.population)
    return runner


def practised(root, name, rule, *, work, stop_at=None):
    """Return the runner, every update it made, and the learner just after each change its plan made."""
    update, apply = VectorizedPopulation._update, VectorizedPopulation.apply_practice_change
    updates, applied = [], []

    def observed(population, batch):
        update(population, batch)
        record = {"units": batch.unit_ids.tolist(), "rewards": batch.rewards.tolist(), "td_error": population.last_td_error}
        updates.append((population.training_step_counter, population.practice_stage, record))

    def changed(population, **given):
        apply(population, **given)
        assert population.clock_ledger.completed_batch_episodes == CHANGE
        assert given["active_stage"] == population.practice_stage == 1
        assert given["eligible"] == population.replay_buffer.eligible_stages == ELIGIBLE[rule]
        applied.append((population.training_step_counter, population._learner.reward_scale))

    with (
        patch.object(VectorizedPopulation, "_update", observed),
        patch.object(VectorizedPopulation, "apply_practice_change", changed),
    ):
        runner = launch(practice_pack(root, name, rule), root / work, stop_at=stop_at)
    return runner, updates, applied


@pytest.mark.parametrize("name", LEARNERS)
def test_learning_without_practice_matches_the_run_before_stages(name, tmp_path):
    expected = json.loads(RECORDING.read_text())["learners"][name]
    updates, runner = learner_run(name, tmp_path)
    assert [item["units"] for item in updates] == [item["units"] for item in expected["updates"]]
    assert [item["td_error"] for item in updates] == pytest.approx([item["td_error"] for item in expected["updates"]], rel=1e-4)
    assert list(weights(runner)) == pytest.approx(expected["weights"], rel=1e-4)
    assert runner.population.practice_stage == 0
    assert runner.population.replay_buffer.eligible_stages is None


@pytest.mark.parametrize("rule", RESUMED)
@pytest.mark.parametrize("name", LEARNERS)
def test_resume_at_the_higher_stage_continues_exactly(name, rule, tmp_path):
    whole, updates, once = practised(tmp_path, name, rule, work="whole")
    cut, earlier, before = practised(tmp_path, name, rule, work="split", stop_at=STOP)
    resumed, later, again = practised(tmp_path, name, rule, work="split")
    assert resumed.population is not whole.population
    assert cut.population.clock_ledger.completed_batch_episodes == STOP
    assert (len(once), len(before), len(again)) == (1, 1, 0)  # The restart does not repeat the change.
    assert resumed.population.practice_stage == 1 and resumed.population.replay_buffer.eligible_stages == ELIGIBLE[rule]
    assert {stage for _, stage, _ in updates} == {0, 1} and {stage for _, stage, _ in later} == {1}
    assert len(later) > 5 and earlier + later == updates
    left, right = (run._last_native_checkpoint["population_state"] for run in (whole, resumed))
    for field in ("q_network", "target_network", "optimizer", "replay_buffer", "reward_transform", "exploration_state"):
        assert_checkpoint_equal(right[field], left[field], field)


@pytest.mark.parametrize("keep", [True, False])
def test_reward_scale_continues_or_restarts_at_the_change(keep, tmp_path):
    rule = "active_only_keeping" if keep else "active_only_restarting"
    runner, _, applied = practised(tmp_path, "uniform", rule, work="run")
    ((updates, at_change),) = applied
    final, total = runner.population._learner.reward_scale, runner.population.training_step_counter
    assert 0 < updates < total
    origin = 0 if keep else updates
    assert at_change.origin_updates == final.origin_updates == origin
    assert at_change.count == (updates - origin) * 2 and final.count == (total - origin) * 2
    if not keep:
        assert at_change.sum_squares == 0.0


def at_the_change(root, name, rule, check, *, after=None):
    """Hand ``check`` the live population and the change its plan is making, in place of making it."""
    apply, seen = VectorizedPopulation.apply_practice_change, []

    def interposed(population, **given):
        assert population.clock_ledger.completed_batch_episodes == CHANGE
        seen.append(check(population, lambda **arguments: apply(population, **arguments), given))

    with patch.object(VectorizedPopulation, "apply_practice_change", interposed):
        launch(practice_pack(root, name, rule), root / "work", after=after)
    assert len(seen) == 1


def snapshot(population):
    return (
        population.replay_buffer.serialize(),
        population.replay_buffer.eligible_stages,
        population.practice_stage,
        population._learner.reward_scale,
        population._checkpoint_revision,
    )


@pytest.mark.parametrize("name", LEARNERS)
def test_refused_change_leaves_the_learner_unchanged(name, tmp_path):
    prioritized = LEARNERS[name][1]
    faults = [
        ({"active_stage": 0, "eligible": None}, "already active"),
        ({"active_stage": 2}, "outside the 2 stage"),
        ({"active_stage": True}, "active_stage"),
        ({"eligible": (True,), "active_stage": 1}, "outside the 1 stage"),
        ({"keep_reward_scale": None}, "keep_reward_scale"),
        ({"keep_reward_scale": 1}, "must be a bool"),
        ({"priority_rule": None if prioritized else keep_priorities}, "priority rule exactly when"),
    ]
    if prioritized:
        faults.append(({"priority_rule": lambda p, s, m: p * float("nan")}, "finite positive"))

    def check(population, apply, given):
        assert given["active_stage"] == 1 and given["eligible"] == (False, True) and given["keep_reward_scale"] is False
        assert (given["priority_rule"] is not None) == prioritized
        before = snapshot(population)
        for fault, message in faults:
            with pytest.raises(ValueError, match=message):
                apply(**(given | fault))
            assert_checkpoint_equal(snapshot(population), before, "population")
        apply(**given)
        assert population.practice_stage == 1 and population.replay_buffer.eligible_stages == (False, True)
        assert population._checkpoint_revision > before[-1]

    at_the_change(tmp_path, name, "active_only_restarting", check)


def test_change_waits_for_the_batch_to_end(tmp_path):
    pack = practice_pack(tmp_path, "sequential_uniform", "active_only_keeping", episodes=2)
    original, refused = VectorizedPopulation.step_population, []

    def stepped(population, envs):
        state = original(population, envs)
        if not refused and not bool(population.episode_completed.any()):
            for call in (
                lambda: population.apply_practice_change(
                    active_stage=1, eligible=(False, True), priority_rule=None, keep_reward_scale=True
                ),
                lambda: population.restore_practice(active_stage=1, eligible=None),
            ):
                with pytest.raises(RuntimeError, match="between batches"):
                    call()
                refused.append(population.practice_stage)
        return state

    with patch.object(VectorizedPopulation, "step_population", stepped):
        launch(pack, tmp_path / "work")
    assert refused == [0, 0]


@pytest.mark.parametrize("name", LEARNERS)
def test_no_eligible_example_pauses_learning_and_names_the_rule(name, tmp_path):
    frozen = {}

    def check(population, apply, given):
        assert given["eligible"] == (False, False)
        apply(**given)
        frozen.update(updates=population.training_step_counter, scale=population._learner.reward_scale)
        frozen["weights"] = {key: value.clone() for key, value in population.q_network.state_dict().items()}

    def after(population):
        assert population.training_step_counter == frozen["updates"] > 0
        assert population._learner.reward_scale == frozen["scale"]
        assert_checkpoint_equal(dict(population.q_network.state_dict()), frozen["weights"], "weights")
        message = population.zero_update_diagnosis()
        assert "no_eligible_examples" in message and "eligible=0" in message and "eligibility rule excludes" in message
        assert "Lower learner.replay" not in message

    at_the_change(tmp_path, name, "nothing_after_the_change", check, after=after)
    assert len(frozen) == 3


@pytest.mark.parametrize("name", LEARNERS)
def test_rows_take_the_stage_active_when_they_were_collected(name, tmp_path):
    runner, _, _ = practised(tmp_path, name, "everything_keeping", work="run", stop_at=STOP)
    state = runner._last_native_checkpoint["population_state"]["replay_buffer"]
    if name.startswith("sequential"):
        found = [episode["collected_stage"] for episode in state["episodes"]]
    else:
        oldest = (state["position"] - len(state["collected_stage"])) % state["capacity"]
        found = torch.roll(state["collected_stage"], -oldest).tolist()
    assert found == sorted(found) and set(found) == {0, 1}
