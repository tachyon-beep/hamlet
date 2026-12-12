"""Curriculum lane routing through a real parent and compiled ENV."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from tests.test_townlet.regressions.bac.test_curriculum_events import commit, curriculum, outcome
from tests.test_townlet.regressions.bac.test_parent_intrinsic_handoff import IDS
from tests.test_townlet.regressions.bac.test_per_world_dynamics import calibrated as calibrated
from tests.test_townlet.regressions.bac.test_per_world_dynamics import wait
from tests.test_townlet.regressions.fixtures.curiosity import policy
from tests.test_townlet.regressions.fixtures.training_parent import make_configured_parent


def staged_parent(compiled, worlds, *, monkeypatch, retired=()):
    rig = make_configured_parent(
        compiled,
        worlds,
        policy(compiled, "none", "shared"),
        train_frequency=1,
        batch_size=2,
        sequence_length=8,
        max_grad_norm=10.0,
        max_episodes=2,
        horizon=20,
        min_transitions=2,
        level_name="L0_test",
    )
    original, restored = curriculum(lanes=len(worlds)), curriculum(lanes=len(worlds))
    commit(original, *(outcome(lane=i, steps=i + 1) for i in range(len(worlds))))
    restored.load_state(original.checkpoint_state())
    rig.population.curriculum = restored
    reset = rig.population.reset

    def reset_with_retirements(*, reservation, retired_world_ids):
        assert retired_world_ids == ()
        return reset(reservation=reservation, retired_world_ids=retired)

    with monkeypatch.context() as patch:
        patch.setattr(rig.population, "reset", reset_with_retirements)
        rig.enter()
    return rig


def select_wait(monkeypatch, rig):
    action = wait(rig.env)[0]

    def select(values, state, masks, *, draws):
        assert masks[:, action].all()
        return action.expand(len(values)).clone()

    monkeypatch.setattr(rig.runtime, "select_actions", select)


@pytest.mark.parametrize("worlds", [IDS, IDS[::-1]], ids=["forward", "reverse"])
@pytest.mark.parametrize("retired", [(), ("parent-B", "parent-E")], ids=["all", "subset"])
def test_authored_depletion_uses_only_active_population_lanes(calibrated, monkeypatch, worlds, retired):
    physical_retired = tuple(world for world in worlds if world in retired)
    rig = staged_parent(calibrated, worlds, monkeypatch=monkeypatch, retired=physical_retired)
    pop, env = rig.population, rig.env
    select_wait(monkeypatch, rig)
    observed = []
    step = env.step

    def observe(actions, *, vector_step):
        observed.append((env.world_ids, (~env.dones).clone()))
        return step(actions, vector_step=vector_step)

    monkeypatch.setattr(env, "step", observe)
    torch.testing.assert_close(env.vfs_registry.get("energy", reader="engine"), torch.ones(8), rtol=0, atol=0)
    pop.step_population(env)
    active = torch.tensor([world not in retired for world in env.world_ids])
    torch.testing.assert_close(env.vfs_registry.get("energy", reader="engine"), 1 - 0.1 * active, rtol=0, atol=1e-7)
    assert len(observed) == 1
    world_ids, eligible = observed[0]
    assert world_ids == env.world_ids == rig.record.accepted.world_ids == worlds
    assert torch.equal(eligible, active)
    assert pop.clock_ledger.eligible_transitions == int(active.sum())


def test_registry_reports_fixed_stage_on_reset_and_step(calibrated, monkeypatch):
    stages = [0] * len(IDS)
    rig = staged_parent(calibrated, IDS, monkeypatch=monkeypatch)
    select_wait(monkeypatch, rig)
    registry = rig.population.runtime_registry
    assert [rig.population.curriculum.get_stage_info(i)["current_stage"] for i in range(len(IDS))] == stages
    assert registry.get_curriculum_stage_tensor().tolist() == stages
    rig.population.step_population(rig.env)
    assert registry.get_curriculum_stage_tensor().tolist() == stages


def test_population_full_completion_preflight_is_pure(calibrated, monkeypatch):
    rig = staged_parent(calibrated, IDS, monkeypatch=monkeypatch, retired=("parent-H",))
    pop, env = rig.population, rig.env
    select_wait(monkeypatch, rig)
    pop.step_population(env)
    for index in range(len(IDS)):
        pop.flush_episode(index, reason="budget")
    outcomes = pop.completed_outcomes
    assert len(outcomes) == 7

    def reading():
        return (
            pop.clock_ledger,
            pop._checkpoint_revision,
            pop._committed_outcomes.copy(),
            pop._committed_batches.copy(),
            pop.batch_commit_progress,
            rig.runtime.epsilon,
            env.world_phase,
            tuple(pop.current_epsilons.tolist()),
        )

    before = reading()
    pop.validate_episode_outcomes(outcomes)
    pop.validate_episode_outcomes(outcomes)
    with pytest.raises(ValueError, match="full current participant"):
        pop.validate_episode_outcomes(outcomes[:-1])
    with pytest.raises(ValueError, match="full current participant"):
        pop.validate_episode_outcomes((*outcomes[:-1], outcomes[0]))
    with pytest.raises(ValueError, match="was not published"):
        pop.validate_episode_outcomes((*outcomes[:-1], replace(outcomes[-1], world_id="different-world")))
    assert reading() == before
    with monkeypatch.context() as patch:
        patch.setattr(pop, "total_steps", pop.total_steps + 1)
        with pytest.raises(ValueError, match="authoritative current clock"):
            pop.validate_episode_outcomes(outcomes)
        assert reading() == before

    original = rig.runtime.commit_batch_episode

    def after_runtime(**kwargs):
        original(**kwargs)
        raise RuntimeError("before POP acknowledgement")

    with monkeypatch.context() as patch:
        patch.setattr(rig.runtime, "commit_batch_episode", after_runtime)
        with pytest.raises(RuntimeError, match="before POP acknowledgement"):
            pop.commit_episode_outcomes(outcomes)
    pending = reading()
    selected = policy(calibrated, "none", "shared")
    assert pending[0] == before[0].advance(completed_batch_episodes=1)
    assert pending[1] == before[1] + 1
    assert pending[3] == before[3] | {outcomes[0].batch_episode}
    assert pending[4]["status"] == "pending"
    assert pending[5] == max(selected.epsilon_end, before[5] * selected.epsilon_decay)
    assert pending[5] < before[5]
    assert pending[7] == before[7]
    pop.validate_episode_outcomes(outcomes)
    with pytest.raises(RuntimeError, match="Resolve the retained"):
        pop.validate_episode_outcomes(outcomes[:-1])
    assert reading() == pending
    pop.commit_episode_outcomes(outcomes)
    committed = reading()
    assert committed[0] == pending[0]
    assert committed[1] == pending[1]
    assert committed[3] == pending[3]
    assert committed[4]["status"] == "completed"
    assert committed[5] == pending[5]
    pop.validate_episode_outcomes(outcomes)
    pop.commit_episode_outcomes(outcomes)
    assert reading() == committed


def test_runner_completion_advances_lane_clock(tmp_path, monkeypatch):
    from tests.test_townlet.regressions.bac.test_runner_completion_retry import run_ten_step_curriculum

    run_ten_step_curriculum(tmp_path, monkeypatch, episodes=2)
