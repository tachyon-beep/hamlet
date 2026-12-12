"""Authored lifecycle assertions execute the actual compiler, brain and population."""

import torch

from tests.test_townlet.regressions.fixtures.episode_lanes import (
    UNEQUAL_ENDINGS,
    build_authored_parent,
    controlled_action_schedule,
    copy_authored_config,
    observe_environment_steps,
)


def _population(tmp_path):
    config = copy_authored_config(tmp_path / "pack", lifespan=10, num_agents=2)
    parent = build_authored_parent(config, ("lane-A", "lane-B"))
    parent.enter()
    return parent.population


def test_authored_pack_compiles(tmp_path) -> None:
    population = _population(tmp_path)
    env = population.env
    assert env.universe.get_level(env.level_name).brain.encoder.type == "flat_mlp"
    assert population.brain_config.encoder.hidden == [256, 128]
    assert env.vfs_registry.agent_state()[:, env.vfs_registry.agent_state_columns["energy"]].tolist() == [1.0, 1.0]
    forwards = []

    def observe_forward(_module, _args, output):
        entry_eligible = (~env.dones & ~population.episode_completed).clone()
        forwards.append((output.detach().clone(), entry_eligible))

    hook = population.q_network.register_forward_hook(observe_forward)
    try:
        with controlled_action_schedule(population.exploration, env, UNEQUAL_ENDINGS) as selection, observe_environment_steps(env) as ticks:
            for _ in UNEQUAL_ENDINGS:
                population.step_population(env)
    finally:
        hook.remove()
    assert len(forwards) == len(selection.q_values) == 5
    for (output, entry_eligible), q_values, tick in zip(forwards, selection.q_values, ticks, strict=True):
        assert output.shape == (env.num_agents, env.action_dim)
        assert torch.isfinite(output).all()  # Full forwards retain the inactive lane's Q rows too.
        assert torch.equal(entry_eligible, tick.active_before)
        assert torch.equal(output[entry_eligible], q_values)
    assert torch.stack([item.active_before for item in ticks]).sum(dim=0).tolist() == [2, 5]
    assert torch.stack([item.new_done for item in ticks]).sum(dim=0).tolist() == [1, 1]
    assert ticks[1].new_done.tolist() == [True, False]
    assert ticks[4].new_done.tolist() == [False, True]
    assert env.global_tick == 5


def test_authored_population_survival_reports_the_seven_actual_transitions(tmp_path) -> None:
    population = _population(tmp_path)
    env = population.env
    with controlled_action_schedule(population.exploration, env, UNEQUAL_ENDINGS), observe_environment_steps(env) as ticks:
        for _ in UNEQUAL_ENDINGS:
            state = population.step_population(env)
    actual = torch.stack([item.active_before for item in ticks]).sum(dim=0).tolist()
    print(f"authored independent survival={actual}; published survival={state.survival_times.tolist()}")
    assert actual == [2, 5]
    assert state.survival_times.tolist() == actual
    assert sum(actual) == 7
    assert env.global_tick == 5
