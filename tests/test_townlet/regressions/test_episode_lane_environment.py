"""Environment eligibility must agree with authored lane endings; the step cap ends nothing."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from tests.test_townlet.helpers.reward_ledger import reconcile
from tests.test_townlet.regressions.fixtures.episode_lanes import (
    UNEQUAL_ENDINGS,
    build_authored_parent,
    controlled_action_schedule,
    copy_authored_config,
    observe_environment_steps,
)
from townlet.exploration.adaptive_intrinsic import AdaptiveIntrinsicExploration


def _parent(config, count):
    return build_authored_parent(config, tuple(f"lane-{index}" for index in range(count)))


def _run(parent, schedule):
    with controlled_action_schedule(parent.runtime, parent.env, schedule), observe_environment_steps(parent.env) as ticks:
        for _ in schedule:
            final = parent.population.step_population(parent.env)
    return ticks, final


def _refuse_empty_tick(parent):
    before = parent.population.clock_ledger
    tick = parent.env.global_tick
    with pytest.raises(RuntimeError, match="episode is complete"):
        parent.population.step_population(parent.env)
    assert parent.population.clock_ledger == before
    assert parent.env.global_tick == tick


@pytest.mark.parametrize("end_ticks", [(2, 5), (5, 2), (2,), (2, 2)])
def test_authored_endings_freeze_counts_and_publish_owned_events(tmp_path: Path, end_ticks: tuple[int, ...]) -> None:
    config = copy_authored_config(tmp_path / "pack", lifespan=20, num_agents=len(end_ticks))
    parent = _parent(config, len(end_ticks))
    env = parent.env
    retained = None
    for episode in range(2):
        parent.enter(episode)
        if retained is not None:
            assert retained["step_counts"].tolist() == list(end_ticks)
            assert retained["newly_terminal"].any()
        assert env.step_counts.tolist() == [0] * len(end_ticks)
        assert env.dones.tolist() == [False] * len(end_ticks)
        assert env.global_tick == 0
        assert env.vfs_registry.agent_state()[:, env.vfs_registry.agent_state_columns["energy"]].tolist() == [1.0] * len(end_ticks)
        schedule = [tuple("END_LANE" if tick == ending else "WAIT" for ending in end_ticks) for tick in range(1, max(end_ticks) + 1)]
        ticks, final = _run(parent, schedule)
        independent_counts = torch.stack([item.active_before for item in ticks]).sum(dim=0).tolist()
        observed_counts = ticks[-1].info["step_counts"].tolist()
        print(f"episode={episode} endings={end_ticks} independent={independent_counts} reported={observed_counts}")
        assert independent_counts == list(end_ticks)
        assert observed_counts == list(end_ticks)
        assert sum(int(item.active_before.sum()) for item in ticks) == sum(end_ticks)
        assert [item.world_tick for item in ticks] == list(range(1, max(end_ticks) + 1))
        assert torch.stack([item.new_done for item in ticks]).sum(dim=0).tolist() == [1] * len(end_ticks)
        for tick, item in enumerate(ticks, start=1):
            for name in ("active_on_entry", "newly_terminal"):
                event = item.info[name]
                assert event.dtype == torch.bool
                assert event.shape == (len(end_ticks),)
                assert event.device == env.device
            assert torch.equal(item.info["active_on_entry"], item.active_before)
            assert torch.equal(item.info["newly_terminal"], item.new_done)
            assert item.info["step_counts"].tolist() == [min(tick, ending) for ending in end_ticks]
        _refuse_empty_tick(parent)
        # Hold the original ENV reading, independently of the observer's tensor copies.
        retained = final.info
        parent.complete()


def test_death_on_the_cap_tick_is_authored_and_dead_rows_receive_nothing(tmp_path: Path) -> None:
    config = copy_authored_config(tmp_path / "pack", lifespan=5, num_agents=2)
    parent = _parent(config, 2)
    parent.enter()
    ticks, _ = _run(parent, UNEQUAL_ENDINGS)
    assert ticks[4].rewards.tolist() == [0.0, 0.0]
    _refuse_empty_tick(parent)
    assert ticks[-1].info["step_counts"].tolist() == [2, 5]


def test_passive_endings_freeze_the_early_lane_and_reconcile_delivered_rewards(tmp_path: Path) -> None:
    config = copy_authored_config(tmp_path / "pack", lifespan=5, num_agents=2)
    parent = _parent(config, 2)
    env = parent.env
    evaluate_profiles = env._evaluate_vfs_profiles

    def set_starting_energy() -> None:
        env.vfs_registry.agent_state()[:, env.vfs_registry.agent_state_columns["energy"]] = env.vfs_registry.agent_state().new_tensor(
            [0.015, 0.045]
        )
        evaluate_profiles()

    with patch.object(env, "_evaluate_vfs_profiles", side_effect=set_starting_energy):
        parent.enter()
    ticks, _ = _run(parent, (("WAIT", "WAIT"),) * 5)
    assert [item.dones.tolist() for item in ticks] == [[False, False]] + [[True, False]] * 3 + [[True, True]]
    assert [item.info["step_counts"].tolist() for item in ticks] == [[1, 1], [2, 2], [2, 3], [2, 4], [2, 5]]
    assert [item.new_done.tolist() for item in ticks] == [[False, False], [True, False]] + [[False, False]] * 2 + [[False, True]]
    for item in ticks:
        components = [item.info["reward_components"][key] for key in ("extrinsic", "intrinsic", "shaping", "composition")]
        assert all(component.shape == (2,) and component.dtype == torch.float64 for component in components)
        for delivered, *ledger in zip(item.rewards.tolist(), *(component.tolist() for component in components), strict=True):
            reconcile(delivered, *ledger)
    _refuse_empty_tick(parent)


def test_the_cap_tick_pays_the_declared_drive_and_leaves_the_world_live(tmp_path: Path) -> None:
    config = copy_authored_config(tmp_path / "pack", lifespan=5, num_agents=2)
    parent = _parent(config, 2)
    parent.enter()
    env = parent.env
    dac_returns = []
    runtime = env._reward_calculator._runtime
    apply = runtime.apply

    def record_dac(context, **kwargs):
        result = apply(context, **kwargs)
        dac_returns.append(result.delivered.clone())
        return result

    with patch.object(runtime, "apply", side_effect=record_dac):
        ticks, _ = _run(parent, (("WAIT", "WAIT"),) * 5)
    capped = ticks[4]
    components = capped.info["reward_components"]
    assert torch.allclose(capped.rewards.double(), sum(components[key] for key in ("extrinsic", "intrinsic", "shaping", "composition")))
    # The engine adds nothing to the declared drive, and the cap is the caller's to enforce.
    assert torch.equal(capped.rewards, dac_returns[4])
    assert (dac_returns[4] > 0.0).all()
    assert capped.info["newly_terminal"].tolist() == [False, False]
    assert env.dones.tolist() == [False, False]
    assert capped.info["successor_action_masks"].any(dim=1).all()
    assert len(dac_returns) == 5
    assert capped.info["step_counts"].tolist() == [5, 5]


def test_intrinsic_normalization_ingests_only_identifiable_eligible_successors(tmp_path: Path) -> None:
    config = copy_authored_config(tmp_path / "pack", lifespan=5, num_agents=2)
    parent = _parent(config, 2)
    parent.enter()
    env = parent.env
    entry_masks, received, expected = [], [], []
    original = AdaptiveIntrinsicExploration.compute_intrinsic_rewards

    def record(backend, observations, update_stats):
        assert update_stats is True
        received.append(observations.clone())
        expected.append(env._get_observations()[entry_masks[-1]].clone())
        return original(backend, observations, update_stats=update_stats)

    with (
        patch.object(AdaptiveIntrinsicExploration, "compute_intrinsic_rewards", new=record),
        observe_environment_steps(env) as ticks,
        controlled_action_schedule(parent.runtime, env, UNEQUAL_ENDINGS),
    ):
        for _ in UNEQUAL_ENDINGS:
            entry_masks.append(~env.dones.clone())
            parent.population.step_population(env)
    assert [rows.shape[0] for rows in received] == [2, 2, 1, 1, 1]
    assert sum(rows.shape[0] for rows in received) == 7
    for actual, successor in zip(received, expected, strict=True):
        assert torch.equal(actual, successor)
    # The newly ending successor is still admitted; later sticky-done rows are zero.
    assert ticks[1].info["reward_components"]["intrinsic_raw"][0] > 0.0
    assert ticks[4].info["reward_components"]["intrinsic_raw"][1] > 0.0
    for item in ticks:
        excluded = ~item.active_before
        assert torch.equal(item.rewards[excluded], torch.zeros_like(item.rewards[excluded]))
        assert torch.equal(item.info["intrinsic_weight"][excluded], torch.zeros_like(item.info["intrinsic_weight"][excluded]))
        for component in item.info["reward_components"].values():
            assert torch.equal(component[excluded], torch.zeros_like(component[excluded]))
    _refuse_empty_tick(parent)
    assert ticks[-1].info["step_counts"].tolist() == [2, 5]


def test_reward_forwarder_requires_explicit_entry_eligibility(tmp_path: Path) -> None:
    config = copy_authored_config(tmp_path / "pack", lifespan=5, num_agents=1)
    parent = _parent(config, 1)
    parent.enter()
    env = parent.env
    with pytest.raises(TypeError, match="active_on_entry"):
        env._calculate_shaped_rewards()
