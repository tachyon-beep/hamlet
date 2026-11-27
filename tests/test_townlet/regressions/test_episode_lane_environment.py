"""Environment eligibility and retirement must agree with authored lane endings."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch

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
        assert env.meters[:, env.meter_name_to_index["energy"]].tolist() == [1.0] * len(end_ticks)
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
            for name in ("active_on_entry", "newly_terminal", "newly_retired"):
                event = item.info[name]
                assert event.dtype == torch.bool
                assert event.shape == (len(end_ticks),)
                assert event.device == env.device
            assert torch.equal(item.info["active_on_entry"], item.active_before)
            assert torch.equal(item.info["newly_terminal"], item.new_done)
            assert not item.info["newly_retired"].any()
            assert item.info["step_counts"].tolist() == [min(tick, ending) for ending in end_ticks]
        _refuse_empty_tick(parent)
        # Hold the original ENV reading, independently of the observer's tensor copies.
        retained = final.info
        parent.complete()


def test_death_wins_lifespan_coincidence_and_sticky_dead_rows_receive_no_bonus(tmp_path: Path) -> None:
    config = copy_authored_config(tmp_path / "pack", lifespan=5, num_agents=2)
    parent = _parent(config, 2)
    parent.enter()
    ticks, _ = _run(parent, UNEQUAL_ENDINGS)
    assert ticks[4].rewards.tolist() == [0.0, 0.0]
    _refuse_empty_tick(parent)
    assert all(not item.info["newly_retired"].any() for item in ticks)
    assert ticks[-1].info["step_counts"].tolist() == [2, 5]


def test_healthy_retirement_preserves_live_reward_and_components_once(tmp_path: Path) -> None:
    config = copy_authored_config(tmp_path / "pack", lifespan=5, num_agents=2)
    parent = _parent(config, 2)
    parent.enter()
    env = parent.env
    dac_returns = []
    calculate_rewards = env.dac_engine.calculate_rewards

    def record_dac(**kwargs):
        result = calculate_rewards(**kwargs)
        dac_returns.append(result[0].clone())
        return result

    with patch.object(env.dac_engine, "calculate_rewards", side_effect=record_dac):
        ticks, _ = _run(parent, (("WAIT", "WAIT"),) * 5)
    retirement = ticks[4]
    components = retirement.info["reward_components"]
    assert torch.allclose(retirement.rewards, components["extrinsic"] + components["intrinsic"] + components["shaping"])
    assert torch.allclose(retirement.rewards, dac_returns[4] + 1.0)
    assert (dac_returns[4] > 0.0).all()
    assert (retirement.rewards > 1.0).all()
    assert retirement.info["newly_retired"].tolist() == [True, True]
    assert retirement.info["newly_terminal"].tolist() == [True, True]
    _refuse_empty_tick(parent)
    assert len(dac_returns) == 5
    assert retirement.info["step_counts"].tolist() == [5, 5]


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
