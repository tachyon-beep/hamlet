"""hamlet-d76684f549: a global effect spawned in episode N must not tick in episode N+1.

Recipe from ``review-2026-10-24/effects/repro_d766.py``: on ``trial002_money_log_gdp`` the WORK
interaction spawns the global ``business_cycle`` effect, whose ``on_tick`` rewrites
``money``. Before ``EffectManager.reset()`` existed the instance survived ``env.reset()``
with its counters intact and pushed money from 1000 to ~2258 on the first WAIT of the next
episode.
"""

from __future__ import annotations

from pathlib import Path

import torch

from tests.test_townlet.regressions.fixtures.episode_lanes import start_pack_parent, step_named_actions, walk_training_lanes

PACK = Path(__file__).resolve().parents[4] / "configs" / "trial002_money_log_gdp"
LEVEL = "L0_simple"
WORLDS = ("worker", "observer")


def _work(parent):
    env = parent.env
    targets = env.positions.clone()
    targets[0] = env.affordance_layout["WORK"].reshape(-1, 2)[0]

    walk_training_lanes(parent, targets)
    step_named_actions(parent, ("INTERACT", "WAIT"))


def test_global_effect_does_not_survive_reset(tmp_path) -> None:
    parent = start_pack_parent(PACK, tmp_path / "pack", LEVEL, WORLDS)
    env = parent.env
    manager = env.effect_manager
    money = env.vfs_registry.agent_state_columns["money"]

    initial_money = env.vfs_registry.agent_state()[:, money].clone()
    _work(parent)
    live = manager.get_all_active_effects()
    # Control: the episode-N path really spawned and ticked the global effect.
    assert [(e.effect_id, e.scope.value, e.elapsed_ticks) for e in live] == [("business_cycle", "global", 1)]
    assert not torch.equal(env.vfs_registry.agent_state()[:, money], initial_money)

    parent.complete()
    parent.enter(batch=1)
    assert manager.get_all_active_effects() == []
    torch.testing.assert_close(env.vfs_registry.agent_state()[:, money], initial_money)

    step_named_actions(parent, ("WAIT", "WAIT"))
    assert manager.get_all_active_effects() == []
    torch.testing.assert_close(env.vfs_registry.agent_state()[:, money], initial_money)
    assert initial_money.tolist() == [1000.0, 1000.0]


def test_respawn_in_new_episode_starts_fresh(tmp_path) -> None:
    """Re-creation by an in-episode spawn path is legitimate and starts from zero."""
    parent = start_pack_parent(PACK, tmp_path / "pack", LEVEL, WORLDS)
    env = parent.env
    manager = env.effect_manager
    _work(parent)
    for _ in range(3):
        step_named_actions(parent, ("WAIT", "WAIT"))
    (before,) = manager.get_all_active_effects()
    assert before.elapsed_ticks == 4

    parent.complete()
    parent.enter(batch=1)
    _work(parent)

    (after,) = manager.get_all_active_effects()
    assert after is not before
    assert after.instance_id == (manager.world_ids[0], 0)
    assert after.elapsed_ticks == 1
    assert after.duration_remaining == after.duration_total - 1
