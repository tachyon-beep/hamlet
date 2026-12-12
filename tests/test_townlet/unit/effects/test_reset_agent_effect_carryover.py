"""hamlet-d76684f549, agent scope: an agent effect must not survive ``env.reset()``.

Recipe from ``review-2026-10-24/effects/repro_d766_agent.py``: spawn ``energy_regen`` on
agent 1 of ``configs/test/effects_smoke``, step once, reset. Before ``EffectManager.reset()``
existed the instance stayed in the agent store with ``elapsed_ticks=1`` and kept regenerating
agent 1's energy in the next episode, so the two agents' energy deltas diverged.
"""

from __future__ import annotations

from pathlib import Path

import torch

from tests.test_townlet.regressions.fixtures.episode_lanes import start_pack_parent, step_named_actions

PACK = Path(__file__).resolve().parents[4] / "configs" / "test" / "effects_smoke"
LEVEL = "L0_effects"


def test_agent_effect_does_not_survive_reset(tmp_path, monkeypatch) -> None:
    parent = start_pack_parent(PACK, tmp_path / "pack", LEVEL, ("effect-0", "effect-1"))
    env = parent.env
    manager = env.effect_manager
    assert manager is not None
    energy = env.vfs_registry.agent_state_columns["energy"]
    tick = manager.tick

    def spawn_and_tick(**kwargs):
        manager.spawn_effect(
            "energy_regen",
            target_entity_id=1,
            intensity=1.0,
            current_step=env.global_tick,
            vfs_registry=env.vfs_registry,
        )
        return tick(**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(manager, "tick", spawn_and_tick)
        step_named_actions(parent, ("WAIT", "WAIT"))
    # Control: the agent store really holds a ticked instance on agent 1.
    assert [(e.effect_id, e.target_entity_id, e.elapsed_ticks) for e in manager.get_all_active_effects()] == [("energy_regen", 1, 1)]

    parent.complete()
    parent.enter(batch=1)
    assert manager.agent_effects == {}
    assert manager.get_all_active_effects() == []

    before = env.vfs_registry.agent_state()[:, energy].clone()
    step_named_actions(parent, ("WAIT", "WAIT"))
    delta = env.vfs_registry.agent_state()[:, energy] - before
    assert manager.get_all_active_effects() == []
    torch.testing.assert_close(delta[0], delta[1])
