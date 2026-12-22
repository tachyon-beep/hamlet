"""`max_active_effects` is enforced at admission, per scope entity, per world.

Before: a `stack`-policy effect spawned twice on one agent under `agent: 1` overflowed the
effect token block at publish, and `TokenCapacityError` killed every world in the batch
(configs/reference/model_pack L0_demo). Now the spawn that would exceed the
budget is not admitted in that world, the refusal is telemetry, and no other world moves.
"""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.execution_limits import declared_limits
from tests.test_townlet.helpers.item_episode import place_agents_at_origin, place_start_item_at_origin
from tests.test_townlet.helpers.manual_episode import start_manual_episode
from tests.test_townlet.utils.builders import make_vectorized_env_from_pack
from townlet.config.effects_config import EffectScope
from townlet.effects.catalog import CompiledEffect, EffectCatalog
from townlet.effects.context import ExecutionContext
from townlet.effects.manager import EffectManager, SpawnRefusal
from townlet.effects.scheduler import Scheduler
from townlet.effects.streams import CommandStreams
from townlet.vfs.profiles import CompiledItemProfile
from townlet.vfs.random_draws import VFSWorldContext
from townlet.vfs.registry import VariableRegistry

MODEL_PACK = Path("configs/reference/model_pack")
LEVEL = "L0_demo"


def _effect(effect_id: str, policy: str) -> CompiledEffect:
    return CompiledEffect(
        id=effect_id,
        scope="agent",
        duration=10,
        reapply_policy=policy,
        observable=True,
        subject_disclosure=None,
        on_spawn=[],
        on_tick=[],
        on_despawn=[],
        on_interrupt=[],
    )


def _manager(**budget: int) -> EffectManager:
    catalog = EffectCatalog(
        effects={"stacker": _effect("stacker", "stack"), "renewer": _effect("renewer", "renew")},
        max_active_effects={"global": 0, "agent": 1, "item": 0, "affordance": 0} | budget,
    )
    return EffectManager(
        catalog=catalog,
        device="cpu",
        streams=CommandStreams(world_ids=("first", "second"), training_seed=16),
        scheduler=Scheduler(time_enabled=True, limits=declared_limits()),
    )


def test_a_stack_beyond_the_budget_is_refused_in_that_world_only() -> None:
    manager = _manager(agent=1)
    first = manager.spawn_effect("stacker", 0, 1.0, current_step=3)
    assert first is not None
    assert manager.spawn_effect("stacker", 0, 1.0, current_step=4) is None

    assert [effect.instance_id for effect in manager.agent_effects[0]] == [first.instance_id]
    assert manager.spawn_refusals == [SpawnRefusal(world=0, effect_id="stacker", scope=EffectScope.AGENT, key=0, budget=1, live=1, step=4)]
    # World 1's agent still has its own budget.
    assert manager.spawn_effect("stacker", 1, 1.0, current_step=4) is not None
    assert len(manager.spawn_refusals) == 1


def test_renew_adds_no_instance_and_is_always_admitted() -> None:
    manager = _manager(agent=1)
    first = manager.spawn_effect("renewer", 0, 1.0, current_step=0)
    assert first is not None
    first.duration_remaining = 2
    assert manager.spawn_effect("renewer", 0, 1.0, current_step=5) is first
    assert first.duration_remaining == 10
    assert manager.spawn_refusals == []


def test_interruption_releases_only_the_matching_live_instance_and_permits_retry():
    manager = _manager(agent=2)
    first = manager.spawn_effect("renewer", 0, 1.0, current_step=0)
    sibling = manager.spawn_effect("stacker", 0, 1.0, current_step=0)
    peer = manager.spawn_effect("renewer", 1, 1.0, current_step=0)
    assert first is not None and sibling is not None and peer is not None
    assert manager.spawn_effect("stacker", 0, 1.0, current_step=1) is None
    before = manager.streams.cursors[0].copy()
    assert manager.spawn_effect("renewer", 0, 1.0, current_step=1) is first
    context = ExecutionContext(effect_manager=manager, self_index=0, current_tick=1)
    with pytest.raises(ValueError, match="independent"):
        manager.interrupt_effect("renewer", 1, context=context, which="all", if_absent="error")
    assert manager.effects_in_world(1) == [peer]
    manager.interrupt_effect("renewer", 0, context=context, which="all", if_absent="error")
    assert manager.effects_in_world(0) == [sibling]
    assert manager.streams.cursors[0] == before
    replacement = manager.spawn_effect("stacker", 0, 1.0, current_step=1)
    assert replacement is not None and replacement.instance_id == ("first", 2)
    assert manager.effects_in_world(0) == [sibling, replacement]
    assert len(manager.spawn_refusals) == 1


@pytest.mark.parametrize("scope", list(EffectScope))
@pytest.mark.parametrize("row", [-1, 2])
def test_admission_and_interruption_reject_out_of_range_subjects_without_mutation(scope, row):
    manager = _manager(**{scope.value: 1})
    disclosure = "visible" if scope in {EffectScope.AFFORDANCE, EffectScope.ITEM} else None
    manager.catalog.effects["stacker"] = replace(manager.catalog.effects["stacker"], scope=scope.value, subject_disclosure=disclosure)
    profiles = {"tool": CompiledItemProfile(profile_name="tool", variables=[])}
    registry = VariableRegistry([], num_agents=2, device=torch.device("cpu"), items_per_world=1, num_affordances=2, item_profiles=profiles)
    # Global effects have no target row. Their owner is the spawning world itself.
    target, world = (0, row) if scope is EffectScope.GLOBAL else (row, 0)
    context = ExecutionContext(effect_manager=manager, self_index=world, vfs_registry=registry)
    before = {world: cursor.copy() for world, cursor in manager.streams.cursors.items()}
    with pytest.raises((ValueError, IndexError), match="outside|world"):
        manager.spawn_effect("stacker", target, 1.0, current_step=0, world=world, vfs_registry=registry)
    with pytest.raises((ValueError, IndexError), match="outside|world"):
        manager.interrupt_effect("stacker", target, context=context, which="all", if_absent="ignore")
    assert manager.get_all_active_effects() == [] and not manager.spawn_refusals
    assert manager.streams.cursors == before


def test_the_budget_counts_every_effect_on_the_entity() -> None:
    manager = _manager(agent=1)
    assert manager.spawn_effect("renewer", 0, 1.0, current_step=0) is not None
    assert manager.spawn_effect("stacker", 0, 1.0, current_step=0) is None
    assert manager.spawn_refusals[0].effect_id == "stacker"


def test_reset_clears_the_refusal_record() -> None:
    manager = _manager(agent=0)
    assert manager.spawn_effect("stacker", 0, 1.0, current_step=0) is None
    assert len(manager.spawn_refusals) == 1
    manager.reset(VFSWorldContext(training_seed=16, world_ids=("first", "second"), world_episode_seqs=(1, 1)))
    assert manager.spawn_refusals == []


def test_an_overflowing_world_does_not_kill_the_batch(tmp_path: Path, monkeypatch) -> None:
    """model_pack L0_demo: `agent: 1`, `ate_food` stacks. Two spawns in world 0 used to raise
    TokenCapacityError at publish for all worlds."""
    pack = tmp_path / "model-pack"
    shutil.copytree(MODEL_PACK, pack, ignore=shutil.ignore_patterns(".compiled"))
    place_start_item_at_origin(pack, LEVEL, "apple")
    training_path = pack / "levels" / LEVEL / "level.yaml"
    training = yaml.safe_load(training_path.read_text())
    # Adding item actions makes this a complete action set. Keep the grid connected.
    training["level"]["enabled_actions"]["custom"].extend(["UP", "DOWN", "LEFT", "RIGHT", "GET", "USE_SLOT_0"])
    training_path.write_text(yaml.safe_dump(training, sort_keys=False))
    env = make_vectorized_env_from_pack(pack, level_name=LEVEL, num_agents=2, device="cpu")
    place_agents_at_origin(env, monkeypatch)
    _, step = start_manual_episode(env)
    manager = env.effect_manager
    assert manager is not None
    wait = env.action_ids["WAIT"]
    use_apple = torch.tensor([env.action_ids["USE_SLOT_0"], wait])
    step(torch.tensor([env.action_ids["GET"], wait]))
    step(use_apple)
    assert len(manager.effects_in_world(0)) == 1 and manager.spawn_refusals == []
    meters_world1 = env.vfs_registry.agent_state()[1].clone()
    overflow = step(use_apple)
    assert overflow.info["effect_spawn_refusals"] == (
        {"world": 0, "effect_id": "ate_food", "scope": "agent", "key": 0, "budget": 1, "live": 1, "step": manager.spawn_refusals[0].step},
    )
    result = step(torch.tensor([wait, wait]))

    assert result.observations.shape[0] == 2
    assert len(manager.effects_in_world(0)) == 1
    assert manager.effects_in_world(1) == []
    refusals = [refusal for refusal in manager.spawn_refusals if refusal.effect_id == "ate_food"]
    assert [refusal.world for refusal in refusals] == [0]
    assert result.info["effect_spawn_refusals"] == ()  # the refusal happened before this step
    # World 1 only depleted passively; nothing from world 0's overflow reached it.
    assert torch.all(env.vfs_registry.agent_state()[1] <= meters_world1)
