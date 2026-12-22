"""Effect identity, owner lifetime and the last live tick of an independent world."""

from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from tests.test_townlet.regressions.fixtures.episode_lanes import include_end_lane_action
from tests.test_townlet.unit.effects.test_effect_duration import LEVEL, WORLDS, _enable_actions, _pack
from townlet.universe.compiler import UniverseCompiler

_INCREMENT = {"modify": "day_count", "value": "day_count + 1.0"}
_OWNER = {"spawn_effect": "buff_replace", "target": "target", "intensity": 1.0}
_PEER = {"spawn_effect": "energy_regen", "target": "target", "intensity": 1.0}


def _episode(tmp_path: Path, *, owner: dict, peer: dict, start: list[dict], reorder: bool = False, limits: dict | None = None):
    pack = _pack(tmp_path, 12)
    path = pack / "stratum.yaml"
    stratum = yaml.safe_load(path.read_text())
    stratum["stratum"]["temporal_support"] = "enabled"
    path.write_text(yaml.safe_dump(stratum))
    path = pack / "effects.yaml"
    data = yaml.safe_load(path.read_text())
    effects = {effect["id"]: effect for effect in data["effects"]["effect_definitions"]}
    effects["buff_replace"].update(owner)
    effects["energy_regen"].update(peer)
    if reorder:
        data["effects"]["effect_definitions"].reverse()
    data["effects"]["max_active_effects"]["global"] = 1
    data["effects"]["execution_limits"].update(limits or {})
    path.write_text(yaml.safe_dump(data))
    _enable_actions(pack, START=start, OWNER=[_OWNER])
    include_end_lane_action(pack, LEVEL)
    env, step = start_vector_action_episode(UniverseCompiler().compile(pack, use_cache=False), level=LEVEL, worlds=WORLDS)

    def act(left: str, right: str):
        return step(torch.tensor([env.action_ids[left], env.action_ids[right]]))

    return env, act


def test_effect_hooks_keep_their_sites_when_an_independent_effect_draws_first(tmp_path):
    def play(extra):
        draw = {"modify": "day_count", "value": "day_count + uniform()"}
        owner = {
            "duration": "where(uniform() < 0.5, 4, 5)",
            "on_spawn": [draw, {"delay": "where(uniform() < 1.0, 2, 3)", "do": [draw]}],
            "on_tick": [draw],
            "on_interrupt": [draw],
            "on_despawn": [draw],
        }
        spare = {"let": "unused", "value": "uniform()"}
        peer = {"on_spawn": [spare, {"delay": "2", "do": [spare]}], "on_tick": [spare]}
        env, act = _episode(
            tmp_path / ("extra" if extra else "base"),
            owner=owner,
            peer=peer,
            start=[_PEER, _OWNER] if extra else [_OWNER],
            reorder=extra,
        )
        trace = []
        for action in ["START", "WAIT", "WAIT", "OWNER", "WAIT", "WAIT", "WAIT", "WAIT"]:
            act(action, "WAIT")
            values = env.vfs_registry.get("day_count", reader="engine")
            remaining = [e.duration_remaining for e in env.effect_manager.effects_in_world(0) if e.effect_id == "buff_replace"]
            trace.append((values[0].item(), remaining))
        assert trace[0][1] and trace[2][1] and trace[-1][1] == []
        return trace

    assert play(False) == play(True)


@pytest.mark.parametrize("delay", [0, 2])
@pytest.mark.parametrize("policy", ["replace", "merge", "renew", "stack"])
def test_due_batch_checks_the_original_effect_after_a_sibling_reapplies_it(tmp_path: Path, delay: int, policy: str) -> None:
    # At the same due tick the first job reapplies the owner of the second.
    # A replacement starts a fresh timer. Merge and renew keep the original job.
    env, act = _episode(
        tmp_path,
        owner={"reapply_policy": policy, "on_spawn": [{"delay": str(delay), "do": [_INCREMENT]}]},
        peer={"on_spawn": [{"delay": str(delay), "do": [_OWNER]}]},
        start=[_PEER, _OWNER],
    )
    act("START", "OWNER")
    for _ in range(delay):
        act("WAIT", "WAIT")
    if delay:
        assert env.vfs_registry.get("day_count", reader="engine").tolist() == [0.0 if policy == "replace" else 1.0, 1.0]
        for _ in range(delay):
            act("WAIT", "WAIT")
    assert env.vfs_registry.get("day_count", reader="engine").tolist() == [2.0 if policy == "stack" else 1.0, 1.0]


def test_tick_skips_an_effect_replaced_by_an_earlier_hook(tmp_path: Path) -> None:
    # Effects on one entity tick in reverse order. The replacement joins the next tick.
    env, act = _episode(tmp_path, owner={"on_tick": [_INCREMENT]}, peer={"on_tick": [_OWNER]}, start=[_OWNER, _PEER])
    act("START", "OWNER")
    assert env.vfs_registry.get("day_count", reader="engine").tolist() == [0.0, 1.0]


def test_replacing_the_executing_effect_prevents_its_natural_expiry(tmp_path: Path) -> None:
    owner = {"duration": 1, "on_tick": [_OWNER], "on_despawn": [_INCREMENT]}
    env, act = _episode(tmp_path, owner=owner, peer={}, start=[_OWNER])
    act("START", "WAIT")
    assert env.vfs_registry.get("day_count", reader="engine").tolist() == [0.0, 0.0]
    assert [effect.elapsed_ticks for effect in env.effect_manager.effects_in_world(0)] == [0]


@pytest.mark.parametrize("hook", ["on_despawn", "on_interrupt"])
def test_removal_drops_delays_created_by_the_final_hook_but_keeps_immediate_writes(tmp_path: Path, hook: str) -> None:
    owner = {hook: [_INCREMENT, {"delay": "1", "do": [_INCREMENT]}]}
    if hook == "on_despawn":
        owner["duration"] = 1
    env, act = _episode(tmp_path, owner=owner, peer={}, start=[_OWNER] if hook == "on_despawn" else [_OWNER, _OWNER])
    act("START", "WAIT")
    assert env.vfs_registry.get("day_count", reader="engine").tolist() == [1.0, 0.0]
    assert not env.delayed_commands.scheduler.pending
    act("WAIT", "WAIT")
    assert env.vfs_registry.get("day_count", reader="engine").tolist() == [1.0, 0.0]


@pytest.mark.parametrize("hook", ["on_spawn", "on_tick"])
def test_the_terminal_world_freezes_effects_and_command_draws(tmp_path: Path, hook: str) -> None:
    # Global work has no agent key for the terminal transition to cancel.
    draw = {"modify": "day_count", "value": "uniform()"}
    commands = [{"delay": "2", "do": [draw]}] if hook == "on_spawn" else [draw, {"delay": "3", "do": [_INCREMENT]}]
    env, act = _episode(tmp_path, owner={"scope": "global", "duration": 15, hook: commands}, peer={}, start=[_OWNER])
    act("START", "START")
    assert act("END_LANE", "WAIT").dones.tolist() == [True, False]
    streams = env.command_streams
    before = [streams.world_rng(i, torch.device("cpu")).get_state() for i in range(2)]
    act("WAIT", "WAIT")
    assert torch.equal(streams.world_rngs[0].get_state(), before[0])
    assert not torch.equal(streams.world_rngs[1].get_state(), before[1])
    assert [(effect.elapsed_ticks, effect.duration_remaining) for effect in env.effect_manager.effects_in_world(0)] == [(2, 13)]
    assert [(effect.elapsed_ticks, effect.duration_remaining) for effect in env.effect_manager.effects_in_world(1)] == [(3, 12)]
    if hook == "on_tick":
        assert [item.world for item in env.delayed_commands.scheduler.pending[5]] == [1]


def test_replaced_owner_cannot_leave_orphaned_jobs_in_a_running_delay(tmp_path: Path) -> None:
    # Replacing the owner cancels its previous work before the last command
    # gets a chance to enqueue a new job. Only the fresh owner has a next job.
    owner = {"on_spawn": [{"delay": "1", "do": [_OWNER, {"delay": "3", "do": [_INCREMENT]}]}]}
    env, act = _episode(tmp_path, owner=owner, peer={}, start=[_OWNER])
    act("START", "WAIT")
    act("WAIT", "WAIT")
    pending = env.delayed_commands.scheduler.pending
    assert list(pending) == [2]
    (active,) = env.effect_manager.effects_in_world(0)
    assert pending[2][0].effect_instance == active.instance_id


@pytest.mark.parametrize("hook", ["on_despawn", "on_interrupt"])
def test_final_hook_delays_need_no_room_in_the_schedule(tmp_path: Path, hook: str) -> None:
    owner = {hook: [{"delay": "1", "do": [_INCREMENT]}, _INCREMENT]}
    start = [{"delay": "2", "do": [_INCREMENT]}, _OWNER]
    if hook == "on_despawn":
        owner["duration"] = 1
    else:
        start.append(_OWNER)
    env, act = _episode(tmp_path, owner=owner, peer={}, start=start, limits={"max_pending_per_world": 1})
    act("START", "WAIT")
    assert env.vfs_registry.get("day_count", reader="engine").tolist() == [1.0, 0.0]
    act("WAIT", "WAIT")
    act("WAIT", "WAIT")
    assert env.vfs_registry.get("day_count", reader="engine").tolist() == [2.0, 0.0]


def test_merged_owner_keeps_a_delay_created_by_the_interrupt_hook(tmp_path: Path) -> None:
    owner = {"reapply_policy": "merge", "on_interrupt": [{"delay": "1", "do": [_INCREMENT]}]}
    env, act = _episode(tmp_path, owner=owner, peer={}, start=[_OWNER, _OWNER])
    act("START", "OWNER")
    act("WAIT", "WAIT")
    assert env.vfs_registry.get("day_count", reader="engine").tolist() == [1.0, 0.0]


def test_a_sibling_shifted_by_replacement_still_ticks_once(tmp_path: Path) -> None:
    peer = {"reapply_policy": "stack", "on_tick": [_OWNER, _INCREMENT]}
    env, act = _episode(tmp_path, owner={}, peer=peer, start=[_OWNER, _PEER, _PEER])
    act("START", "WAIT")
    assert env.vfs_registry.get("day_count", reader="engine").tolist() == [2.0, 0.0]


@pytest.mark.parametrize("policy", ["renew", "merge"])
def test_final_hook_keeps_its_lifetime_when_it_reapplies_the_expiring_owner(tmp_path: Path, policy: str) -> None:
    # Renewal can change the remaining counter inside on_despawn. A merge
    # runs its own interrupt hook. Neither operation creates a surviving owner.
    delayed = {"delay": "1", "do": [_INCREMENT]}
    owner = {"reapply_policy": policy, "duration": 1, "on_despawn": [_OWNER, delayed], "on_interrupt": [delayed]}
    env, act = _episode(tmp_path, owner=owner, peer={}, start=[_OWNER])
    act("START", "WAIT")
    assert not env.effect_manager.effects_in_world(0)
    assert not env.delayed_commands.scheduler.pending
