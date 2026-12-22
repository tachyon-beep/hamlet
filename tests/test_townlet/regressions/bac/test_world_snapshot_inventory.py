"""PW12 executable inventory across real authored world profiles."""

import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.regressions.bac.test_parent_intrinsic_handoff import compiled as compiled
from tests.test_townlet.regressions.bac.test_parent_intrinsic_handoff import make_parent
from tests.test_townlet.regressions.fixtures.episode_lanes import include_end_lane_action
from townlet.universe.compiler import UniverseCompiler
from townlet.vfs.random_draws import reference_uniform


def snapshot_api():
    from tests.test_townlet.fixtures.bac_curiosity import world_snapshot

    return world_snapshot


def profile_level(profile: str) -> str:
    """The level each profile's pack runs: build_profile compiles a whole pack."""
    if profile.startswith("minimal"):
        return "L0_test"
    return "L0_demo" if profile == "items" else "L5_multi_agent"


def build_profile(profile, compiled, tmp_path, *, end_lane=False):
    if profile.startswith("minimal"):
        return compiled
    if profile == "items":
        source = Path("configs/reference/model_pack")
        if end_lane:
            target = tmp_path / "items-pack"
            shutil.copytree(source, target, ignore=shutil.ignore_patterns(".compiled"))
            include_end_lane_action(target, "L0_demo")
            source = target
        return UniverseCompiler().compile(source, use_cache=False)
    source = Path("configs/L5_multi_agent")
    target = tmp_path / source.name
    shutil.copytree(source, target)
    training = target / "levels/L5_multi_agent/run.yaml"
    authored = yaml.safe_load(training.read_text())
    authored["run"]["identity"]["worlds"] = 8
    training.write_text(yaml.safe_dump(authored))
    if profile == "history-ema":
        variables = target / "groups.yaml"
        authored_variables = variables.read_text()
        expression = "where(delta(energy) > 0.0, 0.0, lag(time_since_last_sleep, 1) + 1.0)"
        assert authored_variables.count(expression) == 1
        variables.write_text(authored_variables.replace(expression, f"where(ema(energy, 0.5) >= 0.0, {expression}, 0.0)"))
    return UniverseCompiler().compile(target, use_cache=False)


def actual_step(rig, monkeypatch):
    api = snapshot_api()
    env = rig.env
    captured = []
    real_step = env.step

    def observe(actions, *, vector_step):
        produced = real_step(actions, vector_step=vector_step)
        captured.append(api.StepReading.capture(env, produced))
        return produced

    with monkeypatch.context() as patch:
        patch.setattr(env, "step", observe)
        rig.population.step_population(env)
    assert len(captured) == 1
    return captured[0]


def seed_items_and_effect(env, row):
    item = env.item_manager.items_in_world(row)[0]
    assert env.item_manager.attach_item(item.instance_id, index=row, is_item=False) is item
    assert env.item_manager.collections.add(row, env.item_manager.catalog.projection, item, slot=None, owner=None)
    manager = env.effect_manager
    manager.next_instance_ids[row] = 4  # Leave a gap before the only active effect.
    effect = manager.spawn_effect("ate_food", row, 1.0, env.global_tick, vfs_registry=env.vfs_registry, world=row)
    assert effect is not None
    manager.scheduler.schedule(
        [],
        50,
        scope="agent",
        entity_id=row,
        context_overrides={"world": row, "effect": effect},
        base_tick=env.global_tick,
        effect_instance=effect.instance_id,
        world=row,
    )
    return item.instance_id


def test_next_effect_id_changes_only_the_owning_world_snapshot(compiled, monkeypatch):
    api = snapshot_api()
    rig = make_parent(compiled, family="rnd", scope="per_world")
    rig.enter()
    env = rig.env
    step = actual_step(rig, monkeypatch)
    profile = api.SnapshotInventory(items=False, effects=True, history=False, curiosity_scope="per_world", ema_keys=frozenset())

    def capture(row):
        return api.capture_world_snapshot(env, row=row, step_result=step, world_ids=env.world_ids, inventory=profile).owned

    before_peer, before_owner = capture(0), capture(1)
    env.effect_manager.next_instance_ids[1] += 1
    assert capture(1) != before_owner
    assert capture(0) == before_peer


@pytest.mark.parametrize("profile", ("minimal", "minimal-shared", "items", "history", "history-ema"))
def test_snapshot_covers_each_present_world_state_owner(profile, compiled, monkeypatch, tmp_path):
    api = snapshot_api()
    scope = "shared" if profile == "minimal-shared" else "per_world"
    rig = make_parent(build_profile(profile, compiled, tmp_path), family="rnd", scope=scope, level_name=profile_level(profile))
    rig.enter()
    env = rig.env
    row = 2
    history_present = profile in ("history", "history-ema")
    ema_keys = frozenset({("vfs.energy", 0.5)}) if profile == "history-ema" else frozenset()
    expected = api.SnapshotInventory(
        items=profile == "items", effects=True, history=history_present, curiosity_scope=scope, ema_keys=ema_keys
    )
    step = actual_step(rig, monkeypatch)
    if profile == "minimal":
        step = actual_step(rig, monkeypatch)
    if profile == "items":
        item_id = seed_items_and_effect(env, row)
        # Exercise the allocated generator as well as the invocation counts.
        # A deterministic hook by itself no longer allocates a generator.
        env.command_streams.world_rng(row, env.device)
    rng_before = torch.get_rng_state().clone()
    snap = api.capture_world_snapshot(env, row=row, step_result=step, world_ids=env.world_ids, inventory=expected)
    assert torch.equal(torch.get_rng_state(), rng_before)
    reading = api.TensorReading.capture
    assert snap.world_id == env.world_ids[row]
    assert snap.owned["step"]["observation"] == reading(step.result[0][row])
    assert snap.owned["step"]["reward"] == reading(step.result[1][row])
    assert snap.owned["physical"]["meters"] == reading(env.vfs_registry.agent_state()[row])
    assert snap.owned["physical"]["positions"] == reading(env.positions[row])
    assert snap.owned["telemetry"]["survival"] == env.runtime_registry.get_survival_time(row)
    assert set(snap.owned["vfs"]) == set(env.vfs_registry.variables)
    assert snap.shared["affordance_slots"] == tuple(env.affordance_slots)
    assert snap.owned["affordances"]["layout"] == {name: reading(pos[row]) for name, pos in env.affordance_layout.items()}
    draw = snap.owned["vfs_draw"]
    actual = reference_uniform(
        training_seed=draw["training_seed"],
        world_id=snap.world_id,
        world_episode_seq=draw["episode_seq"],
        tick=step.tick,
        site=api.DRAW_SITE,
        ordinal=0,
        element=0,
    )
    assert draw["diagnostic_sample"] == reading(torch.tensor(actual))
    bank = rig.runtime.snapshot_world(world_id=snap.world_id)
    assert snap.shared["curiosity_bank"] == api._freeze(bank)
    if scope == "per_world":
        assert set(snap.owned["curiosity"]) == {"scope", "world_id", "backend", "cursor", "phase_cache", "future_service_counters"}
        assert snap.owned["curiosity"]["backend"]["rng"]["world_id"] == snap.world_id
        assert snap.owned["curiosity"]["cursor"] == bank["cursor"]
        assert snap.owned["curiosity"]["future_service_counters"] == bank["future_service_counters"]
        assert snap.owned["curiosity"]["backend"] == api._freeze(bank["backend"])
        if profile == "minimal":
            assert bank["future_service_counters"]["optimizer_updates"] >= 1
    else:
        assert snap.owned["curiosity"]["cursor"] == bank["cursor"]
        assert snap.owned["curiosity"]["phase_cache"] == api._freeze(bank["phase_cache"])
        assert snap.shared["curiosity_provider"]["backend"] == api._freeze(bank["backend"])
        assert snap.shared["curiosity_provider"]["policy_identity"] == bank["policy_identity"]
        with pytest.raises(TypeError):
            snap.shared["curiosity_provider"]["backend"]["epsilon"] = None
    if profile == "items":
        items, effects = snap.owned["items"], snap.owned["effects"]
        raw = snap.shared["raw_world_items"]
        manager = env.item_manager
        path = manager.catalog.projection
        spec = manager.collections.spec(row, path, owner=None)
        key = (spec.owner, spec.name, None)
        assert item_id in raw["collections"][key]
        instance = manager.live_items[item_id]
        slot = instance.vfs_index - row * env.items_per_world
        assert items["collections"][key][manager.projected_slot(instance)] == slot
        assert slot not in items["world"]["active"]
        assert items["world"]["attachments"] == {slot: ("agent", 0)}
        assert raw["world"]["by_row"][instance.vfs_index]["instance_id"] == item_id
        with monkeypatch.context() as patch:
            patch.delitem(manager.live_items, item_id)
            with pytest.raises(ValueError, match=f"occupied item slot {item_id}"):
                api.capture_world_snapshot(env, row=row, step_result=step, world_ids=env.world_ids, inventory=expected)
        assert any(entry["instance_id"] == item_id for entry in raw["items_in_world"])
        assert items["arena"] == reading(env.vfs_registry.item_vfs[row * env.items_per_world : (row + 1) * env.items_per_world])
        assert items["placement_rng"]["state"] == reading(env.item_manager.world_rngs[row].get_state())
        world_state = env.vfs_random_state()
        assert items["rng_origin"] == {
            "training_seed": world_state["training_seed"],
            "world_id": snap.world_id,
            "episode": world_state["world_episode_seqs"][row],
            "placement_seed": env.item_manager.world_rngs[row].initial_seed(),
        }
        assert snap.shared["raw_world_effects"]["scheduled"][0][1]["entity_id"] == row
        assert effects["effects_in_world"][0]["effect_id"] == "ate_food"
        assert effects["effects_in_world"][0]["instance_id"] == (snap.world_id, 4)
        scheduled = effects["scheduled"][0][1]
        assert scheduled["entity_id"] == snap.world_id
        assert scheduled["effect_instance"] == scheduled["context_overrides"]["effect"]["instance_id"] == (snap.world_id, 4)
        assert effects["next_instance_id"] == 5
        assert effects["rng"]["state"] == reading(env.command_streams.world_rngs[row].get_state())
        assert effects["command_cursors"]["counts"] == env.command_streams.cursors[row].counts
        other = api.capture_world_snapshot(env, row=3, step_result=step, world_ids=env.world_ids, inventory=expected)
        assert not other.owned["effects"]["effects_in_world"] and not other.owned["effects"]["scheduled"]
        assert manager.collections.remove_at(row, path, manager.projected_slot(instance), owner=None) is instance
        position = instance.position
        assert env.item_manager.place_item(item_id, position) is instance
        released = api.capture_world_snapshot(env, row=row, step_result=step, world_ids=env.world_ids, inventory=expected)
        assert released.owned["items"]["world"]["attachments"] == {}
        assert released.owned["items"]["collections"] != items["collections"]
        assert item_id in raw["collections"][key] and released.shared["raw_world_items"]["collections"][key] == (-1,) * spec.capacity
        assert manager.unplace(item_id) is instance
        moved = (int(position[0] == 0), *position[1:])
        assert moved != position and env.item_manager.place_item(item_id, moved) is instance
        relocated = api.capture_world_snapshot(env, row=row, step_result=step, world_ids=env.world_ids, inventory=expected)
        assert released.owned["items"]["world"]["position_index"] != relocated.owned["items"]["world"]["position_index"]
        assert released.owned["items"]["items_in_world"] != relocated.owned["items"]["items_in_world"]
        alternate = next(record for record in env.item_manager.items_in_world(row) if record is not instance)
        assert manager.attach_item(alternate.instance_id, index=instance.vfs_index, is_item=True) is alternate
        assert manager.collections.add(row, path, alternate, slot=None, owner=None)
        switched = api.capture_world_snapshot(env, row=row, step_result=step, world_ids=env.world_ids, inventory=expected)
        switched_members = switched.owned["items"]["collections"][key]
        assert sum(value != -1 for value in switched_members) == sum(value != -1 for value in items["collections"][key]) == 1
        assert switched_members != items["collections"][key]
        assert switched_members[0] == alternate.vfs_index - row * env.items_per_world
        assert switched.owned["items"]["world"]["attachments"] == {switched_members[0]: ("item", slot)}
        assert slot in switched.owned["items"]["world"]["by_row"]
        placement = env.item_manager.world_rngs[row]
        torch.rand(1, generator=placement, device=placement.device)
        assert items["placement_rng"]["state"] != reading(placement.get_state())
        env.effect_manager.scheduler.cancel("agent", row)
        assert not env.effect_manager.scheduler.pending and effects["scheduled"][0][1]["entity_id"] == env.world_ids[row]
    else:
        assert snap.owned["items"] == {"status": "absent"}
    if history_present:
        history = env.vfs_evaluator._history
        assert snap.owned["history"]["ring"]
        for key in history.history_spec:
            assert snap.owned["history"]["ring"][key] == reading(history._buffers[key][row])
            assert snap.owned["history"]["cursor"][key] == reading(history._cursor[key][row])
        for storage in (history._buffers, history._cursor):
            with monkeypatch.context() as patch:
                patch.delitem(storage, "vfs.energy")
                with pytest.raises(ValueError, match="expression history"):
                    api.capture_world_snapshot(env, row=row, step_result=step, world_ids=env.world_ids, inventory=expected)
        assert snap.owned["history"]["ema"].keys() == ema_keys
        for key in ema_keys:
            assert snap.owned["history"]["ema"][key] == reading(history._ema[key][row])
            with monkeypatch.context() as patch:
                patch.delitem(history._ema, key)
                with pytest.raises(ValueError, match="expression history EMA"):
                    api.capture_world_snapshot(env, row=row, step_result=step, world_ids=env.world_ids, inventory=expected)
        live_ring = history._buffers["vfs.energy"][row]
        retained = snap.owned["history"]["ring"]["vfs.energy"]
        live_ring.add_(0.125)
        assert retained != reading(live_ring)
    else:
        assert snap.owned["history"] == {"status": "absent"}


@pytest.mark.parametrize("scope", ("per_world", "shared"))
def test_owned_snapshot_is_immutable_and_world_indexed(monkeypatch, tmp_path, compiled, scope):
    api = snapshot_api()
    rig = make_parent(build_profile("items", compiled, tmp_path, end_lane=True), family="rnd", scope=scope, level_name="L0_demo")
    rig.enter()
    env = rig.env
    expected = api.SnapshotInventory(items=True, effects=True, history=False, curiosity_scope=scope, ema_keys=frozenset())
    wait, end_lane = (env.action_ids[name] for name in ("WAIT", "END_LANE"))
    endings = {0: 2, 1: 5}

    def select_actions(q_values, agent_states, action_masks, *, draws):
        active = (~env.dones).nonzero().flatten().tolist()
        chosen = torch.tensor(
            [end_lane if endings.get(row) == env.global_tick + 1 else wait for row in active],
            dtype=torch.long,
            device=q_values.device,
        )
        assert action_masks.gather(1, chosen[:, None]).all()
        return chosen

    monkeypatch.setattr(rig.runtime, "select_actions", select_actions)
    actual_step(rig, monkeypatch)
    at_two = actual_step(rig, monkeypatch)
    first = api.capture_world_snapshot(env, row=0, step_result=at_two, world_ids=env.world_ids, inventory=expected)
    assert bool(env.dones[0]) and env.step_counts[0].item() == 2
    for _ in range(2):
        actual_step(rig, monkeypatch)
    at_five = actual_step(rig, monkeypatch)
    frozen = api.capture_world_snapshot(env, row=0, step_result=at_five, world_ids=env.world_ids, inventory=expected)
    second = api.capture_world_snapshot(env, row=1, step_result=at_five, world_ids=env.world_ids, inventory=expected)
    reading = api.TensorReading.capture
    assert env.step_counts[:2].tolist() == [2, 5]
    for snapshot, visits in ((frozen, 2), (second, 5)):
        cursor = snapshot.owned["curiosity"]["cursor"]
        assert cursor["eligible_seq"] == cursor["cumulative_service_position"] == visits
        cache = snapshot.owned["curiosity"]["phase_cache"]
        assert cache["reward"]["event_id"]["world_id"] == snapshot.world_id
        assert cache["reward"]["event_id"]["eligible_seq"] == visits
    assert frozen.shared["curiosity_provider"] == second.shared["curiosity_provider"]
    observation, reward, done, info = at_five.result
    assert not torch.equal(observation[0], observation[1])
    swapped = observation.clone()
    swapped[1] = observation[0]
    changed_reward = reward.clone()
    changed_reward[1] += 1.0
    for result in ((swapped, reward, done, info), (observation, changed_reward, done, info)):
        with pytest.raises(ValueError, match="step observation or outcome"):
            api.capture_world_snapshot(env, row=1, step_result=replace(at_five, result=result), world_ids=env.world_ids, inventory=expected)
    with pytest.raises(TypeError):
        frozen.owned["curiosity"]["phase_cache"]["reward"]["event_id"]["eligible_seq"] = 5
    for field in ("meters", "positions", "step_counts", "dones"):
        assert frozen.owned["physical"][field] == first.owned["physical"][field]
    assert frozen.owned["step"]["active_on_entry"] == reading(torch.tensor(False))
    assert second.owned["step"]["newly_terminal"] == reading(torch.tensor(True))
    assert frozen.world_id != second.world_id and frozen.owned["vfs_draw"] != second.owned["vfs_draw"]
    with pytest.raises(TypeError):
        second.owned["physical"]["meters"] = None
    before = second.owned["physical"]["meters"]
    original = env.vfs_registry.agent_state()[1].clone()
    env.vfs_registry.agent_state()[1].add_(0.125)
    assert before == reading(original) and before != reading(env.vfs_registry.agent_state()[1])
    env.vfs_registry.agent_state()[1].copy_(original)
    before_rng = torch.get_rng_state().clone()
    cases = (
        (1, at_five, tuple(reversed(env.world_ids)), expected, "IDs"),
        (True, at_five, env.world_ids, expected, "row"),
        (1, at_two, env.world_ids, expected, "current ENV tick"),
        (1, at_five, env.world_ids, replace(expected, items=False), "items owner"),
    )
    for row, step, ids, policy, failure in cases:
        with pytest.raises(ValueError, match=failure):
            api.capture_world_snapshot(env, row=row, step_result=step, world_ids=ids, inventory=policy)
    assert torch.equal(torch.get_rng_state(), before_rng)
    assert api.capture_world_snapshot(env, row=1, step_result=at_five, world_ids=env.world_ids, inventory=expected) == second


def test_private_curiosity_stays_world_owned_when_neighbors_are_reordered(compiled, monkeypatch):
    from tests.test_townlet.regressions.bac import test_parent_intrinsic_handoff as parent

    api = snapshot_api()
    ids = parent.IDS
    profile = api.SnapshotInventory(items=False, effects=True, history=False, curiosity_scope="per_world", ema_keys=frozenset())
    snapshots = []
    with torch.random.fork_rng(devices=[]):
        for order in (ids, (ids[1], ids[0], *ids[2:])):
            with monkeypatch.context() as patch:
                patch.setattr(parent, "IDS", order)
                torch.manual_seed(12345)
                rig = make_parent(compiled, family="rnd", scope="per_world")
                rig.enter()
                env = rig.env
                assert env.world_ids == order

                def select_wait(q_values, agent_states, action_masks, *, draws):
                    wait = env.action_ids["WAIT"]
                    assert action_masks[:, wait].all()
                    return torch.full_like(action_masks[:, 0], wait, dtype=torch.long)

                patch.setattr(rig.runtime, "select_actions", select_wait)
                step = actual_step(rig, patch)
                snapshots.append(api.capture_world_snapshot(env, row=2, step_result=step, world_ids=order, inventory=profile))

    original, rearranged = snapshots
    assert original.world_id == rearranged.world_id == ids[2]
    assert original.owned == rearranged.owned
    for snapshot, order in zip(snapshots, (ids, (ids[1], ids[0], *ids[2:])), strict=True):
        provenance = snapshot.shared["curiosity_bank"]
        assert provenance["accepted_identity"]["world_ids"] == order
        assert provenance["descriptor"]["world_ids"] == order
        assert provenance["backend"] == snapshot.owned["curiosity"]["backend"]
    assert original.shared["curiosity_bank"] != rearranged.shared["curiosity_bank"]
