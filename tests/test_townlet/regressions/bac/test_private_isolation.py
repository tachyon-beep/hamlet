"""CPU private-owner differential under actual parent, ENV and BANK execution."""

import shutil
from collections.abc import Mapping
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet._fixtures.curiosity import declare_intrinsic
from tests.test_townlet.fixtures.bac_curiosity.world_snapshot import (
    SnapshotInventory,
    StepReading,
    TensorReading,
    _freeze,
    capture_world_snapshot,
)
from tests.test_townlet.helpers.config_builder import set_meter_tick_rates
from tests.test_townlet.helpers.group_declarations import add_item, agent_members
from tests.test_townlet.regressions.bac.test_parent_intrinsic_handoff import IDS, policy
from tests.test_townlet.regressions.fixtures.episode_lanes import include_end_lane_action
from tests.test_townlet.regressions.fixtures.training_parent import make_configured_parent
from townlet.config.exploration_policy import resolve_exploration_policy
from townlet.universe.compiler import UniverseCompiler

TARGET = IDS[2]


def make_rig(universe, ids, family, scope, *, q_updates, selected=None, episodes=2):
    torch.manual_seed(10243)
    if selected is None:
        selected = policy(universe, family, scope)
    rig = make_configured_parent(
        universe,
        ids,
        selected,
        train_frequency=1 if q_updates else 100,
        batch_size=2,
        sequence_length=8,
        max_grad_norm=10.0,
        max_episodes=episodes,
        horizon=20,
        min_transitions=2,
        level_name="L0_test",
    )
    rig.enter()
    return rig


def alternate_legal_action(mask, wait):
    candidates = mask.nonzero().flatten().tolist()
    return next((action for action in candidates if action != wait), wait)


def run_steps(rig, patch, *, ticks, perturb, scope, peer_end_tick, idle_retry=False, items=False):
    env = rig.env
    row = env.world_ids.index(TARGET)
    peer = env.world_ids.index(IDS[0])
    wait = env.action_ids["WAIT"]
    profile = SnapshotInventory(items=items, effects=True, history=False, curiosity_scope=scope, ema_keys=frozenset())

    def select_actions(q_values, agent_states, action_masks, *, draws):
        assert action_masks[:, wait].all()
        actions = torch.full_like(action_masks[:, 0], wait, dtype=torch.long)
        if not bool(env.dones[peer]):
            active_row = int((~env.dones[:peer]).sum())
            if tick == peer_end_tick:
                actions[active_row] = env.action_ids["END_LANE"]
            elif perturb:
                actions[active_row] = alternate_legal_action(action_masks[active_row], wait)
        return actions

    steps = []
    original_step = env.step

    def observe(actions, *, vector_step):
        output = original_step(actions, vector_step=vector_step)
        steps.append((StepReading.capture(env, output), actions.detach().clone()))
        return output

    patch.setattr(rig.runtime, "select_actions", select_actions)
    patch.setattr(env, "step", observe)
    service = rig.runtime.admit_and_service
    observed_service = []

    def service_call(**kwargs):
        receipts = service(**kwargs)
        observed_service.append((kwargs, receipts))
        return receipts

    patch.setattr(rig.runtime, "admit_and_service", service_call)
    trace = []
    peer_actions = []
    retired_peer = None
    for tick in range(1, ticks + 1):
        state = rig.population.step_population(env)
        step, actions = steps.pop()
        kwargs, receipts = observed_service.pop()
        if idle_retry:
            target_before = local_bank(rig, TARGET)
            peer_before = local_bank(rig, IDS[0])
            assert service(**kwargs) == receipts
            assert local_bank(rig, TARGET) == target_before
            assert local_bank(rig, IDS[0]) == peer_before
            if not bool(state.info["active_on_entry"][peer]):
                assert peer_before == retired_peer
            retired_peer = peer_before
        assert int(actions[row]) == wait
        peer_actions.append(int(actions[peer]))
        snap = capture_world_snapshot(env, row=row, step_result=step, world_ids=env.world_ids, inventory=profile)
        trace.append(
            {
                "inputs": (
                    step.tick,
                    int(actions[row]),
                    TensorReading.capture(state.info["intrinsic_transition"].context.predecessor[row]),
                    TensorReading.capture(state.info["intrinsic_transition"].context.successor[row]),
                    snap.owned["vfs_draw"],
                ),
                "state": snap.owned,
                "raw": TensorReading.capture(state.intrinsic_rewards[row]),
                "intrinsic": TensorReading.capture(state.info["reward_components"]["intrinsic"][row]),
                "total": TensorReading.capture(state.rewards[row]),
            }
        )
    return trace, peer_actions


def local_bank(rig, world):
    bank = rig.runtime.snapshot_world(world_id=world)
    return _freeze({key: bank[key] for key in ("backend", "cursor", "phase_cache", "future_service_counters")})


def difference(left, right, path=""):
    if isinstance(left, Mapping) and isinstance(right, Mapping) and left.keys() == right.keys():
        return [item for name in left for item in difference(left[name], right[name], f"{path}/{name}")]
    return [path] if left != right else []


def compile_population(tmp_path, size, *, aspatial=False, items=False, delayed=False):
    root = tmp_path / f"worlds-{size}-{'items' if items else 'no-items'}"
    shutil.copytree(Path("configs/aspatial_test" if aspatial else "configs/test/model_config"), root)
    level = root / "levels/L0_test"
    if aspatial:
        (root / "levels/L0").rename(level)
        learner = level / "learner.yaml"
        authored = yaml.safe_load(learner.read_text())
        authored["learner"]["intrinsic"]["base_weight"] = 0.1
        learner.write_text(yaml.safe_dump(authored))
        # The pack's energy recovers nothing; drain it by 0.01 a tick.
        set_meter_tick_rates(level, "energy", passive=0.01, natural=0.0)
        if items:
            add_item(root, "apple", ground=6, bag=2)
            appearance = yaml.safe_load(Path("configs/reference/model_pack/levels/L0_demo/items.yaml").read_text())["items_appearance"]
            appearance["items"][0]["spawn_count"] = 1
            (level / "items.yaml").write_text(yaml.safe_dump({"items_appearance": appearance}))
        groups = root / "groups.yaml"
        authored = yaml.safe_load(groups.read_text())
        agent_members(authored).append(
            {
                "id": "pw13_weather",
                "readable_by": ["engine", "agent"],
                "writable_by": ["engine"],
                "type": "scalar",
                "lifetime": "tick",
                "semantic_type": "custom",
                "exposed_to": ["agent"],
                "bounds": None,
                "initial_value": 0.0,
                "expression": "uniform()",
                "normalization": {"kind": "minmax", "min": 0.0, "max": 1.0, "clip": True},
            }
        )
        groups.write_text(yaml.safe_dump(authored, sort_keys=False))
    if delayed:
        stratum = root / "stratum.yaml"
        config = yaml.safe_load(stratum.read_text())
        config["stratum"]["temporal_support"] = "enabled"
        stratum.write_text(yaml.safe_dump(config))
        effects = yaml.safe_load(Path("configs/reference/model_pack/effects.yaml").read_text())["effects"]
        effects["effect_definitions"][0].update(
            observable=False,
            on_spawn=[{"delay": "2", "do": [{"modify": "energy", "value": "0.85 + 0.1 * uniform()"}]}],
            on_tick=[],
            on_despawn=[],
        )
        (root / "effects.yaml").write_text(yaml.safe_dump({"effects": effects}))
    training = level / "run.yaml"
    spec = yaml.safe_load(training.read_text())
    spec["run"]["identity"]["worlds"] = size
    training.write_text(yaml.safe_dump(spec))
    include_end_lane_action(root, level.name)
    return UniverseCompiler().compile(root, use_cache=False)


@pytest.mark.parametrize("family", ("rnd", "icm"))
@pytest.mark.parametrize("q_updates", (False, True))
@pytest.mark.parametrize(("aspatial", "items"), ((False, False), (True, False), (True, True)), ids=("grid", "aspatial-spectator", "items"))
def test_private_reward_and_state_match_across_real_updates(monkeypatch, tmp_path, family, q_updates, aspatial, items):
    original = IDS
    rearranged = (IDS[0], IDS[3], TARGET, IDS[1], *IDS[4:])
    baseline = compile_population(tmp_path, len(original), aspatial=aspatial, items=items)
    if aspatial:
        rearranged = (IDS[0], IDS[1], IDS[3], TARGET, *IDS[4:], "later-spectator")
    other = compile_population(tmp_path, len(rearranged), aspatial=True, items=items) if aspatial else baseline
    selected = policy(baseline, family, "per_world")
    results = []
    with torch.random.fork_rng(devices=[]):
        for universe, ids, changed in ((baseline, original, False), (other, rearranged, True)):
            with monkeypatch.context() as patch:
                rig = make_rig(universe, ids, family, "per_world", q_updates=q_updates, selected=selected)
                row = ids.index(TARGET)
                initial = local_bank(rig, TARGET)
                initial_physical = _freeze(
                    (
                        rig.record.observation[row],
                        rig.env.positions[row],
                        rig.env.vfs_registry.agent_state()[row],
                        rig.env.dones[row],
                        rig.env.step_counts[row],
                    )
                )
                q_initial = _freeze(rig.population.q_network.state_dict())
                trace, peer_actions = run_steps(
                    rig,
                    patch,
                    ticks=5,
                    perturb=changed and (not aspatial or items),
                    scope="per_world",
                    peer_end_tick=None if changed and (not aspatial or items) else 2,
                    items=items,
                )
                if items:
                    for step in trace:
                        inventory = step["state"]["items"]
                        assert len(inventory["items_in_world"]) == 1
                end = local_bank(rig, TARGET)
                assert end["future_service_counters"]["optimizer_updates"] > 0
                assert end["future_service_counters"]["admitted_rows"] == 5
                native = end["backend"]["backend"]
                before = initial["backend"]["backend"]
                trainable = ("predictor_network",) if family == "rnd" else ("encoder", "inverse_model", "forward_model")
                assert all(before[name] != native[name] for name in trainable)
                assert not before["optimizer"]["state"] and native["optimizer"]["state"]
                if family == "rnd":
                    assert before["fixed_network"] == native["fixed_network"]
                    assert native["reward_rms_count"] > before["reward_rms_count"]
                q_final = _freeze(rig.population.q_network.state_dict())
                if q_updates:
                    assert rig.population.training_step_counter > 0
                    assert q_final != q_initial and rig.population.optimizer.state
                else:
                    assert rig.population.training_step_counter == 0
                    assert q_final == q_initial and not rig.population.optimizer.state
                assert any(row["raw"] != TensorReading.capture(torch.tensor(0.0)) for row in trace)
                assert any(row["intrinsic"] != TensorReading.capture(torch.tensor(0.0)) for row in trace)
                assert rig.env.step_counts[ids.index(TARGET)].item() == 5
                assert rig.env.step_counts[0].item() == (5 if changed and (not aspatial or items) else 2)
                results.append((initial, trace, peer_actions, q_final, initial_physical))
                print(
                    family,
                    "aspatial" if aspatial else "grid",
                    "Q updates",
                    rig.population.training_step_counter,
                    "private updates",
                    end["future_service_counters"]["optimizer_updates"],
                    "target visits",
                    end["cursor"]["eligible_seq"],
                )
    left, right = results
    if aspatial:
        for sample in (left, right):
            weather = [step["state"]["vfs"]["pw13_weather"].data for step in sample[1]]
            assert len(set(weather)) > 1
    else:
        assert left[2] != right[2]
    assert left[4] == right[4]
    if q_updates and not aspatial:
        assert left[3] != right[3]
    initial_diff = difference(left[0], right[0])
    trace_diff = [difference(a, b) for a, b in zip(left[1], right[1], strict=True)]
    assert not initial_diff and not any(trace_diff), (initial_diff, trace_diff)


@pytest.mark.parametrize("q_updates", (False, True))
def test_shared_novelty_is_explicitly_coupled(monkeypatch, tmp_path, q_updates):
    universe = compile_population(tmp_path, len(IDS))
    selected = universe.get_level("L0_test")
    config = resolve_exploration_policy(
        declare_intrinsic("rnd", scope="shared", predictor_batch_size=64),
        behaviour=selected.learner.behaviour,
        worlds=selected.run.identity.worlds,
        progress_measure="episode_length",
        progress_better="higher",
    )
    output = []
    with torch.random.fork_rng(devices=[]):
        for changed in (False, True):
            with monkeypatch.context() as patch:
                rig = make_rig(universe, IDS, "rnd", "shared", q_updates=q_updates, selected=config)
                initial = _freeze(rig.population.q_network.state_dict())
                trace, _ = run_steps(rig, patch, ticks=3, perturb=changed, scope="shared", peer_end_tick=2 if changed else None)
                final = _freeze(rig.population.q_network.state_dict())
                assert (rig.population.training_step_counter > 0) == q_updates
                assert (initial != final) == q_updates
                bank = rig.runtime.snapshot_world(world_id=TARGET)
                native = bank["backend"]
                assert not native["optimizer"]["state"]
                output.append((trace, native, final))
    left, right = output
    assert [x["inputs"] for x in left[0]] == [x["inputs"] for x in right[0]]
    assert [x["state"]["physical"] for x in left[0]] == [x["state"]["physical"] for x in right[0]]
    assert [x["raw"] for x in left[0]] != [x["raw"] for x in right[0]]
    assert left[1]["reward_rms_mean"] != right[1]["reward_rms_mean"]
    assert (left[2] != right[2]) == q_updates
    assert left[1]["predictor_network"].keys() == right[1]["predictor_network"].keys()
    assert _freeze(left[1]["predictor_network"]) == _freeze(right[1]["predictor_network"])


def test_count_lru_anneal_and_idle_worlds_are_private(monkeypatch, tmp_path):
    universe = compile_population(tmp_path, len(IDS))
    selected = universe.get_level("L0_test")
    count = resolve_exploration_policy(
        declare_intrinsic("count_based", scope="per_world", max_entries=2),
        behaviour=selected.learner.behaviour,
        worlds=selected.run.identity.worlds,
        progress_measure="episode_length",
        progress_better="higher",
    )
    adaptive = resolve_exploration_policy(
        declare_intrinsic("adaptive_rnd", scope="per_world", target=3.0),
        behaviour=selected.learner.behaviour,
        worlds=selected.run.identity.worlds,
        progress_measure="episode_length",
        progress_better="higher",
    )
    samples = []
    with torch.random.fork_rng(devices=[]):
        for changed in (False, True):
            count_rig = make_rig(universe, IDS, "count_based", "per_world", q_updates=False, selected=count)
            with monkeypatch.context() as patch:
                trace, _ = run_steps(
                    count_rig,
                    patch,
                    ticks=5,
                    perturb=changed,
                    scope="per_world",
                    peer_end_tick=None if changed else 2,
                    idle_retry=True,
                )
            target = local_bank(count_rig, TARGET)["backend"]["backend"]
            peer = local_bank(count_rig, IDS[0])["backend"]["backend"]
            assert max(target["counts"].values()) >= 2
            adaptive_rig = make_rig(universe, IDS, "adaptive_rnd", "per_world", q_updates=False, selected=adaptive, episodes=12)
            arena = []
            peer_history = []
            for episode in range(11):
                if episode:
                    adaptive_rig.enter(episode)
                with monkeypatch.context() as patch:
                    steps, _ = run_steps(
                        adaptive_rig,
                        patch,
                        ticks=5,
                        perturb=changed,
                        scope="per_world",
                        peer_end_tick=None if changed else 2,
                        idle_retry=True,
                    )
                outcomes = adaptive_rig.complete(at_horizon=True)
                assert {o.world_id for o in outcomes} == set(IDS)
                arena.append((steps, local_bank(adaptive_rig, TARGET)))
                peer_history.append(local_bank(adaptive_rig, IDS[0])["backend"]["backend"])
            samples.append((trace, target, peer, arena, peer_history))
    left, right = samples
    assert left[0] == right[0] and left[1] == right[1]
    assert left[2]["eviction_count"] != right[2]["eviction_count"]
    assert left[3] == right[3]
    endings = [sample[4][-1] for sample in samples]
    completion = [(item["measure_history"], item["target"], item["current_intrinsic_weight"]) for item in endings]
    assert endings[0]["current_intrinsic_weight"] != endings[1]["current_intrinsic_weight"], completion
    target_weight = left[3][-1][1]["backend"]["backend"]["current_intrinsic_weight"]
    assert target_weight < adaptive.initial_intrinsic_weight
    print(
        "count evictions",
        left[2]["eviction_count"],
        right[2]["eviction_count"],
        "peer completion",
        completion,
        "target weight",
        target_weight,
    )


@pytest.mark.parametrize("family", ("rnd", "icm"))
def test_private_updates_after_world_owned_delayed_draw(tmp_path, monkeypatch, family):
    original = compile_population(tmp_path, len(IDS), aspatial=True, items=True, delayed=True)
    moved = (IDS[0], IDS[1], IDS[3], TARGET, *IDS[4:], "spectator")
    expanded = compile_population(tmp_path, len(moved), aspatial=True, items=True, delayed=True)
    # 32 hidden units: at the shared fixture's 8, ICM's encoder can be inactive on every row the draw
    # changes, so its losses (and the optimizer state compared below) coincide by initialisation.
    drive = declare_intrinsic(family, scope="per_world", target=0.0, max_entries=4, hidden_dim=32)
    selected = resolve_exploration_policy(
        drive,
        behaviour=original.get_level("L0_test").learner.behaviour,
        worlds=2,
        progress_measure="episode_length",
        progress_better="higher",
    )
    samples = []
    with torch.random.fork_rng(devices=[]):
        for universe, roster, active in ((original, IDS, True), (expanded, moved, True), (expanded, moved, False)):
            with monkeypatch.context() as patch:
                rig = make_rig(universe, roster, family, "per_world", q_updates=True, selected=selected)
                env = rig.env
                row = roster.index(TARGET)
                mgr = env.effect_manager
                for lane in range(len(roster)):
                    if lane != row or active:
                        effect = mgr.spawn_effect("ate_food", lane, 1.0, env.global_tick, vfs_registry=env.vfs_registry, world=lane)
                        assert effect is not None and not effect.observable
                assert len(env.item_manager.items_in_world(row)) == 1
                before = local_bank(rig, TARGET)
                assert row not in mgr.streams.world_rngs, "scheduling for a fixed delay must not draw"
                trace, _ = run_steps(rig, patch, ticks=5, perturb=roster == moved, scope="per_world", peer_end_tick=None, items=True)
                after = local_bank(rig, TARGET)
                assert after["future_service_counters"]["optimizer_updates"] == 2
                assert after["future_service_counters"]["admitted_rows"] == rig.population.training_step_counter == 5
                backend = after["backend"]["backend"]
                assert backend["optimizer"]["state"] and backend["optimizer"] != before["backend"]["backend"]["optimizer"]
                if active:
                    target_effect = trace[0]["state"]["effects"]["effects_in_world"][0]
                    assert target_effect["world"] == target_effect["target_entity_id"] == TARGET
                    pending = trace[0]["state"]["effects"]["scheduled"]
                    assert len(pending) == 1 and pending[0][0] == 2
                    command = pending[0][1]
                    assert command["entity_id"] == TARGET and command["effect_instance"] == target_effect["instance_id"]
                    assert command["context_overrides"]["effect"] == target_effect
                    assert trace[1]["state"]["effects"]["scheduled"] and not trace[2]["state"]["effects"]["scheduled"]
                    assert trace[1]["state"]["effects"]["rng"] is None
                    after_draw = trace[2]["state"]["effects"]
                    assert after_draw["rng"]["state"] == TensorReading.capture(mgr.streams.world_rngs[row].get_state())
                    assert after_draw["command_cursors"]["tick"] == 2
                    assert len(trace[1]["state"]["effects"]["effects_in_world"]) == 1
                else:
                    assert all(not entry["state"]["effects"]["scheduled"] for entry in trace)
                    assert row not in mgr.streams.world_rngs
                samples.append((trace, before, after))
    baseline, shifted, no_draw = samples
    assert baseline[1:] == shifted[1:]
    assert not any(difference(a, b) for a, b in zip(baseline[0], shifted[0], strict=True))
    assert no_draw[1] == shifted[1]
    assert no_draw[0][0]["inputs"] == shifted[0][0]["inputs"]
    assert no_draw[0][2]["state"]["physical"]["meters"] != shifted[0][2]["state"]["physical"]["meters"]
    assert no_draw[2]["backend"]["backend"]["optimizer"] != shifted[2]["backend"]["backend"]["optimizer"]
    learned = ("predictor_network",) if family == "rnd" else ("encoder", "forward_model", "inverse_model")
    assert any(no_draw[2]["backend"]["backend"][name] != shifted[2]["backend"]["backend"][name] for name in learned)
