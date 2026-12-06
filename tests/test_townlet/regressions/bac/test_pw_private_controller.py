"""C09 controller inputs and physical application on an accepted CPU population."""

import json
import random
import shutil
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import yaml

from tests.test_townlet.fixtures.bac_curiosity.world_snapshot import SnapshotInventory, StepReading, capture_world_snapshot
from tests.test_townlet.regressions.bac.test_parent_intrinsic_handoff import policy
from tests.test_townlet.regressions.fixtures.training_parent import make_configured_parent
from townlet.universe.compiler import UniverseCompiler


@pytest.fixture(scope="module")
def controller_profile(tmp_path_factory):
    path = tmp_path_factory.mktemp("pw15") / "episode_lanes"
    shutil.copytree(Path("configs/test/episode_lanes"), path, ignore=shutil.ignore_patterns(".compiled"))
    level = path / "levels/L0_test"
    bars = yaml.safe_load((level / "bars.yaml").read_text())
    energy = next(row for row in bars["bars"]["meters"] if row["name"] == "energy")
    energy["depletion"]["passive"] = 0.1
    (level / "bars.yaml").write_text(yaml.safe_dump(bars))
    doc = yaml.safe_load((level / "run.yaml").read_text())
    doc["run"]["identity"]["worlds"] = 3
    (level / "run.yaml").write_text(yaml.safe_dump(doc))
    return UniverseCompiler().compile(path, primary_level="L0_test", use_cache=False)


def controller_parent(profile, worlds, train_frequency):
    return make_configured_parent(
        profile,
        worlds,
        policy(profile, "rnd", "per_world"),
        train_frequency=train_frequency,
        batch_size=2,
        sequence_length=1,
        max_grad_norm=10.0,
        max_episodes=5,
        horizon=6,
        min_transitions=2,
    )


@pytest.mark.parametrize("enabled", [False, True])
def test_private_curiosity_with_real_shared_q_updates_and_fixed_controls(controller_profile, enabled, record_property):
    worlds = ("target", "peer", "witness")
    inventory = SnapshotInventory(items=False, effects=True, history=False, curiosity_scope="per_world", ema_keys=frozenset())

    def trial(peer_end):
        torch.manual_seed(627)
        rig = controller_parent(controller_profile, worlds, 1 if enabled else 100)
        pop, env = rig.population, rig.env
        same, step, service = pop._same_replay_state, env.step, pop.exploration.admit_and_service

        def native(world):
            return rig.bank.snapshot_world(world_id=world)

        rig.enter(batch=0, planned_horizon=6)
        accepted = rig.record.accepted
        assert tuple(accepted.world_ids) == worlds
        initial = native("target")["backend"]
        peer_start = native("peer")["backend"]["backend"]["predictor_network"]
        q_start = {k: v.clone() for k, v in pop.q_network.state_dict().items()}
        trace, private, logits = [], [], []
        finish = (5, peer_end, 6)

        def actions(q_values, agent_states, action_masks, *, draws):
            live = (~env.dones).nonzero().flatten().tolist()
            if 0 in live:
                logits.append(q_values[live.index(0)].detach().clone())
            chosen = torch.tensor([env.action_ids["END_LANE" if tick == finish[i] else "WAIT"] for i in live])
            assert action_masks[torch.arange(len(live)), chosen].all()
            return chosen

        def physics(actions, *, vector_step):
            result = step(actions, vector_step=vector_step)
            reading = StepReading.capture(env, result)
            assert reading._accepted is accepted and reading.tick == tick and reading.bound_world_ids == worlds
            info = result[3]
            assert info["active_on_entry"].tolist() == [tick <= end for end in finish]
            assert info["newly_terminal"].tolist() == [tick == end for end in finish]
            snap = capture_world_snapshot(env, row=0, step_result=reading, world_ids=worlds, inventory=inventory)
            assert snap.world_id == worlds[0]
            ctx, rewards = info["intrinsic_transition"].context, info["reward_components"]
            if tick <= finish[0]:
                assert ctx.actions[0].item() == env.action_ids["END_LANE" if tick == finish[0] else "WAIT"]
            inputs = (ctx.predecessor[0].clone(), ctx.actions[0].item(), ctx.successor[0].clone())
            outputs = [rewards[k][0].item() for k in ("provider_intrinsic_raw", "runtime_intrinsic_scale", "intrinsic")]
            trace.append((inputs, outputs, result[1][0].item(), snap.owned))
            return result

        def guarded_service(**kwargs):
            ambient = (random.getstate(), np.random.get_state(), torch.get_rng_state())
            result = service(**kwargs)
            assert same(ambient, (random.getstate(), np.random.get_state(), torch.get_rng_state()))
            return result

        with (
            patch.object(env, "step", physics),
            patch.object(rig.runtime, "select_actions", actions),
            patch.object(pop.exploration, "admit_and_service", guarded_service),
        ):
            for tick in range(1, 7):
                pop.step_population(env)
                local = native("target")
                private.append((local["backend"], local["cursor"], local["phase_cache"], local["future_service_counters"]))
                for world, end in zip(worlds, finish, strict=True):
                    counts = native(world)["future_service_counters"]
                    admitted = min(tick, end)
                    balance = (counts["admitted_rows"], counts["consumed_rows"], counts["pending_rows"])
                    assert balance == (admitted, admitted // 2 * 2, admitted % 2)
                    assert counts["optimizer_updates"] == admitted // 2 and not counts["dropped_rows"]
                if tick > finish[0]:
                    assert same(private[-1], private[finish[0] - 1])
        peer = native("peer")
        assert not same(peer_start, peer["backend"]["backend"]["predictor_network"])
        events = rig.complete()
        assert sorted((e.world_id, e.outcome.survival_time) for e in events) == sorted(zip(worlds, finish, strict=True))
        before = native("target")
        learned, prior = before["backend"]["backend"], initial["backend"]
        assert not same(learned["predictor_network"], prior["predictor_network"]) and same(learned["fixed_network"], prior["fixed_network"])
        assert learned["reward_rms_count"] > prior["reward_rms_count"]
        assert any(m["exp_avg"].count_nonzero() and m["exp_avg_sq"].count_nonzero() for m in learned["optimizer"]["state"].values())
        q_final = pop.q_network.state_dict()
        assert (not same(q_start, q_final)) == enabled and (pop.training_step_counter > 0) == enabled
        assert bool(pop.optimizer.state) == enabled
        if enabled:
            assert any(m["exp_avg"].count_nonzero() and m["exp_avg_sq"].count_nonzero() for m in pop.optimizer.state.values())
        rig.enter(batch=1, planned_horizon=6)
        reset = native("target")
        assert same(reset["backend"], before["backend"]) and reset["future_service_counters"] == before["future_service_counters"]
        assert reset["cursor"]["accepted_episode_seq"] == accepted.world_episode_seqs[0] + 1
        assert not reset["cursor"]["eligible_seq"] and not reset["phase_cache"]
        sample = dict(q_updates=pop.training_step_counter, target=private[-1][-1], peer=peer["future_service_counters"])
        sample.update(target_final_eligible_q=logits[-1].tolist())
        sample.update(raw_scale_intrinsic=[row[1] for row in trace], canonical=[row[2] for row in trace], owned=list(trace[0][3]))
        record_property(f"peer_{peer_end}", json.dumps(sample))
        return same, (initial, q_start), trace, private, q_final, logits

    with torch.random.fork_rng(devices=[]):
        same, initial, trace, private, q_final, logits = trial(2)
        _, initial_late, late, private_late, q_late, logits_late = trial(5)
        assert same(initial, initial_late) and same(trace, late) and same(private, private_late)
        assert (not same(q_final, q_late)) == enabled
        assert (not same(logits, logits_late)) == enabled
