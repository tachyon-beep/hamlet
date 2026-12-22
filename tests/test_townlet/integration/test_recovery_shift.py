"""Follow a declared Schoolyard decision through placement, training, storage and evaluation."""

from __future__ import annotations

import shutil
from pathlib import Path

import lz4.frame
import msgpack
import pytest
import torch

from tests.test_townlet.helpers.checkpoint_publication import (
    assert_checkpoint_equal,
    assert_trainable_transfer,
    train_to_boundary,
    transfer_encoder,
)
from tests.test_townlet.helpers.manual_episode import create_world_environment, start_manual_episode
from tests.test_townlet.helpers.transactions import transaction_pack
from tests.test_townlet.regressions.test_uac_authored_world_rules import edit
from townlet.demo.database import DemoDatabase
from townlet.demo.policy_evaluation import evaluate_policy
from townlet.demo.runner import DemoRunner
from townlet.environment.interaction import interaction_record
from townlet.training.checkpoint_utils import load_checkpoint_for_mode
from townlet.training.load_modes import select_latest_checkpoint
from townlet.training.replay_buffer import ReplayBuffer
from townlet.training.replay_contract import FlatReplayRequest, UniformReplayPolicy
from townlet.training.reward_evidence import RewardLayout
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.compilers.terminals import event_record


def schoolyard_shift(pack: Path) -> Path:
    """Both offers open together. The pack alone selects an interrupted shift and a fresh start."""
    source = Path(__file__).resolve().parents[3] / "openspec/recovery/examples/schoolyard"
    shutil.copytree(source, pack, ignore=shutil.ignore_patterns(".compiled"))
    with edit(pack / "groups.yaml") as doc:
        money = next(member for member in doc["groups"]["groups"][0]["members"] if member["id"] == "money")
        money["initial_value"] = 20.0
    with edit(pack / "levels/L0/level.yaml") as doc:
        doc["run"]["identity"].update(episodes=2, worlds=1)
        doc["run"]["envelope"].update(
            checkpoint_interval=1,
            recording={
                "output_dir": "recordings",
                "max_queue_size": 100,
                "lane": 0,
                "compression": "lz4",
                "criteria": {"periodic": {"interval": 1}},
            },
        )
        doc["level"]["episode"]["time_limit"] = 10
        doc["level"]["enabled_actions"]["custom"] = ["INTERACT", "WAIT"]
        doc["arena"]["placement"]["affordances"] = {name: {"type": "fixed", "at": [1, 1]} for name in ("Job", "Bed")}
        doc["arena"]["spawn"] = {"type": "fixed", "at": [1, 1]}
    with edit(pack / "world.yaml") as doc:
        doc["actions"]["custom_actions"] = [
            {
                "name": "WAIT",
                "when": "tick == 2 or tick == 3",
                "source_affordance": None,
                "writes": [],
                "commands": [],
                "description": "Pause during the closure",
            }
        ]
        job, bed = doc["affordances"]["affordances"]
        for offer in (job, bed):
            offer["available_when"] = "tick < 2 or tick >= 4"
        job.update(
            interaction_type="multi_tick",
            duration_ticks=3,
            interactions={
                "on_start": [{"modify": "money", "value": "money - 2.0"}],
                "per_tick": [{"modify": "money", "value": "money - 1.0"}],
                "on_completion": [{"modify": "money", "value": "money + 10.0"}],
            },
        )
        doc["rules"]["rules"].append(
            {
                "id": "refund",
                "phase": "after_interactions",
                "condition": 'interrupted("Job")',
                "priority": None,
                "writes": [
                    {
                        "variable_id": "money",
                        "expression": "money + 2.0",
                        "composition": "overwrite",
                        "condition": None,
                        "priority": None,
                        "phase": None,
                        "clamp": None,
                        "telemetry_label": None,
                    }
                ],
            }
        )
        doc["terminals"]["conditions"].append({"id": "shift_end", "when": "money >= 23.0"})
        doc["terminals"]["stops"].append("shift_end")
    with edit(pack / "learning.yaml") as doc:
        doc["drive"].update(
            novelty="live",
            delivery="min(combined, 2.0)",
            extrinsic=[
                {"id": "work", "kind": "step", "eligibility": "live", "when": 'completed("Job")', "value": "2.0", "weight": "1.0"},
            ],
        )
        learner = doc["learner"]
        learner["intrinsic"] = {
            "strategy": "count_based",
            "scope": "shared",
            "base_weight": 1.0,
            "weight": "1.0",
            "initial_weight": 1.0,
            "count_config": {"quantization_width": 0.5, "max_entries": 1000},
        }
        learner["replay"].update(capacity=32, batch_size=2, min_size=2)
        learner["update"]["train_frequency"] = 1
    return pack


def _train(pack, root, episodes):
    with DemoRunner(
        config_dir=pack, db_path=root / "run.db", checkpoint_dir=root / "saves", level_name="L0", max_episodes=episodes
    ) as runner:
        runner.run()
        run_id = runner.training_run.run_id
        latest = select_latest_checkpoint(runner.checkpoint_dir, run_id=run_id)
        assert latest is not None and latest.next_episode == episodes
        checkpoint = load_checkpoint_for_mode(latest.path, source_run_id=run_id, requested_mode="learned_fresh_episode")
        assert runner.result is not None
        receipt = runner.result.to_dict()
        with DemoDatabase(root / "run.db") as database:
            recordings = database.list_scoped_recordings(run_id=run_id, lane=0)
        assert len(recordings) == episodes
        recording = next(r for r in recordings if r["episode_id"] == episodes - 1)
        data = (runner.recordings_root / recording["file_path"]).read_bytes()
        return latest.path, receipt, checkpoint, msgpack.unpackb(lz4.frame.decompress(data), raw=False)


def _check_shift(decoded, sequence):
    meta = decoded["metadata"]
    assert meta["affordance_layout"] == {"Job": [1, 1], "Bed": [1, 1]}
    assert meta["live_transitions"] == 7 and meta["terminal_id"] == "shift_end"
    assert meta["completion_reason"] == "authored_terminal"
    assert meta["measurements"]["measures"] == {"saved": 0, "ticks": 7}
    assert meta["measurements"]["aggregates"]["saved"] == {"value": 0, "samples": 1, "excluded": 0}
    frames = decoded["steps"]
    money = meta["state_names"].index("money")
    assert [row["state"][money] for row in frames] == [17, 16, 18, 18, 15, 14, 23]
    for tick, frame in enumerate(frames):
        working = tick not in (2, 3)
        finished = tick == 6
        assert frame["step"] == tick and frame["position"] == [1, 1]
        assert frame["interaction"] == {
            "resolved": "Job" if working else None,
            "completed": finished,
            "interrupted": "Job" if tick == 2 else None,
            "elapsed_ticks": [1, 2, 0, 0, 1, 2, 3][tick],
        }
        assert frame["events"] == {
            "actor": 0,
            "decision_tick": tick,
            "tick": tick + 1,
            "world_id": "w0",
            "world_episode_seq": sequence,
            "matched": ["shift_end"] if finished else [],
            "terminal_id": "shift_end" if finished else None,
        }
        assert frame["action_masks"][frame["action"]] and sum(frame["action_masks"]) == 1
        successor = frame["successor_action_masks"]
        if finished:
            assert not any(successor)
        else:
            assert successor == frames[tick + 1]["action_masks"]
        assert frame["done"] == finished
        assert frame["extrinsic_reward"] == (2 if finished else 0)
    final = frames[-1]
    assert final["reward_inputs"]["terms"] == [
        {"id": "work", "ledger": "extrinsic", "value": 2, "weight": 1, "contribution": 2, "fired": True}
    ]
    assert final["reward_inputs"]["novelty"]["raw"] == final["intrinsic_reward"] > 0
    assert final["reward_inputs"]["subtotal"] > 2
    assert final["adjustment_reward"] == 2 - final["reward_inputs"]["subtotal"]
    assert final["reward"] == 2
    return frames


def _check_replay(layout, checkpoint, frames):
    wire = checkpoint["population_state"]["replay_buffer"]
    assert wire["reward_layout"] == layout.describe()
    assert wire["size"] == len(frames)
    replay = ReplayBuffer(capacity=32, device=torch.device("cpu"), reward_layout=layout)
    replay.load_from_serialized(wire, lineage=None)
    request = FlatReplayRequest(len(frames), len(frames), UniformReplayPolicy(type="uniform"))
    batch = replay.sample_batch(request, lineage=None)
    work = layout.term(batch.reward_evidence, "work")
    parts = layout.components(batch.reward_evidence, batch.rewards)
    assert sorted(batch.sampling.indices) == list(range(len(frames)))
    for row, index in enumerate(batch.sampling.indices):
        recorded = frames[index]
        assert batch.actions[row].item() == recorded["action"]
        assert batch.dones[row].item() == recorded["done"]
        assert batch.next_action_masks[row].tolist() == recorded["successor_action_masks"]
        assert batch.rewards[row].item() == recorded["reward"]
        assert work["fired"][row].item() == recorded["interaction"]["completed"]
        assert work["values"][row].item() == work["terms"][row].item() == recorded["extrinsic_reward"]
        assert parts["subtotal"][row].item() == recorded["reward_inputs"]["subtotal"]
        for name in ("intrinsic", "extrinsic", "shaping", "adjustment", "composition"):
            assert parts[name][row].item() == recorded[name + "_reward"]


def test_job_and_bed_share_a_square_through_resume(tmp_path):
    pack = schoolyard_shift(tmp_path / "pack")
    _, first, checkpoint, decoded = _train(pack, tmp_path / "run", 1)
    layout = RewardLayout.compile(UniverseCompiler().compile(pack).get_level("L0").reward_program)
    initial = _check_shift(decoded, 1)
    _check_replay(layout, checkpoint, initial)
    assert first["retained"]["eligible_transitions"] == 7 and first["retained"]["optimizer_updates"] == 6

    path, second, restored, last = _train(pack, tmp_path / "run", 2)
    _check_replay(layout, restored, initial + _check_shift(last, 2))
    assert second["starting"] == first["lifetime"]
    assert second["lifetime"]["eligible_transitions"] == 14 and second["lifetime"]["optimizer_updates"] == 13
    _, whole, uninterrupted, control = _train(pack, tmp_path / "whole", 2)
    assert second["lifetime"] == whole["lifetime"]
    assert last["steps"] == control["steps"]
    for field in ("replay_buffer", "optimizer", "q_network", "target_network", "clock_ledger", "exploration_state"):
        assert_checkpoint_equal(restored["population_state"][field], uninterrupted["population_state"][field], field)
    assert_checkpoint_equal(restored["vfs_random_state"], uninterrupted["vfs_random_state"])

    report = evaluate_policy(config=pack, level="L0", checkpoint=path, episodes=1, overrides={})
    assert report["training"]["lifetime"] == second["lifetime"]
    assert report["summary"]["samples"] == 2 and report["summary"]["mean_live_transitions"] == 7
    assert report["summary"]["mean_metric_reward"] == 2
    assert report["episode_measures"][0]["measures"]["saved"] == {"value": 0, "samples": 2, "excluded": 0}
    assert {record["world_id"] for record in report["worlds"]} == {"eval0", "eval1"}
    for record in report["worlds"]:
        assert record["terminal_id"] == "shift_end"
        assert record["reward_terms"]["extrinsic"] == {"work": 2}
        assert record["reward_components"]["adjustment"] < 0


def _play_lanes(universe, worlds, case, *, change_peer, device):
    env = create_world_environment(universe, level="L0", worlds=worlds, device=device)
    observation, step = start_manual_episode(env)
    values = ("money", "tiredness") if case == "shift" else ("amount", "handled_amount", "alerted", "fatigue")
    lanes = {name: [observation[lane].tolist()] for lane, name in enumerate(worlds)}
    for tick in range(7 if case == "shift" else 32):
        entry = env.get_action_masks().clone()
        if case == "shift":
            selected = "WAIT" if tick in (2, 3) else "INTERACT"
            other = "WAIT"
        else:
            selected, other = "SILENT", "ALERT"
        actions = [env.action_ids[other if change_peer and name == "peer" else selected] for name in worlds]
        assert all(entry[i, action] for i, action in enumerate(actions))
        result = step(torch.tensor(actions, device=env.device))
        snapshot = [env.vfs_registry.get(key, reader="engine").tolist() for key in values]
        for i, name in enumerate(worlds):
            info = result.info
            lanes[name].append(
                (
                    tuple(column[i] for column in snapshot),
                    event_record(info["events"], i),
                    interaction_record(info["interaction"], i),
                    result.observations[i].tolist(),
                    entry[i].tolist(),
                    info["successor_action_masks"][i].tolist(),
                    result.rewards[i].item(),
                    result.dones[i].item(),
                )
            )
    return lanes


@pytest.mark.parametrize("case", ["shift", "amount", "flag"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))])
def test_world_reads_and_payments_survive_reload_world_order_and_a_different_neighbour(tmp_path, case, device):
    if case == "shift":
        pack = schoolyard_shift(tmp_path / "pack")
        with edit(pack / "levels/L0/level.yaml") as data:
            data["run"]["identity"]["worlds"] = 2
        with edit(pack / "world.yaml") as data:
            # Permit the second worker to wait through both openings in its own world.
            data["actions"]["custom_actions"][0]["when"] = "true"
        with edit(pack / "learning.yaml") as data:
            data["learner"]["intrinsic"]["scope"] = "per_world"
    else:
        pack = transaction_pack(tmp_path / "pack", worlds=2, information=case)
    fresh = UniverseCompiler().compile(pack, use_cache=False)
    worlds = ("focus", "peer")
    reference = _play_lanes(fresh, worlds, case, change_peer=False, device=device)
    cached = UniverseCompiler().compile(pack, use_cache=True)
    restored = CompiledUniverse.from_dict(fresh.to_dict())
    assert _play_lanes(cached, worlds[::-1], case, change_peer=False, device=device) == reference
    changed = _play_lanes(restored, worlds[::-1], case, change_peer=True, device=device)
    assert changed["focus"] == reference["focus"]
    assert changed["peer"] != reference["peer"]
    if case == "shift":
        assert reference["focus"][-1][0][0] == 23
        assert reference["focus"][-1][1]["terminal_id"] == "shift_end"
        assert reference["focus"][-1][2]["completed"]
        assert changed["peer"][-1][0][0] == 20
    else:

        def draws(lane):
            return [row[0][0] for row in lane[1:]]

        assert draws(changed["focus"]) != draws(changed["peer"])
        assert draws(changed["peer"]) == draws(reference["peer"])


@pytest.mark.parametrize("case", ["shift", "amount", "flag"])
def test_compatible_transfer_of_the_shared_experiments_can_continue_training(tmp_path, case):
    pack = schoolyard_shift(tmp_path / "pack") if case == "shift" else transaction_pack(tmp_path / "pack", information=case)
    with edit(pack / "learning.yaml") as data:
        data["brain"]["encoder"] = transfer_encoder()
    donor = tmp_path / "donor"
    path, source = train_to_boundary(pack, "L0", donor, 1)
    assert source["population_state"]["clock_ledger"]["optimizer_updates"] > 0
    assert_trainable_transfer(pack, "L0", tmp_path / "student", donor, path, source)
