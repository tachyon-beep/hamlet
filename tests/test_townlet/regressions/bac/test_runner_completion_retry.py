"""Genuine DemoRunner boundary interruptions on two authored worlds."""

import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from tests.test_townlet.regressions.bac.test_exploration_routing import _pack, _run
from townlet.demo.database import OWNED_BATCH_PREFIX
from townlet.demo.runner import DemoRunner
from townlet.population.vectorized import VectorizedPopulation


def test_resume_rejects_retired_completion_on_a_nonzero_lane(tmp_path):
    pack = pack_for(tmp_path, episodes=2)
    output = tmp_path / "receiver"
    _run(pack, output, budget=None, episodes=1)
    db = output / "run.db"
    key = f"{OWNED_BATCH_PREFIX}0"
    with closing(sqlite3.connect(db)) as connection:
        contents = connection.execute("SELECT value FROM system_state WHERE key=?", (key,)).fetchone()[0]
        batch = json.loads(contents)
        assert len(batch["lanes"]) == 2
        batch["lanes"][1]["completion_reason"] = "checkpoint"
        connection.execute("UPDATE system_state SET value=? WHERE key=?", (json.dumps(batch), key))
        connection.commit()
    before = db.read_bytes()
    with pytest.raises(ValueError, match="completion reason.*checkpoint"):
        _run(pack, output, budget=None, episodes=2)
    assert db.read_bytes() == before


class BoundaryInterruptionError(RuntimeError):
    pass


def stored_state(value):
    def encode(item):
        if isinstance(item, bytes):
            return item.hex()
        return item.tolist()

    return json.dumps(value, default=encode, sort_keys=True)


def pack_for(tmp_path, episodes):
    return _pack(tmp_path, "feedforward", "adaptive_rnd", 0.8, 0.25, adaptive_pressure=True, episodes=episodes)


@pytest.mark.parametrize("side", ["before", "after"])
@pytest.mark.parametrize(
    "component,operation",
    [
        ("env", "freeze_episode_close"),
        ("curriculum", "commit_prepared_episode_outcomes"),
        ("exploration", "commit_completion"),
        ("population", "commit_episode_outcomes"),
        ("population", "sync_exploration_metrics"),
        ("env", "close_episode"),
        ("boundary_authority", "completed"),
        ("env", "install_boundary_release"),
        ("runner", "_capture_native_boundary"),
    ],
)
def test_equal_completion_recovers_each_sink(tmp_path, monkeypatch, component, operation, side):
    native = DemoRunner._complete_training_episode
    cuts = []

    def complete(runner):
        owner = runner if component == "runner" else getattr(runner, component)
        sink = getattr(owner, operation)

        effects = []

        def real_effect(*args, **kwargs):
            receipt = sink(*args, **kwargs)
            effects.append(receipt)
            return receipt

        monkeypatch.setattr(owner, operation, real_effect)

        def interrupt(*args, **kwargs):
            with pytest.raises(RuntimeError, match="already in progress"):
                native(runner)
            if side == "after":
                real_effect(*args, **kwargs)
            raise BoundaryInterruptionError(operation)

        with monkeypatch.context() as patch:
            patch.setattr(owner, operation, interrupt)
            with pytest.raises(BoundaryInterruptionError):
                native(runner)
        group = runner.boundary_work
        handles = [group[key] for key in ("accepted", "bank_prepared", "curriculum_prepared", "close")]
        with monkeypatch.context() as patch:
            patch.setattr(runner, "accepted_episode", runner.boundary_release)
            with pytest.raises(ValueError, match="Changed episode completion retry"):
                native(runner)
        native(runner)
        assert runner.boundary_work is group
        assert all(group[key] is h for key, h in zip(("accepted", "bank_prepared", "curriculum_prepared", "close"), handles, strict=True))
        assert runner.population.clock_ledger.completed_batch_episodes == 1
        assert runner.env.world_phase == "released-completed"
        assert len(runner.curriculum.checkpoint_state()["completion"]["last_commit"]) == 2
        saved = runner._last_native_checkpoint
        assert saved["episode"] == 1
        native(runner)
        assert runner._last_native_checkpoint is saved
        if operation in {"sync_exploration_metrics", "_capture_native_boundary"}:
            assert len(effects) == 1
        if operation in {"commit_completion", "close_episode", "completed", "install_boundary_release"}:
            assert all(receipt is effects[0] for receipt in effects)
        cuts.append(side)

    monkeypatch.setattr(DemoRunner, "_complete_training_episode", complete)
    pack = pack_for(tmp_path, 1)
    if operation == "sync_exploration_metrics":
        path = Path(pack) / "levels/L0_0_minimal/learner.yaml"
        config = yaml.safe_load(path.read_text())
        config["learner"]["behaviour"]["end"] = 1.0
        path.write_text(yaml.safe_dump(config, sort_keys=False))
    _run(pack, tmp_path, budget=None, episodes=1)
    assert cuts == [side]


def test_later_completion_sink_refusal_leaves_all_owners_unchanged(tmp_path, monkeypatch):
    native = DemoRunner._complete_training_episode
    original = VectorizedPopulation.completed_outcomes.fget
    verified = []

    def changed(pop):
        events = original(pop)
        last = events[-1]
        return (*events[:-1], replace(last, reward_total=last.reward_total + 0.25, reward_extrinsic=last.reward_extrinsic + 0.25))

    def complete(runner):
        def snapshot():
            return (
                runner.env.world_phase,
                stored_state(runner.curriculum.checkpoint_state()["completion"]),
                runner.population.clock_ledger,
                runner.population._checkpoint_revision,
                stored_state(runner.curiosity_bank.checkpoint_state()),
                runner.exploration.epsilon,
                runner.exploration.checkpoint_state()["cadence"],
                runner._last_native_checkpoint["episode"],
            )

        before = snapshot()
        with monkeypatch.context() as patch:
            patch.setattr(VectorizedPopulation, "completed_outcomes", property(changed))
            with pytest.raises((RuntimeError, ValueError)):
                native(runner)
        assert before == snapshot()
        native(runner)
        committed = snapshot()
        with monkeypatch.context() as patch:
            patch.setattr(VectorizedPopulation, "completed_outcomes", property(changed))
            with pytest.raises(ValueError, match="Changed episode completion retry"):
                native(runner)
        assert committed == snapshot()
        verified.append(runner.env.world_phase)

    monkeypatch.setattr(DemoRunner, "_complete_training_episode", complete)
    _run(pack_for(tmp_path, 1), tmp_path, budget=None, episodes=1)
    assert verified == ["released-completed"]


def run_ten_step_curriculum(tmp_path, monkeypatch, episodes):
    pack = pack_for(tmp_path, episodes)
    file = Path(pack) / "levels/L0_0_minimal/level.yaml"
    config = yaml.safe_load(file.read_text())
    config["level"]["episode"]["time_limit"] = 10
    file.write_text(yaml.safe_dump(config, sort_keys=False))
    native = DemoRunner._complete_training_episode
    batches = []

    def complete(runner):
        events = runner.population.completed_outcomes
        assert len(events) == 2 and all(e.outcome.survival_time == e.planned_horizon == 10 for e in events)
        assert all(e.outcome.reason == "cap" for e in events)
        native(runner)
        state = runner.curriculum.checkpoint_state()
        # The retained receipts are this batch's alone, however many episodes ran.
        assert [row["identity"] for row in state["completion"]["last_commit"]] == [(runner.current_episode, 0), (runner.current_episode, 1)]
        stages = [runner.curriculum.get_stage_info(i)["current_stage"] for i in range(2)]
        metrics = state["completion"]["metrics"]
        assert all(m["measure_value"] == 10.0 for m in metrics)
        assert [m["previous_value"] for m in metrics] == [10.0 if runner.current_episode else None] * 2
        batches.append((stages, [lane["measure_total"] for lane in state["completion"]["lanes"]]))
        native(runner)
        assert stored_state(runner.curriculum.checkpoint_state()) == stored_state(state)

    monkeypatch.setattr(DemoRunner, "_complete_training_episode", complete)
    _run(pack, tmp_path, budget=None, episodes=episodes)
    assert batches == [([0, 0], [10 * (n + 1)] * 2) for n in range(episodes)]


def test_final_episode_publishes_lane_clock(tmp_path, monkeypatch):
    run_ten_step_curriculum(tmp_path, monkeypatch, episodes=1)


@pytest.mark.parametrize("prior", [False, True], ids=["fresh", "already-pending"])
@pytest.mark.parametrize("cut", ["wrong-boundary", "after-close", "after-bank"])
def test_runner_completion_preflight_retains_only_accepted_handles(tmp_path, monkeypatch, prior, cut):
    from townlet.training.episode import freeze_lane_outcome

    native = DemoRunner._complete_training_episode
    checked = []

    def complete(runner):
        bank, runtime, env, pop = runner.curiosity_bank, runner.exploration, runner.env, runner.population
        events = tuple(sorted(pop.completed_outcomes, key=lambda event: event.outcome.agent_idx))
        frozen = tuple(map(freeze_lane_outcome, events))
        content = tuple((item.payload.hex(), item.fingerprint) for item in frozen)
        inputs = dict(
            accepted=runner.accepted_episode,
            boundary_key=runner.current_episode,
            completion_content=content,
            outcomes=events,
            participated_world_ids=tuple(e.world_id for e in events),
        )
        prepare = runtime.prepare_completion
        existing = prepare(**inputs) if prior else None

        def snapshot():
            if prior:
                with pytest.raises(ValueError, match="completion transaction pending"):
                    bank.checkpoint_state()
                bank_data = None
            else:
                bank_data = stored_state(bank.checkpoint_state())
            return (
                bank_data,
                stored_state(runner.curriculum.checkpoint_state()),
                runtime._revision,
                pop.clock_ledger,
                pop._checkpoint_revision,
                runtime.epsilon,
                env.world_phase,
                runner._last_native_checkpoint,
            )

        before = snapshot()
        revision = bank.mutation_revision
        close = env.prepare_episode_close
        handles = []
        closes = []

        def bank_prepare(**kwargs):
            handle = prepare(**kwargs)
            handles.append(handle)
            if cut == "after-bank":
                raise BoundaryInterruptionError(cut)
            return handle

        def env_prepare(**kwargs):
            if cut == "wrong-boundary":
                return close(**(kwargs | {"boundary_key": kwargs["boundary_key"] + 1}))
            handle = close(**kwargs)
            closes.append(handle)
            with pytest.raises(ValueError, match="uncommitted group"):
                env.freeze_episode_close(handle)
            raise BoundaryInterruptionError(cut)

        with monkeypatch.context() as patch:
            patch.setattr(runtime, "prepare_completion", bank_prepare)
            patch.setattr(env, "prepare_episode_close", env_prepare)
            if cut == "wrong-boundary":
                with pytest.raises(ValueError, match="genuinely participated worlds"):
                    native(runner)
            else:
                with pytest.raises(BoundaryInterruptionError, match=cut):
                    native(runner)
        assert len(handles) == 1
        assert not runner.boundary_work
        assert bank.mutation_revision == revision
        assert snapshot() == before
        if prior:
            assert prepare(**inputs) is existing is handles[0]
        else:
            with pytest.raises(ValueError, match="stale completion token"):
                runtime.commit_completion(prepared=handles[0])
            with pytest.raises(ValueError, match="wrong receipt kind"):
                close(
                    accepted=inputs["accepted"],
                    boundary_key=inputs["boundary_key"],
                    completion_content=content,
                    participated_world_ids=inputs["participated_world_ids"],
                    dispositions=handles[0].prepared_receipt,
                )
            assert snapshot() == before
        for stale in closes:
            with pytest.raises(ValueError, match="foreign, stale"):
                env.freeze_episode_close(stale)
        native(runner)
        assert (runner.boundary_work["bank_prepared"] is handles[0]) is prior
        saved = runner._last_native_checkpoint
        native(runner)
        assert runner._last_native_checkpoint is saved and saved["episode"] == 1
        assert pop.clock_ledger.completed_batch_episodes == 1 and env.world_phase == "released-completed"
        checked.append(cut)

    monkeypatch.setattr(DemoRunner, "_complete_training_episode", complete)
    _run(pack_for(tmp_path, 1), tmp_path, budget=None, episodes=1)
    assert checked == [cut]
