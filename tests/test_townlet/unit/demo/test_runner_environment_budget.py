"""DemoRunner contracts for the summed-live-agent transition budget."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from townlet.demo.runner import DemoRunner, decide_live_agent_budget


def test_budget_advances_only_when_whole_vector_step_fits() -> None:
    assert decide_live_agent_budget(completed=0, live_agents=8, budget=16) == (True, 0)
    assert decide_live_agent_budget(completed=8, live_agents=8, budget=16) == (True, 0)
    assert decide_live_agent_budget(completed=16, live_agents=8, budget=16) == (False, 0)


def test_unreachable_remainder_stops_before_overshoot() -> None:
    assert decide_live_agent_budget(completed=15, live_agents=2, budget=16) == (False, 1)


@pytest.mark.parametrize(
    ("completed", "live_agents", "budget"),
    [(-1, 1, 1), (0, 0, 1), (0, 1, 0), (2, 1, 1), (False, 1, 1), (0, True, 1), (0, 1, True)],
)
def test_invalid_budget_state_refuses(completed: int | bool, live_agents: int | bool, budget: int | bool) -> None:
    with pytest.raises(ValueError):
        decide_live_agent_budget(completed=completed, live_agents=live_agents, budget=budget)


def test_runner_stops_before_partial_vector_step(tmp_path: Path) -> None:
    """An eight-agent environment must not take a partial step for budget one."""
    runner = DemoRunner(
        config_dir=Path("configs/test/model_config"),
        db_path=tmp_path / "demo.db",
        checkpoint_dir=tmp_path / "checkpoints",
        max_episodes=1,
        level_name="L0_test",
        max_environment_steps=1,
    )

    runner.run()

    assert runner.completed_live_agent_steps == 0
    assert runner.environment_step_budget_shortfall == 1
    assert runner.environment_step_budget_reached is True
    assert runner.current_episode == 0
    with closing(sqlite3.connect(runner.db_path)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM episodes").fetchone()[0] == 0
    assert runner.population is not None
    assert all(outcome is None for outcome in runner.population.episode_completions)


def test_budget_counter_round_trips_and_prevents_resume_overshoot(tmp_path: Path) -> None:
    checkpoint_dir = tmp_path / "checkpoints"
    first = DemoRunner(
        config_dir=Path("configs/test/model_config"),
        db_path=tmp_path / "first.db",
        checkpoint_dir=checkpoint_dir,
        max_episodes=1,
        level_name="L0_test",
        max_environment_steps=8,
    )
    first.run()
    assert first.completed_live_agent_steps == 8
    with closing(sqlite3.connect(first.db_path)) as connection:
        assert connection.execute(
            "SELECT live_transitions,batch_episode_steps,live_agent_transitions,completion_reason FROM episodes"
        ).fetchall() == [(1, 1, 8, "budget")]
    assert first.population is not None
    assert [(outcome.survival_time, outcome.reason) for outcome in first.population.episode_completions] == [(1, "budget")] * 8

    resumed = DemoRunner(
        config_dir=Path("configs/test/model_config"),
        db_path=first.db_path,
        checkpoint_dir=checkpoint_dir,
        max_episodes=2,
        level_name="L0_test",
        max_environment_steps=8,
    )
    resumed.run()
    assert resumed.training_run.run_id == first.training_run.run_id

    assert resumed.completed_live_agent_steps == 8
    assert resumed.environment_step_budget_shortfall == 0
    assert resumed.environment_step_budget_reached is True
    with closing(sqlite3.connect(resumed.db_path)) as connection:
        assert connection.execute(
            "SELECT live_transitions,batch_episode_steps,live_agent_transitions,completion_reason FROM episodes"
        ).fetchall() == [(1, 1, 8, "budget")]


@pytest.mark.parametrize(
    "budget,status,reason,used,ticks,updates,unused",
    [
        (1, "no_work", "no_fitting_tick", 0, 0, 0, 1),
        (5, "completed", "budget_cut", 4, 1, 0, 1),
        (128, "completed", "budget_reached", 128, 32, 8, 0),
    ],
)
def test_budget_receipt_counters_are_the_accepted_save(tmp_path, budget, status, reason, used, ticks, updates, unused):
    import json

    from tests.test_townlet.helpers.transactions import transaction_pack
    from townlet.training.checkpoint_utils import load_checkpoint_publication

    pack = transaction_pack(tmp_path / "pack", worlds=4, episodes=20, minimum=8)
    with DemoRunner(pack, tmp_path / "demo.db", tmp_path / "checkpoints", max_episodes=1, max_environment_steps=budget) as runner:
        runner.run()
    result = runner.result
    assert (result.status, result.stop_reason) == (status, reason)
    assert result.unused_budget == unused and result.replay_rows == used
    assert result.attempted == result.retained == result.lifetime
    assert result.retained.vector_ticks == ticks and result.retained.eligible_transitions == used
    assert result.retained.optimizer_updates == updates
    assert result.retained.completed_batch_episodes == int(used > 0)
    assert result.opportunity.first_tick_cost == 4
    if not updates:
        assert "warmup" in result.opportunity.limiting_factors
        assert "warmup" in result.diagnosis
    with closing(sqlite3.connect(runner.db_path)) as conn:
        state = dict(conn.execute("SELECT key, value FROM system_state"))
    assert state["training_status"] == status
    assert json.loads(state["training_receipt"]) == result.to_dict()
    ref, saved = load_checkpoint_publication(
        Path(result.checkpoint["path"]), source_run_id=runner.training_run.run_id, requested_mode="inference"
    )
    assert saved["training_evidence"]["stop_reason"] == reason
    assert saved["population_state"]["clock_ledger"] == result.to_dict()["lifetime"]
    assert ref.sha256 == result.checkpoint["sha256"]


def test_inspection_resume_and_exhausted_launch_use_independent_deltas(tmp_path):
    import json

    from tests.test_townlet.helpers.transactions import transaction_pack
    from townlet.training.checkpoint_utils import load_checkpoint_publication

    pack = transaction_pack(tmp_path / "pack", worlds=4, episodes=20, minimum=8)
    db = tmp_path / "demo.db"

    def launch(episodes, budget):
        with DemoRunner(pack, db, tmp_path / "checkpoints", max_episodes=episodes, max_environment_steps=budget) as runner:
            runner.run()
        return runner.result

    fresh = launch(0, None)
    assert fresh.stop_reason == "inspection" and fresh.lifetime.optimizer_updates == 0
    assert fresh.exit_code == 0 and fresh.opportunity.remaining_episodes == 0
    initial = launch(1, 128)
    assert initial.starting.eligible_transitions == 0
    exhausted = launch(2, 128)
    assert exhausted.stop_reason == "budget_already_exhausted" and exhausted.retained.eligible_transitions == 0
    assert exhausted.checkpoint == initial.checkpoint
    assert exhausted.opportunity.remaining_budget == 0
    resumed = launch(2, 256)
    assert resumed.starting == initial.lifetime and resumed.retained == initial.retained
    assert resumed.lifetime.eligible_transitions == 256 and resumed.opportunity.remaining_episodes == 1
    _, earlier = load_checkpoint_publication(Path(initial.checkpoint["path"]), source_run_id=None, requested_mode="inference")
    assert earlier["training_evidence"]["lifetime"]["eligible_transitions"] == 128
    with closing(sqlite3.connect(db)) as connection:
        receipts = [json.loads(row[0]) for row in connection.execute("SELECT value FROM system_state WHERE key LIKE 'townlet.launch:%'")]
    assert {r["lifetime"]["eligible_transitions"] for r in receipts} == {0, 128, 256}


@pytest.mark.parametrize("budget,code,file", [(1, 2, "no_work.json"), (5, 0, "train_summary.json"), (128, 0, "train_summary.json")])
def test_launchers_share_receipt_and_exit_code(tmp_path, monkeypatch, budget, code, file):
    import json
    import sys

    from scripts import run_demo
    from scripts.learning_check import evidence, train_worker
    from tests.test_townlet.helpers.transactions import transaction_pack
    from townlet.demo.unified_server import UnifiedServer

    pack = transaction_pack(tmp_path / "pack", worlds=4, episodes=20, minimum=8)
    shared = ["--level", "L0", "--episodes", "1", "--max-world-steps", str(budget)]
    worker = tmp_path / "worker"
    monkeypatch.setattr(sys, "argv", ["train_worker", "--pack", str(pack), "--out", str(worker), *shared])
    assert train_worker.main() == code
    summary = json.loads((worker / file).read_text())
    assert summary["schema"] == evidence.TRAINING_SUMMARY
    assert summary["status"] == summary["receipt"]["status"]
    demo = tmp_path / "demo"
    monkeypatch.setattr(
        sys, "argv", ["run_demo", "--config", str(pack), "--checkpoint-dir", str(demo / "checkpoints"), "--inference-port", "8766", *shared]
    )
    monkeypatch.setattr(run_demo.signal, "signal", lambda *_: None)
    monkeypatch.setattr(UnifiedServer, "_start_inference", lambda self: None)
    with pytest.raises(SystemExit) as exit:
        run_demo.main()
    assert exit.value.code == code
    with closing(sqlite3.connect(demo / "metrics.db")) as connection:
        result = json.loads(connection.execute("SELECT value FROM system_state WHERE key='training_receipt'").fetchone()[0])
    for name in ("status", "stop_reason", "lifetime", "retained", "attempted", "unused_budget", "diagnosis", "opportunity"):
        assert result[name] == summary["receipt"][name]


def test_explicit_fresh_policy_evaluation_discloses_zero_updates(tmp_path):
    from tests.test_townlet.helpers.transactions import transaction_pack
    from townlet.demo.policy_evaluation import evaluate_policy

    pack = transaction_pack(tmp_path / "pack")
    with DemoRunner(pack, tmp_path / "demo.db", tmp_path / "checkpoints", max_episodes=0) as runner:
        runner.run()
    report = evaluate_policy(config=pack, level="L0", checkpoint=Path(runner.result.checkpoint["path"]), episodes=1, overrides={})
    assert report["training"]["stop_reason"] == "inspection"
    assert report["training"]["lifetime"]["optimizer_updates"] == 0
    assert report["training"]["replay_rows"] == 0
    assert report["training"]["diagnosis"] is None


@pytest.mark.parametrize(
    "corrupt",
    [
        "attempted",
        "lifetime",
        "stop_reason",
        "replay_rows",
        "unused_budget",
        "starting_sequence",
        "unsupported_cut",
        "cut_at_cap",
        "invented_history",
        "discarded_updates",
        "diagnosis",
    ],
)
def test_inconsistent_training_evidence_refused_before_recovering_sinks(tmp_path, corrupt):
    import torch

    from tests.test_townlet.helpers.transactions import transaction_pack
    from townlet.training.checkpoint_utils import persist_checkpoint_digest

    pack = transaction_pack(tmp_path / "pack")
    db = tmp_path / "metrics.db"
    store = tmp_path / "checkpoints"
    with DemoRunner(pack, db, store, max_episodes=1) as runner:
        runner.run()
    path = Path(runner.result.checkpoint["path"])
    saved = torch.load(path, map_location="cpu", weights_only=False)
    evidence = saved["training_evidence"]
    if corrupt in ("attempted", "lifetime"):
        evidence[corrupt]["eligible_transitions"] += 1
    elif corrupt == "stop_reason":
        evidence["stop_reason"] = "budget_reached"
    elif corrupt == "starting_sequence":
        evidence["starting_sequence"] = saved["checkpoint_boundary"]["checkpoint_sequence"]
    elif corrupt in ("unsupported_cut", "cut_at_cap"):
        evidence["budget_cuts"] = 1
        evidence["budget_cut_digest"] = "0" * 64
        if corrupt == "cut_at_cap":
            evidence.update(stop_reason="budget_cut", requested_budget=32, unused_budget=0)
    elif corrupt == "invented_history":
        evidence["budget_cut_digest"] = "0" * 64
    elif corrupt == "discarded_updates":
        evidence.update(stop_reason="shutdown", status="interrupted", interruptions=1)
        evidence["attempted"]["optimizer_updates"] += 1
    elif corrupt == "diagnosis":
        evidence["diagnosis"] = "zero updates"
    else:
        evidence[corrupt] = 0
    torch.save(saved, path)
    persist_checkpoint_digest(path)
    before = db.read_bytes(), path.read_bytes()
    with pytest.raises(ValueError, match="training_evidence"):
        with DemoRunner(pack, db, store, max_episodes=2) as resumed:
            resumed.run()
    assert before == (db.read_bytes(), path.read_bytes())
