"""A shutdown between reset and the first step publishes the retained boundary and resumes exactly."""

import shutil
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from tensorboard.backend.event_processing.event_file_loader import RawEventFileLoader
from tensorboard.compat.proto.event_pb2 import Event

from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from tests.test_townlet.utils.demo_db import latest_episodes
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.database import DemoDatabase
from townlet.demo.runner import DemoRunner
from townlet.training.load_modes import select_latest_checkpoint

EPISODES = 4
LEVEL = "L0_0_minimal"


def _make_pack(root):
    repository = Path(__file__).resolve().parents[4]
    pack = root / "pack"
    shutil.copytree(repository / "configs/test/bac_remediation/feedforward", pack, ignore=shutil.ignore_patterns(".compiled"))
    level_dir = pack / "levels" / LEVEL
    data = read_level_documents(level_dir)
    data["run"]["identity"]["worlds"] = 1
    data["curriculum"]["episode"]["time_limit"] = 4
    data["learner"]["update"]["train_frequency"] = 2
    data["run"]["envelope"]["checkpoint_interval"] = 100
    data["learner"]["replay"].update(batch_size=2, min_size=2)
    write_level_documents(level_dir, data)
    return pack


def _run(root, pack, monkeypatch, *, stop_at=None):
    """Run to the end, or request shutdown once episode `stop_at` is activated but unstepped."""
    episodes = []
    with DemoRunner(
        config_dir=pack,
        db_path=root / "metrics.db",
        checkpoint_dir=root / "checkpoints",
        world_roster=WorldRosterDeclaration(("shutdown-world-0",)),
        level_name=LEVEL,
        max_episodes=EPISODES,
    ) as runner:
        open_outputs = runner._open_training_outputs

        def observe_outputs():
            open_outputs()
            activate = runner.env.activate_episode

            def observe_activation(**kwargs):
                activate(**kwargs)
                episodes.append(runner.current_episode)
                if runner.current_episode == stop_at:
                    runner.should_shutdown = True

            monkeypatch.setattr(runner.env, "activate_episode", observe_activation)

        monkeypatch.setattr(runner, "_open_training_outputs", observe_outputs)
        runner.run()
        weights = {name: value.clone() for name, value in runner.population.q_network.state_dict().items()}
        ledger = asdict(runner.population.clock_ledger)
        latest = select_latest_checkpoint(runner.checkpoint_dir, run_id=runner.training_run.run_id)
    assert runner.db.db_path == root / "metrics.db"
    with closing(DemoDatabase(root / "metrics.db")) as db:
        rows = [
            (row["episode_id"], row["survival_time"], row["total_reward"], row["completion_reason"])
            for row in sorted(latest_episodes(db, limit=100), key=lambda row: row["episode_id"])
        ]
        status = db.get_system_state("training_status")
    return episodes, weights, ledger, latest, rows, status


@pytest.mark.parametrize("stops", [(0,), (2,), (2, 2), (1, 3)], ids=["first", "later", "twice-same", "twice"])
def test_shutdown_before_first_step_resumes_in_place_as_the_uninterrupted_run(tmp_path, monkeypatch, stops):
    pack = _make_pack(tmp_path)
    (tmp_path / "whole").mkdir()
    (tmp_path / "split").mkdir()
    whole_episodes, whole_weights, whole_ledger, _, whole_rows, whole_status = _run(tmp_path / "whole", pack, monkeypatch)
    assert whole_episodes == list(range(EPISODES)) and whole_status == "completed"
    assert whole_ledger["optimizer_updates"] > 0

    start = 0
    for stop_at in stops:
        episodes, _, _, latest, rows, status = _run(tmp_path / "split", pack, monkeypatch, stop_at=stop_at)
        assert status == "interrupted"
        assert episodes == list(range(start, stop_at + 1))
        assert rows == whole_rows[:stop_at]
        assert latest is not None and latest.next_episode == stop_at
        start = stop_at

    episodes, weights, ledger, latest, rows, status = _run(tmp_path / "split", pack, monkeypatch)
    assert status == "completed"
    assert ledger == whole_ledger
    assert episodes == list(range(start, EPISODES))
    assert rows == whole_rows
    assert latest is not None and latest.next_episode == EPISODES
    assert weights.keys() == whole_weights.keys()
    for name, value in whole_weights.items():
        assert torch.equal(weights[name], value), name
    points = Counter(
        (sample.tag, event.step)
        for path in (tmp_path / "split").rglob("events.out.tfevents.*")
        for record in RawEventFileLoader(str(path)).Load()
        for event in (Event.FromString(record),)
        for sample in event.summary.value
    )
    assert {key: count for key, count in points.items() if count != 1} == {}
    if stops == (2, 2):
        assert points["Training/Effective_Settings/text_summary", 2] == 1
        assert points["_hparams_/experiment", 4] == 1
