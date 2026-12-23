"""Every save, run database and evaluation report says what the run was trained on, and a resume names each change."""

import json
import logging
import platform
from importlib.metadata import version
from pathlib import Path

import numpy
import pytest
import torch

from tests.test_townlet.helpers.save_matrix import LEVEL, write_pack
from townlet.demo.database import read_system_state
from townlet.demo.policy_evaluation import evaluate_policy
from townlet.demo.run_identity import read_training_run
from townlet.demo.runner import DemoRunner
from townlet.population.vectorized import VectorizedPopulation
from townlet.training.load_modes import publications, run_directory

PLACES = {"version", "hamlet", "python", "torch", "numpy", "device_type", "device_model", "cuda", "cudnn", "cpu_capability", "cpu_threads"}


@pytest.fixture(autouse=True)
def two_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


@pytest.fixture
def pack(tmp_path) -> Path:
    return write_pack(tmp_path / "pack", replay="uniform")


def _launch(pack: Path, out: Path, episodes: int, *, rewind: int | None = None) -> None:
    with DemoRunner(
        pack, out / "metrics.db", out / "checkpoints", level_name=LEVEL, max_episodes=episodes, rewind_to_sequence=rewind
    ) as runner:
        runner.run()


def _saves(out: Path) -> dict[int, Path]:
    return publications(run_directory(out / "checkpoints", read_training_run(out / "metrics.db").run_id))


def _last_save(out: Path) -> dict:
    saves = _saves(out)
    return torch.load(saves[max(saves)], map_location="cpu", weights_only=False)


def _database(out: Path) -> list[dict]:
    record = read_system_state(out / "metrics.db", "execution_profiles")
    assert record is not None
    return json.loads(record)


def _lines(caplog) -> list[str]:
    return [message for message in caplog.messages if "since the save" in message]


def test_every_record_holds_the_profile(tmp_path, pack):
    _launch(pack, tmp_path, 1)
    history = _last_save(tmp_path)["execution_profiles"]
    assert [entry["from_episode"] for entry in history] == [0]
    profile = history[0]["profile"]
    assert profile.keys() == PLACES
    # Plain strings and integers, so that a restricted reader can load them.
    assert {type(value) for value in profile.values()} == {str, int}
    expected = {
        "hamlet": version("townlet"),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": numpy.__version__,
        "cpu_threads": 2,
    }
    assert {key: profile[key] for key in expected} == expected
    assert _database(tmp_path) == history

    # The evaluation has a profile of its own, beside those that the save was trained under.
    torch.set_num_threads(1)
    saves = _saves(tmp_path)
    report = evaluate_policy(config=pack, level=LEVEL, checkpoint=saves[max(saves)], episodes=1, overrides={"episode_cap": 2})
    assert report["execution_profile"] == {**profile, "cpu_threads": 1}
    assert report["policy"]["checkpoint"]["execution_profiles"] == history


def test_a_changed_profile_is_named_before_the_first_new_batch_and_recorded(tmp_path, pack, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    begin = VectorizedPopulation.begin_batch_episode

    def announced(population, episode, **settings):
        logging.getLogger("batches").info("batch %d begins", episode)
        return begin(population, episode, **settings)

    monkeypatch.setattr(VectorizedPopulation, "begin_batch_episode", announced)
    _launch(pack, tmp_path, 1)
    assert _lines(caplog) == []
    first = _last_save(tmp_path)

    caplog.clear()
    torch.set_num_threads(1)
    recorded_version = str(torch.__version__)
    monkeypatch.setattr(torch, "__version__", "2.99.0")
    _launch(pack, tmp_path, 3)
    assert _lines(caplog) == [
        f"PyTorch version changed from {recorded_version} to 2.99.0 since the save. Exact continuation is not promised from episode 1.",
        "CPU thread count changed from 2 to 1 since the save. Exact continuation is not promised from episode 1.",
    ]
    assert caplog.messages.index(_lines(caplog)[-1]) < caplog.messages.index("batch 1 begins")

    # The run continued, and both records mark where the profile changed.
    second = _last_save(tmp_path)
    assert second["episode"] == 3
    before = first["execution_profiles"][0]["profile"]
    changed = {**before, "torch": "2.99.0", "cpu_threads": 1}
    assert second["execution_profiles"] == [{"from_episode": 0, "profile": before}, {"from_episode": 1, "profile": changed}]
    assert _database(tmp_path) == second["execution_profiles"]
    # No identity reads the profile.
    assert {k: v for k, v in first.items() if k.endswith("_hash")} == {k: v for k, v in second.items() if k.endswith("_hash")}


def test_the_same_profile_prints_nothing(tmp_path, pack, caplog):
    _launch(pack, tmp_path, 1)
    torch.set_num_threads(1)
    _launch(pack, tmp_path, 2)
    assert len(_lines(caplog)) == 1
    history = _last_save(tmp_path)["execution_profiles"]

    caplog.clear()
    _launch(pack, tmp_path, 3)
    assert _lines(caplog) == []
    assert _last_save(tmp_path)["execution_profiles"] == _database(tmp_path) == history

    # Nothing is left to train, so a finished run is neither warned about nor changed.
    torch.set_num_threads(2)
    _launch(pack, tmp_path, 3)
    assert _lines(caplog) == []
    assert _last_save(tmp_path)["execution_profiles"] == _database(tmp_path) == history


def test_a_rewind_removes_the_change_with_the_work_done_under_it(tmp_path, pack, caplog):
    _launch(pack, tmp_path, 1)
    kept = max(_saves(tmp_path))
    history = _database(tmp_path)
    torch.set_num_threads(1)
    _launch(pack, tmp_path, 2)
    assert len(_database(tmp_path)) == 2

    caplog.clear()
    torch.set_num_threads(2)
    _launch(pack, tmp_path, 2, rewind=kept)
    assert _lines(caplog) == []
    assert _database(tmp_path) == _last_save(tmp_path)["execution_profiles"] == history
