"""Every error that stops training names the run, the batch and the save that a resume would use."""

import queue
import re
import threading
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.command_pack import LEVEL as COMMAND_LEVEL
from tests.test_townlet.helpers.command_pack import member, shorten_run, write_command_pack
from tests.test_townlet.helpers.save_matrix import LEVEL, write_pack
from tests.test_townlet.regressions.fixtures.episode_lanes import controlled_action_schedule
from tests.test_townlet.utils.recording_config import recording_config
from townlet.demo.run_identity import read_training_run
from townlet.demo.runner import DemoRunner
from townlet.population.vectorized import VectorizedPopulation
from townlet.recording.receipts import RecordingDrainError, RecordingPublicationError, RecordingQueueFullError, RecordingWriteError
from townlet.recording.recorder import EpisodeRecorder, RecordingWriter
from townlet.training.checkpoint_utils import persist_checkpoint_digest
from townlet.training.load_modes import publications, run_directory
from townlet.world.expression.domain import ExpressionDomainError


def _launch(pack: Path, out: Path, episodes: int, *, level: str = LEVEL) -> None:
    with DemoRunner(pack, out / "metrics.db", out / "checkpoints", level_name=level, max_episodes=episodes) as runner:
        runner.run()


def _last_save(out: Path) -> Path:
    folder = run_directory(out / "checkpoints", read_training_run(out / "metrics.db").run_id)
    saves = publications(folder)
    return saves[max(saves)]


def _notes(error: BaseException, out: Path, *, batch: int, level: str = LEVEL) -> str:
    """The one run note of ``error``, after a check of the facts that every such note has."""
    (note,) = [note for note in getattr(error, "__notes__", []) if "safe save=" in note]
    for fact in (f"run={read_training_run(out / 'metrics.db').run_id} ", f"level={level} ", f"batch={batch} "):
        assert fact in note, note
    return note


def _fail_at_step(monkeypatch, number: int, error: BaseException) -> None:
    step, taken = VectorizedPopulation.step_population, []

    def failing(population, env):
        taken.append(None)
        if len(taken) == number:
            raise error
        return step(population, env)

    monkeypatch.setattr(VectorizedPopulation, "step_population", failing)


def _record(pack: Path, *, max_queue_size: int, checkpoint_interval: int) -> None:
    path = pack / "levels" / LEVEL / "run.yaml"
    document = yaml.safe_load(path.read_text())
    recording = {"output_dir": "recordings", "max_queue_size": max_queue_size, "compression": "none", "lane": 0}
    recording["criteria"] = {"periodic": {"interval": 1}}
    document["run"]["envelope"].update(recording=recording, checkpoint_interval=checkpoint_interval)
    path.write_text(yaml.safe_dump(document))


@pytest.mark.parametrize(
    "error", [ValueError("an ordinary fault"), KeyError("missing"), OSError(5, "device lost")], ids=lambda e: type(e).__name__
)
def test_an_ordinary_error_keeps_its_type_and_names_the_last_save(tmp_path, monkeypatch, error):
    pack = write_pack(tmp_path / "pack", replay="uniform")
    text = str(error)
    _fail_at_step(monkeypatch, 7, error)  # the second tick of the second batch
    with pytest.raises(type(error)) as caught:
        _launch(pack, tmp_path, 3)
    assert caught.value is error and str(error) == text
    save = _last_save(tmp_path)
    assert f"safe save={save} sequence=" in _notes(error, tmp_path, batch=1)
    assert _notes(error, tmp_path, batch=1).endswith("transitions=5")
    assert "next00001" in save.name


def test_an_error_before_the_first_save_says_that_there_is_none(tmp_path, monkeypatch):
    pack = write_pack(tmp_path / "pack", replay="uniform")
    _fail_at_step(monkeypatch, 2, ValueError("an ordinary fault"))
    with pytest.raises(ValueError, match="an ordinary fault") as caught:
        _launch(pack, tmp_path, 3)
    assert "safe save=none transitions=0" in _notes(caught.value, tmp_path, batch=0)


def test_a_resumed_run_names_the_save_it_started_from(tmp_path, monkeypatch):
    pack = write_pack(tmp_path / "pack", replay="uniform")
    _launch(pack, tmp_path, 2)
    save = _last_save(tmp_path)
    with monkeypatch.context() as patch:
        _fail_at_step(patch, 1, ValueError("an ordinary fault"))
        with pytest.raises(ValueError, match="an ordinary fault") as caught:
            _launch(pack, tmp_path, 3)
    assert f"safe save={save} " in _notes(caught.value, tmp_path, batch=2)

    # The same holds while the save itself is being restored, before the run has any counters.
    with monkeypatch.context() as patch:
        patch.setattr(DemoRunner, "load_checkpoint", lambda self: (_ for _ in ()).throw(ValueError("restore failed")))
        with pytest.raises(ValueError, match="restore failed") as caught:
            _launch(pack, tmp_path, 3)
    note = _notes(caught.value, tmp_path, batch=2)
    assert f"safe save={save} " in note and "transitions" not in note


def test_a_refused_save_is_never_called_the_absence_of_one(tmp_path):
    pack = write_pack(tmp_path / "pack", replay="uniform")
    _launch(pack, tmp_path, 1)
    save = _last_save(tmp_path)
    save.write_bytes(b"not a save")
    persist_checkpoint_digest(save)
    with pytest.raises(ValueError) as caught:
        _launch(pack, tmp_path, 2)
    note = _notes(caught.value, tmp_path, batch=0)
    assert "safe save=not selected" in note and "safe save=none" not in note


def test_a_failed_sample_names_the_last_save(tmp_path, monkeypatch):
    draw = {"sample": "exponential", "params": {"rate": "p"}, "store_in": "x"}
    pack = write_command_pack(tmp_path, {"DRAW": [draw]}, members=[member("x"), member("p")])
    shorten_run(pack, worlds=1, time_limit=4)
    schedule = iter([("WAIT",)] * 5 + [("DRAW",)])
    step = VectorizedPopulation.step_population

    def scheduled(population, env):
        with controlled_action_schedule(population.exploration, env, [next(schedule)]):
            return step(population, env)

    monkeypatch.setattr(VectorizedPopulation, "step_population", scheduled)
    with pytest.raises(ExpressionDomainError, match="exponential") as caught:
        _launch(pack, tmp_path, 3, level=COMMAND_LEVEL)
    assert f"safe save={_last_save(tmp_path)} " in _notes(caught.value, tmp_path, batch=1, level=COMMAND_LEVEL)


def test_a_full_recording_queue_names_the_setting_and_stops_at_the_last_batch(tmp_path, monkeypatch):
    pack = write_pack(tmp_path / "pack", replay="uniform")
    _record(pack, max_queue_size=1, checkpoint_interval=1)
    release = threading.Event()
    loop = RecordingWriter.writer_loop
    drain = DemoRunner._drain_recording

    def held(writer):
        release.wait()
        loop(writer)

    def draining(runner):
        release.set()
        drain(runner)

    monkeypatch.setattr(RecordingWriter, "writer_loop", held)
    monkeypatch.setattr(DemoRunner, "_drain_recording", draining)
    try:
        with pytest.raises(queue.Full) as caught:
            _launch(pack, tmp_path, 2)
    finally:
        release.set()
    assert type(caught.value) is RecordingQueueFullError
    assert "Recording failed in episode 0" in str(caught.value) and "max_queue_size=1 " in str(caught.value)
    assert "safe save=none transitions=0" in _notes(caught.value, tmp_path, batch=0)


@pytest.mark.parametrize("interval", [1, 10], ids=["at the save", "while closing"])
def test_a_failed_recording_write_names_its_cause_and_the_last_save(tmp_path, monkeypatch, interval):
    """With a long save interval, training has finished before the failure is known."""
    pack = write_pack(tmp_path / "pack", replay="uniform")
    _record(pack, max_queue_size=100, checkpoint_interval=interval)
    _launch(pack, tmp_path, 1)
    save = _last_save(tmp_path)
    refusal = OSError(28, "No space left on device")

    def full_disk(writer, path, data):
        raise refusal

    monkeypatch.setattr(RecordingWriter, "_publish_file", full_disk)
    with pytest.raises(RuntimeError) as caught:
        _launch(pack, tmp_path, 2)
    error = caught.value
    assert type(error) is RecordingDrainError
    assert re.search(r"Recording failed .*recording\.output_dir='recordings'.*OSError: \[Errno 28\] No space left on device", str(error))
    cause = error.__cause__
    if interval == 1:
        # The run was already stopping when it closed the recorder, which reports the same failure again.
        cause = cause.exceptions[0]
    assert isinstance(cause, RecordingPublicationError) and cause.__cause__ is refusal
    assert f"safe save={save} " in _notes(error, tmp_path, batch=2)
    assert _last_save(tmp_path) == save


def test_a_recorder_that_failed_refuses_the_next_episode_by_name(tmp_path):
    recorder = EpisodeRecorder(
        recording_config(1, max_queue_size=4, compression="none"), tmp_path, None, None, run_id="run", lane=0, locator_root=tmp_path
    )
    cause = OSError(28, "No space left on device")
    recorder.writer.errors.append(cause)
    with pytest.raises(RecordingWriteError, match=r"recording\.output_dir=.*No space left on device") as caught:
        recorder.begin_episode(0, start=torch.tensor([0, 0]), position_dtype=torch.long)
    assert caught.value.__cause__ is cause
    with pytest.raises(RecordingDrainError):
        recorder.shutdown()
