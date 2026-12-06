"""The runner owns SIGTERM/SIGINT only while run() is executing."""

import os
import signal
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from tests.test_townlet.helpers.config_builder import PRIMARY_LEVEL_NAME
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.database import DemoDatabase
from townlet.demo.runner import DemoRunner

_SIGNALS = (signal.SIGTERM, signal.SIGINT)


def _handlers():
    return {number: signal.getsignal(number) for number in _SIGNALS}


def _make_runner(tmp_path, config_pack_factory):
    def configure(data):
        data["run"]["identity"]["worlds"] = 1
        data["curriculum"]["episode"]["time_limit"] = 3

    return DemoRunner(
        config_dir=config_pack_factory(modifier=configure),
        db_path=tmp_path / "metrics.db",
        checkpoint_dir=tmp_path / "checkpoints",
        world_roster=WorldRosterDeclaration(("signal-world-0",)),
        level_name=PRIMARY_LEVEL_NAME,
        max_episodes=1,
    )


@pytest.fixture
def process_handlers():
    before = _handlers()
    yield before
    for number, handler in before.items():
        signal.signal(number, handler)


def test_constructing_and_closing_a_runner_never_touches_signal_handlers(tmp_path, config_pack_factory, process_handlers):
    with _make_runner(tmp_path, config_pack_factory):
        assert _handlers() == process_handlers
    assert _handlers() == process_handlers


def test_completed_run_restores_the_previous_signal_handlers(tmp_path, config_pack_factory, process_handlers, monkeypatch):
    during = []
    with _make_runner(tmp_path, config_pack_factory) as runner:
        complete = runner._complete_training_episode

        def observe():
            during.append(_handlers())
            complete()

        monkeypatch.setattr(runner, "_complete_training_episode", observe)
        runner.run()
        assert _handlers() == process_handlers
    assert during == [dict.fromkeys(_SIGNALS, runner._handle_shutdown)]
    assert runner._terminal_status == "completed"


def test_failed_run_restores_the_previous_signal_handlers(tmp_path, config_pack_factory, process_handlers, monkeypatch):
    runner = _make_runner(tmp_path, config_pack_factory)

    def fail():
        assert _handlers() == dict.fromkeys(_SIGNALS, runner._handle_shutdown)
        raise RuntimeError("training failed")

    monkeypatch.setattr(runner, "_run_training", fail)
    with pytest.raises(RuntimeError, match="training failed"):
        runner.run()
    assert _handlers() == process_handlers


def test_previous_handler_installed_outside_python_is_left_alone(tmp_path, config_pack_factory, process_handlers, monkeypatch):
    """signal.signal reports None for a handler installed from C; it cannot be reinstalled."""
    runner = _make_runner(tmp_path, config_pack_factory)
    install = signal.signal
    monkeypatch.setattr(signal, "signal", lambda number, handler: (install(number, handler), None)[1])

    def fail():
        raise RuntimeError("training failed")

    monkeypatch.setattr(runner, "_run_training", fail)
    with pytest.raises(RuntimeError, match="training failed"):
        runner.run()
    assert runner._previous_signal_handlers == {}


_CHILD = """
import signal, sys
from pathlib import Path
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.runner import DemoRunner

pack, root, level = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
before = {number: signal.getsignal(number) for number in (signal.SIGTERM, signal.SIGINT)}
with DemoRunner(
    config_dir=pack,
    db_path=root / "metrics.db",
    checkpoint_dir=root / "checkpoints",
    world_roster=WorldRosterDeclaration(("signal-world-0",)),
    level_name=level,
    max_episodes=1_000_000,
) as runner:
    complete = runner._complete_training_episode

    def announce():
        complete()
        if runner.current_episode == 1:
            print("READY", flush=True)

    runner._complete_training_episode = announce
    runner.run()
    print("STATUS", runner._terminal_status, flush=True)
after = {number: signal.getsignal(number) for number in (signal.SIGTERM, signal.SIGINT)}
print("RESTORED", after == before, flush=True)
"""


def test_real_sigint_stops_a_running_runner_as_interrupted(tmp_path, config_pack_factory):
    def configure(data):
        data["run"]["identity"]["worlds"] = 1
        data["curriculum"]["episode"]["time_limit"] = 3

    repository = Path(__file__).resolve().parents[4]
    child = subprocess.Popen(
        [sys.executable, "-c", _CHILD, str(config_pack_factory(modifier=configure)), str(tmp_path), PRIMARY_LEVEL_NAME],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=repository,
        env={**os.environ, "PYTHONPATH": str(repository / "src"), "CUDA_VISIBLE_DEVICES": ""},
    )
    try:
        assert child.stdout is not None
        for line in child.stdout:
            if line.strip() == "READY":
                break
        else:
            pytest.fail("runner never reached a running episode: " + child.stderr.read()[-2000:])
        child.send_signal(signal.SIGINT)
        output, errors = child.communicate(timeout=120)
    finally:
        child.kill()
    assert child.returncode == 0, errors[-2000:]
    assert "STATUS interrupted" in output and "RESTORED True" in output
    assert "KeyboardInterrupt" not in errors
    with closing(DemoDatabase(tmp_path / "metrics.db")) as db:
        assert db.get_system_state("training_status") == "interrupted"
