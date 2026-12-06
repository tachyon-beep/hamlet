"""Real declaration compilation through CLI, server metadata and runner admission."""

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from townlet.config.world_roster import WorldRosterDeclaration

ROOT = Path(__file__).resolve().parents[4]
LEVEL = "L1_full_observability"
PACK_ROSTER = WorldRosterDeclaration(tuple(f"launch-world-{index}" for index in range(8)))
STANDALONE_ROSTER = WorldRosterDeclaration(("standalone-world",))
TRANSPORTS = ("conventional", "renamed_run", "renamed_experiment", "multidocument")
SOURCES = (
    ROOT / "scripts/run_demo.py",
    ROOT / "src/townlet/demo/runner.py",
    ROOT / "src/townlet/config/resolved_launch.py",
    ROOT / "src/townlet/demo/unified_server.py",
    Path(__file__).resolve(),
)


def _resolve(entry, level):
    from townlet.config.resolved_launch import resolve_launch

    return resolve_launch(entry, level_name=level)


def _pack(directory, transport):
    source, target = ROOT / "configs/default_curriculum", directory / "pack"
    for file in source.rglob("*"):
        if file.is_file() and file.suffix in {".yaml", ".yml"} and not any(part.startswith(".") for part in file.relative_to(source).parts):
            copied = target / file.relative_to(source)
            copied.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, copied)  # Native authored YAML DATA only.
    baseline = _resolve(target, LEVEL)
    training = target / "levels" / LEVEL / "run.yaml"
    if transport == "renamed_run":
        moved = training.parent / "nested/hyperparameters.yml"
        moved.parent.mkdir()
        training.replace(moved)
    elif transport == "renamed_experiment":
        moved = target / "nested/identity.yml"
        moved.parent.mkdir()
        (target / "experiment.yaml").replace(moved)
    elif transport == "multidocument":
        curriculum = training.parent / "curriculum.yaml"
        training.write_text(training.read_text() + "\n---\n" + curriculum.read_text())
        curriculum.unlink()
    else:
        assert transport == "conventional"
    resolved = _resolve(target, LEVEL)
    assert resolved.root == target.resolve() and resolved.level_name == LEVEL
    selected = resolved.compiled.get_level(LEVEL)
    original = baseline.compiled.get_level(LEVEL)
    assert selected.run.identity.episodes == 100000
    assert (selected.learner_hash, selected.run_hash, selected.curriculum_hash) == (
        original.learner_hash,
        original.run_hash,
        original.curriculum_hash,
    )
    return target, resolved


CLI_CHILD = """
import hashlib, json, logging, runpy, sys
from pathlib import Path
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
request = json.loads(sys.argv[1])
expected = request['sources']
def identity():
    assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest for path, digest in expected.items())
identity()
from townlet.demo.unified_server import UnifiedServer
import townlet.demo.unified_server as server_module
import townlet.demo.runner as runner_module
import townlet.config.resolved_launch as launch_module
for module in (server_module, runner_module, launch_module):
    assert str(Path(module.__file__).resolve()) in expected
assert torch.get_num_threads() == torch.get_num_interop_threads() == 1
def bounded_start(self):
    training = self._load_run_config()
    run_directory = self._determine_run_directory('T06-fixed-boundary')
    assert self.training_thread is None and self.inference_process is None
    checkpoint = None
    if self.checkpoint_dir is not None:
        checkpoint = str(self.checkpoint_dir.resolve())
    record = {'roster': self.world_roster.to_dict(), 'root': str(self.config_dir.resolve()),
        'level': self.level_name, 'episodes': self.total_episodes,
        'checkpoint': checkpoint, 'port': self.inference_port,
        'run_path': str(self.run_config_path.resolve()),
        'authored_episodes': training.identity.episodes,
        'output_subdir': training.envelope.output_subdir, 'run_directory': str(run_directory),
        'logging_level': logging.getLogger().getEffectiveLevel()}
    print('T06_RESULT=' + json.dumps(record), flush=True)
    self.stop()
UnifiedServer.start = bounded_start
sys.argv = [request['script'], *request['argv']]
try:
    runpy.run_path(request['script'], run_name='__main__')
finally:
    identity()
    assert torch.get_num_threads() == torch.get_num_interop_threads() == 1
"""


def _arguments(entry, episodes, checkpoint):
    roster_path = checkpoint.parent / "launch-worlds.json"
    roster_path.write_text(json.dumps(PACK_ROSTER.to_dict()))
    arguments = [
        "--world-roster",
        str(roster_path),
        "--config",
        str(entry),
        "--level",
        LEVEL,
        "--inference-port",
        "8897",
        "--checkpoint-dir",
        str(checkpoint),
        "--debug",
    ]
    if episodes is not None:
        arguments.extend(("--episodes", str(episodes)))
    return arguments


def _cli(arguments, directory):
    expected = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in SOURCES}
    environment = dict(os.environ)
    environment.update(
        PYTHONPATH=str(ROOT / "src"),
        PYTHONDONTWRITEBYTECODE="1",
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    request = {"script": str(SOURCES[0]), "argv": arguments, "sources": expected}
    result = subprocess.run(
        [sys.executable, "-c", CLI_CHILD, json.dumps(request)],
        cwd=directory,
        env=environment,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in SOURCES} == expected
    return result


def _run_path(resolved):
    locator = resolved.declaration_origins[f"levels/{LEVEL}/run"]
    file, line = locator.rsplit(":", 1)
    assert line.isdecimal() and int(line) > 0 and Path(file).is_absolute() and Path(file).is_file()
    return Path(file)


def _runner(entry, directory, episodes):
    from townlet.demo.runner import DemoRunner

    handlers = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    try:
        with DemoRunner(
            world_roster=PACK_ROSTER,
            config_dir=entry,
            db_path=directory / "metrics.db",
            checkpoint_dir=directory / "checkpoints",
            max_episodes=episodes,
            level_name=LEVEL,
            max_environment_steps=7,
        ) as runner:
            assert not runner.db_path.exists()
            runner.run()
            result = {
                "root": runner.config_dir.resolve(),
                "level": runner.level_name,
                "episodes": runner.max_episodes,
                "db_path": runner.db_path,
                "checkpoint_dir": runner.checkpoint_dir,
                "budget": runner.max_environment_steps,
                "run_path": _run_path(runner.resolved_launch),
                "training": runner.level.run.model_dump(),
            }
    finally:
        for number, handler in handlers.items():
            signal.signal(number, handler)
    return result


def _server(entry, directory, episodes):
    from townlet.demo.unified_server import UnifiedServer

    server = UnifiedServer(str(entry), episodes, str(directory / "checkpoints"), 8897, LEVEL, world_roster=PACK_ROSTER)
    try:
        training = server._load_run_config()
        result = {
            "root": server.config_dir.resolve(),
            "level": server.level_name,
            "episodes": server.total_episodes,
            "run_path": server.run_config_path,
            "training": training.model_dump(),
            "run_directory": server._determine_run_directory("T06-fixed-boundary"),
        }
        assert server.training_thread is None and server.inference_process is None
    finally:
        server.stop()
    return result


def _assert_consumer(consumer, entry, resolved, directory, episodes):
    requested = 100000
    if episodes is not None:
        requested = episodes
    if consumer == "cli":
        checkpoint = directory / "checkpoint receipts"
        result = _cli(_arguments(entry, episodes, checkpoint), directory)
        assert result.returncode == 0, f"A compiled valid transport failed actual CLI/server dispatch:\n{result.stdout}\n{result.stderr}"
        records = [line.removeprefix("T06_RESULT=") for line in result.stdout.splitlines() if line.startswith("T06_RESULT=")]
        assert len(records) == 1
        observed = json.loads(records[0])
        assert observed["roster"] == PACK_ROSTER.to_dict()
        assert observed["checkpoint"] == str(checkpoint.resolve()) and observed["port"] == 8897
        assert observed["authored_episodes"] == 100000 and observed["output_subdir"] == LEVEL and observed["logging_level"] == 10
        assert observed["run_directory"] == f"runs/{LEVEL}/T06-fixed-boundary"
        assert observed["root"] == str(resolved.root) and observed["run_path"] == str(_run_path(resolved))
    else:
        if consumer == "runner":
            observed = _runner(entry, directory, episodes)
            assert observed["budget"] == 7
            assert observed["db_path"] == directory / "metrics.db" and observed["db_path"].is_file()
            assert observed["checkpoint_dir"] == directory / "checkpoints" and observed["checkpoint_dir"].is_dir()
        else:
            assert consumer == "server"
            observed = _server(entry, directory, requested)
            assert observed["run_directory"] == Path("runs") / LEVEL / "T06-fixed-boundary"
        assert observed["root"] == resolved.root and observed["run_path"] == _run_path(resolved)
        assert observed["training"] == resolved.compiled.get_level(LEVEL).run.model_dump()
    assert observed["episodes"] == requested and observed["level"] == LEVEL
    assert resolved.compiled.get_level(LEVEL).run.identity.episodes == 100000


@pytest.mark.parametrize("transport", TRANSPORTS)
@pytest.mark.parametrize("episodes", (3, None))
@pytest.mark.parametrize("consumer", ("cli", "runner", "server"))
def test_real_cli_and_runner_accept_transport_changes(tmp_path, transport, episodes, consumer):
    root, resolved = _pack(tmp_path, transport)
    _assert_consumer(consumer, root, resolved, tmp_path, episodes)


@pytest.mark.parametrize("consumer", ("cli", "runner", "server"))
@pytest.mark.parametrize("transport", ("conventional", "renamed_experiment"))
def test_direct_level_transport_preserves_explicit_selection(tmp_path, consumer, transport):
    root, resolved = _pack(tmp_path, transport)
    entry = root / "levels" / LEVEL
    assert _resolve(entry, LEVEL).root == resolved.root
    _assert_consumer(consumer, entry, resolved, tmp_path, 3)


@pytest.mark.parametrize("missing", ("--config", "--level", "--inference-port", "--world-roster"))
def test_cli_required_parser_flags_remain_required(tmp_path, missing):
    root, _ = _pack(tmp_path, "conventional")
    arguments = _arguments(root, 3, tmp_path / "checkpoints")
    offset = arguments.index(missing)
    del arguments[offset : offset + 2]
    result = _cli(arguments, tmp_path)
    assert result.returncode == 2 and missing in result.stderr and "required" in result.stderr
    assert "T06_RESULT=" not in result.stdout


@pytest.mark.parametrize("consumer", ("cli", "runner", "server"))
@pytest.mark.parametrize("invalid", ("missing_run", "conflicting_level"))
def test_invalid_launch_retains_located_compiler_diagnostics(tmp_path, consumer, invalid):
    from townlet.universe.errors import CompilationError

    root, resolved = _pack(tmp_path, "renamed_run")
    entry, level = root, LEVEL
    if invalid == "missing_run":
        _run_path(resolved).unlink()
    else:
        entry, level = root / "levels" / LEVEL, "L3_temporal_mechanics"
    with pytest.raises(CompilationError) as expected:
        _resolve(entry, level)
    if consumer == "cli":
        arguments = _arguments(entry, 3, tmp_path / "checkpoints")
        arguments[arguments.index("--level") + 1] = level
        result = _cli(arguments, tmp_path)
        assert result.returncode == 1 and str(expected.value) in result.stderr
    elif invalid == "missing_run":
        with pytest.raises(CompilationError) as actual:
            if consumer == "runner":
                _runner(entry, tmp_path, 3)
            else:
                _server(entry, tmp_path, 3)
        assert str(actual.value) == str(expected.value)
    else:
        # The existing helpers use LEVEL, so exercise explicit conflicting public selection directly.
        from townlet.demo.runner import DemoRunner
        from townlet.demo.unified_server import UnifiedServer

        handlers = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
        try:
            with pytest.raises(CompilationError):
                if consumer == "runner":
                    with DemoRunner(
                        entry, tmp_path / "metrics.db", tmp_path / "checkpoints", 3, level_name=level, world_roster=PACK_ROSTER
                    ):
                        pass
                else:
                    server = UnifiedServer(str(entry), 3, str(tmp_path / "checkpoints"), 8897, level, world_roster=PACK_ROSTER)
                    server.stop()
        finally:
            for number, handler in handlers.items():
                signal.signal(number, handler)


@pytest.mark.parametrize("episodes", (3, None))
def test_runner_records_explicit_override_without_mutating_authored_config(tmp_path, episodes):
    from townlet.demo.runner import DemoRunner

    root, resolved = _pack(tmp_path, "conventional")
    handlers = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    try:
        with DemoRunner(
            root, tmp_path / "metrics.db", tmp_path / "checkpoints", episodes, level_name=LEVEL, world_roster=PACK_ROSTER
        ) as runner:
            overrides = getattr(runner, "launch_overrides", None)
            assert overrides is not None, "T06 requires an immutable receipt for explicit runner episode overrides"
            expected = {}
            if episodes is not None:
                expected = {"max_episodes": 3}
            assert dict(overrides) == expected
            with pytest.raises(TypeError):
                overrides["max_episodes"] = 9
            assert runner.level.run.identity.episodes == resolved.compiled.get_level(LEVEL).run.identity.episodes == 100000
    finally:
        for number, handler in handlers.items():
            signal.signal(number, handler)


def test_server_refuses_training_without_a_pack(tmp_path):
    from townlet.config.world_roster import WorldRosterDeclaration
    from townlet.demo.unified_server import UnifiedServer
    from townlet.universe.errors import CompilationError

    root = tmp_path / "pack"
    level = root / "levels" / LEVEL
    level.mkdir(parents=True)
    source = ROOT / "configs/default_curriculum" / "levels" / LEVEL / "run.yaml"
    shutil.copyfile(source, level / "run.yaml")

    with pytest.raises(CompilationError, match="Missing required brain declaration"):
        UnifiedServer(str(root), 10, level_name=LEVEL, world_roster=WorldRosterDeclaration(("world0",)))


def _output_tree(directory):
    return {
        str(path.relative_to(directory)): (hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None)
        for path in sorted(directory.rglob("*"))
    }


@pytest.mark.parametrize("explicit_checkpoint", (False, True))
@pytest.mark.parametrize("invalid", ("yaml_syntax", "duplicate_run"))
def test_server_refused_start_leaves_no_resources_behind(tmp_path, monkeypatch, explicit_checkpoint, invalid):
    import logging

    from townlet.demo.unified_server import UnifiedServer
    from townlet.universe.errors import CompilationError

    root, resolved = _pack(tmp_path, "conventional")
    monkeypatch.chdir(tmp_path)  # an auto-named run directory is relative: runs/<output_subdir>/...
    checkpoint = tmp_path / "uncreated" / "checkpoints"
    server = UnifiedServer(str(root), 10, str(checkpoint) if explicit_checkpoint else None, 8897, LEVEL, world_roster=PACK_ROSTER)
    try:
        # The pack changes after construction; start() must re-resolve it and refuse before any resource.
        training = _run_path(resolved)
        if invalid == "yaml_syntax":
            (training.parent / "broken.yaml").write_text("{invalid")
        else:
            shutil.copyfile(training, training.parent / "duplicate-run.yaml")
        with pytest.raises(CompilationError) as expected:
            _resolve(root, LEVEL)

        def forbidden(*args, **kwargs):
            pytest.fail("A refused start reached a server resource side effect")

        for name in ("_determine_run_directory", "_persist_config_snapshot", "_setup_file_logging", "_open_training_log"):
            monkeypatch.setattr(server, name, forbidden)
        before = _output_tree(tmp_path)
        handlers = tuple(logging.getLogger().handlers)
        with pytest.raises(CompilationError) as actual:
            server.start()
        assert actual.value.issues == expected.value.issues
        assert _output_tree(tmp_path) == before
        assert not checkpoint.exists() and not (tmp_path / "runs").exists()
        assert tuple(logging.getLogger().handlers) == handlers and server._file_handler is None
        assert server.training_thread is None and server.inference_process is None
        assert server.checkpoint_dir == (checkpoint if explicit_checkpoint else None)
    finally:
        server.stop()


def test_server_start_records_the_readmitted_training_origin(tmp_path, monkeypatch):
    from townlet.demo.unified_server import UnifiedServer

    root, resolved = _pack(tmp_path, "conventional")
    monkeypatch.chdir(tmp_path)
    server = UnifiedServer(str(root), 10, None, 8897, LEVEL, world_roster=PACK_ROSTER)
    try:
        constructed = server.resolved_launch
        authored = _run_path(resolved)
        assert server.run_config_path == authored and server.run_config_origin == f"{authored}:1"
        # Move the declaration after construction: only a start() that re-resolves can see it.
        moved = authored.parent / "nested" / "hyperparameters.yml"
        moved.parent.mkdir()
        authored.replace(moved)

        class AdmissionBoundaryError(RuntimeError):
            pass

        def admitted_before_resources(timestamp):
            admitted = server.resolved_launch
            assert admitted is not None and admitted is not constructed
            assert admitted.root == root.resolve() and admitted.level_name == LEVEL
            assert server.run_config_origin == admitted.declaration_origins[f"levels/{LEVEL}/run"]
            assert server.run_config_origin == f"{moved.resolve()}:1"
            assert server.run_config_path == moved.resolve()
            assert server._load_run_config() is admitted.compiled.get_level(LEVEL).run
            assert server.training_thread is None and server.inference_process is None and server.checkpoint_dir is None
            raise AdmissionBoundaryError("Admission verified before checkpoint naming")

        monkeypatch.setattr(server, "_determine_run_directory", admitted_before_resources)
        with pytest.raises(AdmissionBoundaryError):
            server.start()
        assert server.checkpoint_dir is None and not (tmp_path / "runs").exists()
    finally:
        server.stop()


def test_server_launch_request_is_immutable(tmp_path):
    from townlet.demo.unified_server import UnifiedServer

    root, _ = _pack(tmp_path, "conventional")
    server = UnifiedServer(str(root), 10, str(tmp_path / "checkpoints"), 8897, LEVEL, world_roster=PACK_ROSTER)
    try:
        assert dict(server.launch_request) == {"total_episodes": 10}
        with pytest.raises(TypeError):
            server.launch_request["total_episodes"] = 20
        with pytest.raises(TypeError):
            server.launch_request["max_episodes"] = 3
        assert dict(server.launch_request) == {"total_episodes": 10} and server.total_episodes == 10
    finally:
        server.stop()
