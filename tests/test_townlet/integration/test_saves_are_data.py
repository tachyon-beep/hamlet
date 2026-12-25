"""Every command reads a save as data, and every kind of learner resumes from its own."""

import asyncio
import hashlib
import json
import os
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path
from shutil import copytree

import numpy as np
import pytest
import torch

from scripts import compare_runs, evaluate_policy
from tests.test_townlet.helpers.checkpoint_publication import assert_checkpoint_equal
from tests.test_townlet.helpers.save_matrix import CURIOSITY, LEVEL, REPLAYS, learner_cases, write_pack
from townlet.demo.live_inference import LiveInferenceServer
from townlet.demo.policy_transfer import PolicyTransfer
from townlet.demo.run_identity import read_training_run, transfer_report_path
from townlet.demo.runner import DemoRunner
from townlet.training import checkpoint_utils
from townlet.training.checkpoint_utils import CHECKPOINT_FORMAT_VERSION, load_verified_demo_checkpoint, persist_checkpoint_digest
from townlet.training.episode_accounting import verified_checkpoint_counters
from townlet.training.load_modes import publications, run_directory
from townlet.training.transfer import TransferArtifact

ROOT = Path(__file__).resolve().parents[3]


class RunsWhenLoaded:
    """Make a directory if anything ever builds this object. A directory is seen from any process."""

    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self):
        return os.mkdir, (str(self.marker),)


def _train(pack: Path, out: Path, episodes: int, **options) -> DemoRunner:
    with DemoRunner(pack, out / "metrics.db", out / "checkpoints", level_name=LEVEL, max_episodes=episodes, **options) as runner:
        runner.run()
    return runner


def _saves(out: Path) -> list[Path]:
    folder = run_directory(out / "checkpoints", read_training_run(out / "metrics.db").run_id)
    return [path for _, path in sorted(publications(folder).items())]


def _unrestricted(path: Path) -> dict:
    """Open a file that this test wrote the way every command did before."""
    return torch.load(path, map_location="cpu", weights_only=False)


def _rewrite(path: Path, edit) -> None:
    save = _unrestricted(path)
    edit(save)
    torch.save(save, path)
    persist_checkpoint_digest(path)


def _tree(directory: Path) -> dict[str, str]:
    return {
        str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in directory.rglob("*")
        if path.is_file() and not path.name.endswith(".lock")
    }


# Each command as a person starts it. All but the viewer and the accounting export run their own entry point.


def _run_demo(pack: Path, out: Path, *options: str) -> str:
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/run_demo.py"), "--config", str(pack), "--level", LEVEL, "--inference-port", "0"]
        + ["--episodes", "3", "--checkpoint-dir", str(out / "checkpoints"), "--metrics-db", str(out / "metrics.db"), *options],
        cwd=out.parent,
        env={**os.environ, "OMP_NUM_THREADS": "1", "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode, "the command accepted the file"
    return result.stderr


def _resume(pack: Path, out: Path, capsys) -> str:
    return _run_demo(pack, out)


def _rewind(pack: Path, out: Path, capsys) -> str:
    return _run_demo(pack, out, "--rewind-to-sequence", str(len(_saves(out))))


def _transfer(pack: Path, out: Path, capsys) -> str:
    receiver = out.parent / "receiver"
    receiver.mkdir()
    donor = {"--transfer-checkpoint": _saves(out)[-1], "--source-db": out / "metrics.db", "--source-config": pack, "--source-level": LEVEL}
    policies = ["--parameter-policy", "strict_complete", "--state-policy", "fresh_target"]
    return _run_demo(pack, receiver, *(str(item) for pair in donor.items() for item in pair), *policies)


def _evaluate(pack: Path, out: Path, capsys) -> str:
    with pytest.raises(SystemExit):
        evaluate_policy.main(["--config", str(pack), "--level", LEVEL, "--checkpoint", str(_saves(out)[-1]), "--episodes", "1"])
    return capsys.readouterr().err


def _compare(pack: Path, out: Path, capsys) -> str:
    sides = [item for side in ("--a", "--b") for item in (side, str(pack), LEVEL, str(_saves(out)[-1]), f"{side}-policy", "latest")]
    with pytest.raises(SystemExit):
        compare_runs.main([*sides, "--measure", "duration", "--episodes", "1"])
    return capsys.readouterr().err


def _serve(pack: Path, out: Path, capsys) -> str:
    run = read_training_run(out / "metrics.db")
    server = LiveInferenceServer(
        out / "checkpoints", LEVEL, config_dir=pack, world_roster=run.world_roster, source_run_id=run.run_id, total_episodes=3
    )

    async def session() -> None:
        try:
            await server.startup()
        finally:
            await server.shutdown()

    with pytest.raises(ValueError) as refused:
        asyncio.run(session())
    return str(refused.value)


def _account(pack: Path, out: Path, capsys) -> str:
    with pytest.raises(ValueError) as refused, verified_checkpoint_counters(out, read_training_run(out / "metrics.db"), ()):
        pass
    return str(refused.value)


COMMANDS = {
    "resume": _resume,
    "rewind": _rewind,
    "serving": _serve,
    "evaluation": _evaluate,
    "comparison": _compare,
    "transfer": _transfer,
    "accounting": _account,
}


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """A run of the one replay type whose saves the decoder used to refuse, with two finished episodes."""
    root = tmp_path_factory.mktemp("trained")
    pack = write_pack(root / "pack", replay="prioritized")
    _train(pack, root / "run", 2)
    return pack, root / "run"


@pytest.fixture
def run(trained, tmp_path):
    pack, source = trained
    return pack, copytree(source, tmp_path / "run")


@pytest.mark.parametrize("command", COMMANDS)
def test_no_command_runs_what_a_save_contains(run, tmp_path, capsys, command):
    pack, out = run
    marker = tmp_path / "ran"
    path = _saves(out)[-1]
    _rewrite(path, lambda save: save.update(timestamp=RunsWhenLoaded(marker)))
    before = _tree(out)

    message = COMMANDS[command](pack, out, capsys)

    assert not marker.exists(), "the file ran its own code"
    assert "unsupported content posix.mkdir" in message
    if command in ("resume", "rewind"):
        assert "safe save=not selected" in message, "the console must not claim that the run has no save"
    assert _tree(out).items() >= before.items(), "a refused save must leave the run unchanged"
    # The same file does run its object when it is opened as every command but transfer used to open it.
    _unrestricted(path)
    assert marker.is_dir()


@pytest.mark.parametrize("command", COMMANDS)
def test_every_command_names_the_version_of_an_older_prioritized_save(run, capsys, command):
    """0.3.0 wrote format 42 with NumPy arrays, which the decoder does not build."""
    pack, out = run

    def as_written_by_030(save: dict) -> None:
        replay = save["population_state"]["replay_buffer"]
        save["version"], save["population_state"]["version"], replay["format_version"] = 42, 23, 17
        replay.update(priorities=np.asarray(replay["priorities"]), unit_ids=np.asarray(replay["unit_ids"]))
        assert replay["priorities"].dtype == np.float32 and replay["unit_ids"].dtype == np.int64

    _rewrite(_saves(out)[-1], as_written_by_030)
    message = COMMANDS[command](pack, out, capsys)
    assert "Unsupported checkpoint version: 42" in message and f"Expected version {CHECKPOINT_FORMAT_VERSION}" in message


def test_a_save_that_no_reader_admits_is_never_published(tmp_path, monkeypatch):
    """The run stops at its last good save instead of finding out at the next resume."""
    pack = write_pack(tmp_path / "pack", replay="uniform")
    stamp = DemoRunner._stamp_capture

    def widened(owner, checkpoint):
        stamp(owner, checkpoint)
        if checkpoint["episode"] == 2:
            checkpoint["timestamp"] = np.float64(checkpoint["timestamp"])

    monkeypatch.setattr(DemoRunner, "_stamp_capture", widened)
    with pytest.raises(ValueError, match=r"unsupported content numpy\.float64 at timestamp"):
        _train(pack, tmp_path / "run", 3)
    monkeypatch.undo()
    assert [load_verified_demo_checkpoint(path)["episode"] for path in _saves(tmp_path / "run")] == [1]


def _same_types(left, right, path="save") -> None:
    assert type(left) is type(right), path
    if isinstance(left, dict):
        assert list(left) == list(right), path
        for key in left:
            _same_types(left[key], right[key], f"{path}.{key}")
        if isinstance(left, OrderedDict):
            assert vars(left).keys() == vars(right).keys(), path
    elif isinstance(left, (list, tuple)):
        for index, pair in enumerate(zip(left, right, strict=True)):
            _same_types(*pair, f"{path}[{index}]")
    elif isinstance(left, torch.Tensor):
        assert left.device == right.device and left.requires_grad == right.requires_grad, path


def _learning(save: dict) -> dict:
    """What a resumed run must continue exactly. Times, save numbers and run IDs belong to one launch."""
    kept = {key: value for key, value in save.items() if key not in ("timestamp", "run_id", "checkpoint_boundary", "training_evidence")}
    return kept


def _case_name(case) -> str:
    replay, strategy, scope, optimizer, schedule, transform = case
    return "-".join(filter(None, (replay, strategy, scope, optimizer["type"], schedule["type"], transform["type"])))


@pytest.mark.parametrize("case", learner_cases(), ids=_case_name)
def test_every_learner_resumes_from_its_own_save_as_if_it_had_not_stopped(tmp_path, monkeypatch, case):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    replay, strategy, scope, optimizer, schedule, transform = case
    pack = write_pack(
        tmp_path / "pack",
        replay=replay,
        strategy=strategy,
        scope=scope,
        optimizer=optimizer,
        schedule=schedule,
        transform=transform,
        worlds=2,
    )
    whole = _train(pack, tmp_path / "whole", 3)
    _train(pack, tmp_path / "stopped", 2)
    stopped_at = _saves(tmp_path / "stopped")[-1]
    # The restricted reader returns what the unrestricted one did, to the bit and the type.
    restricted, unrestricted = load_verified_demo_checkpoint(stopped_at), _unrestricted(stopped_at)
    assert_checkpoint_equal(unrestricted, restricted)
    _same_types(unrestricted, restricted)
    population = restricted["population_state"]
    assert population["clock_ledger"]["optimizer_updates"] > 0
    assert population["replay_buffer"]["replay_kind"] == (
        "sequential" if replay.startswith("sequential") else replay.replace("uniform", "standard")
    )
    assert whole.curiosity_bank.policy.strategy == strategy

    resumed = _train(pack, tmp_path / "stopped", 3)
    assert resumed.population.clock_ledger == whole.population.clock_ledger
    assert_checkpoint_equal(
        _learning(load_verified_demo_checkpoint(_saves(tmp_path / "whole")[-1])),
        _learning(load_verified_demo_checkpoint(_saves(tmp_path / "stopped")[-1])),
    )


def test_the_cases_cover_every_replay_with_every_curiosity_and_each_other_choice():
    cases = learner_cases()
    assert {(replay, strategy, scope) for replay, strategy, scope, *_ in cases} == {(r, *c) for r in REPLAYS for c in CURIOSITY}
    for choice, count in ((3, 4), (4, 4), (5, 3)):
        assert len({(case[0], case[choice]["type"]) for case in cases}) == len(REPLAYS) * count
        assert {case[choice]["type"] for case in cases if case[1] == "none"}


@pytest.mark.parametrize("replay", REPLAYS)
def test_a_donor_with_any_replay_gives_its_parameters_and_keeps_its_file(tmp_path, replay):
    pack = write_pack(tmp_path / "pack", replay=replay)
    donor = _train(pack, tmp_path / "donor", 2)
    path = _saves(tmp_path / "donor")[-1]
    saved = load_verified_demo_checkpoint(path)["population_state"]
    assert saved["clock_ledger"]["optimizer_updates"] > 0
    before = _tree(tmp_path / "donor")

    transfer = PolicyTransfer(path, tmp_path / "donor/metrics.db", pack, LEVEL, "strict_complete", "fresh_target")
    _train(pack, tmp_path / "receiver", 0, transfer=transfer)

    (first,) = _saves(tmp_path / "receiver")
    received = load_verified_demo_checkpoint(first)["population_state"]
    assert_checkpoint_equal(saved["q_network"], received["q_network"])
    report = json.loads(transfer_report_path(tmp_path / "receiver/metrics.db").read_text())["report"]
    assert report["provenance"]["run_id"] == donor.training_run.run_id
    size = "size_current" if replay == "prioritized" else "size"
    if replay.startswith("sequential"):
        assert not received["replay_buffer"]["episodes"] and saved["replay_buffer"]["episodes"]
    else:
        assert received["replay_buffer"][size] == 0 < saved["replay_buffer"][size]
    assert _tree(tmp_path / "donor") == before


def test_a_transfer_reads_its_donor_in_another_process(run, monkeypatch):
    """The receiving process never decodes the donor file itself."""
    pack, out = run

    def decoded_here(*args, **kwargs):
        pytest.fail("the receiving process decoded the donor")

    for module in (checkpoint_utils, sys.modules[TransferArtifact.__module__]):
        monkeypatch.setattr(module, "read_checkpoint", decoded_here)
    donor = DemoRunner(pack, out / "metrics.db", out / "checkpoints", level_name=LEVEL)
    run_id = read_training_run(out / "metrics.db").run_id
    path = _saves(out)[-1]
    artifact = TransferArtifact(
        path, source_db=out / "metrics.db", source_run_id=run_id, source_universe=donor.compiled, source_level=LEVEL
    )
    assert artifact.provenance.publication_digest == hashlib.sha256(path.read_bytes()).hexdigest()
