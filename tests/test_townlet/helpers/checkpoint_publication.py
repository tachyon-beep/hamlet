"""Locate genuine published boundaries in the small BAC runner fixtures."""

import shutil
from pathlib import Path

import numpy as np
import torch
import yaml

from townlet.demo.policy_transfer import PolicyTransfer
from townlet.demo.run_identity import read_training_run, run_identity_path
from townlet.demo.runner import DemoRunner
from townlet.training.checkpoint_utils import load_checkpoint_for_mode
from townlet.training.load_modes import publications, run_directory


def episode_publication(directory: Path, episode: int) -> Path:
    run = read_training_run(directory / "run.db")
    paths = publications(run_directory(directory / "checkpoints", run.run_id))
    for sequence in sorted(paths, reverse=True):
        path = paths[sequence]
        state = load_checkpoint_for_mode(path, source_run_id=run.run_id, requested_mode="learned_fresh_episode")
        if state["checkpoint_boundary"]["next_episode"] == episode:
            return path
    raise AssertionError(f"No publication for episode {episode} of run {run.run_id}")


def copy_episode_publication(source: Path, destination: Path, episode: int) -> Path:
    """Create an isolated receiver with the selected declaration and one publication."""
    original = episode_publication(source, episode)
    target = destination / original.relative_to(source)
    target.parent.mkdir(parents=True)
    shutil.copy2(run_identity_path(source / "run.db"), run_identity_path(destination / "run.db"))
    shutil.copy2(original, target)
    shutil.copy2(original.with_suffix(".pt.sha256"), target.with_suffix(".pt.sha256"))
    return target


def assert_checkpoint_equal(left, right, path="checkpoint") -> None:
    if isinstance(left, torch.Tensor):
        assert isinstance(right, torch.Tensor) and left.dtype == right.dtype and left.shape == right.shape, path
        assert torch.equal(left, right) or bool(((left == right) | (left.isnan() & right.isnan())).all()), path
    elif isinstance(left, np.ndarray):
        assert isinstance(right, np.ndarray) and left.dtype == right.dtype and np.array_equal(left, right), path
    elif isinstance(left, dict):
        assert isinstance(right, dict) and left.keys() == right.keys(), path
        for key in left:
            assert_checkpoint_equal(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, (list, tuple)):
        assert type(left) is type(right) and len(left) == len(right), path
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            assert_checkpoint_equal(a, b, f"{path}[{index}]")
    else:
        assert left == right or (left != left and right != right), path


def train_to_boundary(pack: Path, level: str, root: Path, episodes: int, *, transfer: PolicyTransfer | None = None):
    """Return the publication read from disk, including the initial boundary at zero episodes."""
    with DemoRunner(pack, root / "run.db", root / "checkpoints", level_name=level, max_episodes=episodes, transfer=transfer) as runner:
        runner.run()
        assert runner.result is not None and runner.result.checkpoint is not None
        path = Path(runner.result.checkpoint["path"])
        state = load_checkpoint_for_mode(path, source_run_id=runner.training_run.run_id, requested_mode="learned_fresh_episode")
        assert state["checkpoint_boundary"]["next_episode"] == episodes
        return path, state


def assert_trainable_transfer(pack: Path, level: str, root: Path, donor: Path, publication: Path, original: dict):
    """Install the donor, start fresh learner clocks, resume the receiver and make a genuine update."""
    before = publication.read_bytes()
    transfer = PolicyTransfer(publication, donor / "run.db", pack, level, "strict_complete", "fresh_target")
    _, initial = train_to_boundary(pack, level, root, 0, transfer=transfer)
    clocks = initial["population_state"]["clock_ledger"]
    assert clocks["optimizer_updates"] == clocks["vector_ticks"] == clocks["eligible_transitions"] == 0
    assert initial["population_state"]["replay_buffer"]["size"] == 0
    source = original["population_state"]["q_network"]
    assert_checkpoint_equal(source, initial["population_state"]["q_network"])
    _, receiver = train_to_boundary(pack, level, root, 1)
    assert receiver["population_state"]["clock_ledger"]["optimizer_updates"] > 0
    trained = receiver["population_state"]["q_network"]
    assert any(not torch.equal(source[k], trained[k]) for k in source)
    assert publication.read_bytes() == before


def transfer_encoder() -> dict:
    """Use the same declared set encoder in transfer cases across different worlds."""
    source = Path(__file__).resolve().parents[3] / "configs/test/token_transfer_a/brain.yaml"
    return yaml.safe_load(source.read_text())["brain"]["encoder"]
