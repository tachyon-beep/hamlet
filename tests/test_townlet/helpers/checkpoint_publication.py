"""Locate genuine published boundaries in the small BAC runner fixtures."""

import shutil
from pathlib import Path

from townlet.demo.run_identity import read_training_run, run_identity_path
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
