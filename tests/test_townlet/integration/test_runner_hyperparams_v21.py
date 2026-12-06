"""Declared learner cadence and gradient clipping reach DemoRunner."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.runner import DemoRunner


@pytest.mark.integration
def test_demorunner_threads_training_loop_hyperparameters(tmp_path: Path) -> None:
    """DemoRunner should honor update hyperparameters from learner.yaml."""

    # Prepare v2.1 experiment: copy default_curriculum into a temp directory.
    project_root = Path(__file__).parent.parent.parent.parent
    src_experiment = project_root / "configs" / "default_curriculum"
    experiment_dir = tmp_path / "experiment"
    shutil.copytree(src_experiment, experiment_dir)

    level_name = "L1_full_observability"
    level = experiment_dir / "levels" / level_name
    documents = read_level_documents(level)
    documents["learner"]["update"].update(train_frequency=7, max_grad_norm=3.5)
    documents["learner"]["loss"] = {"type": "huber", "huber_delta": 1.0}
    documents["learner"]["replay"].update(batch_size=4, min_size=4)
    documents["curriculum"]["episode"]["time_limit"] = 15
    write_level_documents(level, documents)

    db_path = tmp_path / "test.db"
    checkpoint_dir = tmp_path / "checkpoints"

    runner = DemoRunner(
        config_dir=experiment_dir,
        world_roster=WorldRosterDeclaration(tuple(f"world-{i}" for i in range(8))),
        level_name=level_name,
        db_path=db_path,
        checkpoint_dir=checkpoint_dir,
        max_episodes=1,
    )

    with runner:
        runner.run()
        population = runner.population
        assert population.learner_config.update.train_frequency == 7
        assert population.learner_config.update.sequence_length is None
        assert population.learner_config.update.max_grad_norm == pytest.approx(3.5)
        assert population.training_step_counter == population.total_steps // 7 == 2
