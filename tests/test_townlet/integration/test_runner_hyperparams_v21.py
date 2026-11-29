"""Integration test for v2.1 DemoRunner training loop hyperparameters.

This test builds a minimal v2.1 experiment by copying the default_curriculum
configs, adding a brain.yaml, and then asserting that levels/<level>/training.yaml
training_loop hyperparameters are threaded into VectorizedPopulation.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from tests.test_townlet.helpers.config_builder import mutate_brain_yaml
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.runner import DemoRunner


@pytest.mark.integration
def test_demorunner_threads_training_loop_hyperparameters(tmp_path: Path) -> None:
    """DemoRunner should honor training_loop hyperparameters from training.yaml."""

    # Prepare v2.1 experiment: copy default_curriculum into a temp directory.
    project_root = Path(__file__).parent.parent.parent.parent
    src_experiment = project_root / "configs" / "default_curriculum"
    experiment_dir = tmp_path / "experiment"
    shutil.copytree(src_experiment, experiment_dir)

    # Ensure brain.yaml uses huber loss with explicit delta (no hidden defaults).
    mutate_brain_yaml(experiment_dir, lambda brain: brain.update({"loss": {"type": "huber", "huber_delta": 1.0}}))

    level_name = "L0_0_minimal"
    training_path = experiment_dir / "levels" / level_name / "training.yaml"

    # Mutate training_loop hyperparameters for this test.
    training_data = yaml.safe_load(training_path.read_text())
    training_data["training"]["training_loop"]["train_frequency"] = 7
    training_data["training"]["training_loop"]["sequence_length"] = 5
    training_data["training"]["training_loop"]["max_grad_norm"] = 3.5
    training_data["training"]["training_loop"]["max_steps_per_episode"] = 15
    training_data["training"]["replay_buffer"].update(batch_size=4, min_size=4)
    training_path.write_text(yaml.safe_dump(training_data, sort_keys=False))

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
        assert population.train_frequency == 7
        assert population.sequence_length == 5
        assert population.max_grad_norm == pytest.approx(3.5)
        assert population.training_step_counter == population.total_steps // 7 == 2
