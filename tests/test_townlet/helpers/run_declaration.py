"""Fixture builder for a published run declaration, through the production stage/publish pair."""

from pathlib import Path

from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.run_identity import TrainingRun, publish_training_run, stage_training_run


def declare_training_run(db_path: Path, *, world_roster: WorldRosterDeclaration) -> TrainingRun:
    """Select the existing declaration, or stage and publish a new one, as the runner does under its locks."""
    run = stage_training_run(db_path, world_roster=world_roster)
    publish_training_run(db_path, run)
    return run
