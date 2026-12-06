"""Persistent checkpoint identity for a selected metrics run."""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from townlet.config.world_roster import WorldRosterDeclaration, canonical_bytes
from townlet.training.load_modes import check_run_id, run_directory


@dataclass(frozen=True, slots=True)
class TrainingRun:
    run_id: str
    world_roster: WorldRosterDeclaration

    def encode(self) -> bytes:
        return canonical_bytes({"schema": "training-run-v1", "run_id": self.run_id, "world_roster": self.world_roster.to_dict()}) + b"\n"


def run_identity_path(db_path: Path) -> Path:
    db_path = db_path.resolve()
    return db_path.with_name(f"{db_path.name}.run.json")


def training_event_directory(db_path: Path, *, run_id: str) -> Path:
    return run_directory(db_path.resolve().parent / "tensorboard", run_id)


def read_training_run(db_path: Path) -> TrainingRun:
    """Read the selected run declaration without creating any files."""
    path = run_identity_path(db_path)
    try:
        content = path.read_bytes()
        record = json.loads(content)
        if type(record) is not dict or record.keys() != {"schema", "run_id", "world_roster"} or record["schema"] != "training-run-v1":
            raise ValueError("unexpected run declaration schema")
        result = TrainingRun(check_run_id(record["run_id"]), WorldRosterDeclaration.from_dict(record["world_roster"]))
        if result.encode() != content:
            raise ValueError("run declaration must be canonical")
    except (TypeError, ValueError, OSError) as error:
        raise ValueError(f"invalid or missing training run declaration for {db_path}") from error
    return result


def admit_training_run(db_path: Path, *, world_roster: WorldRosterDeclaration) -> TrainingRun:
    """Create a run once, publishing only a complete declaration to readers."""
    if not run_identity_path(db_path).exists() and not db_path.exists():
        _create_declaration(db_path, TrainingRun(uuid4().hex, world_roster))
    return _validate_training_run(db_path, world_roster)


def stage_training_run(db_path: Path, *, world_roster: WorldRosterDeclaration) -> TrainingRun:
    """Select an existing declaration or propose a new one without publishing it."""
    if not run_identity_path(db_path).exists() and not db_path.exists():
        return TrainingRun(uuid4().hex, world_roster)
    return _validate_training_run(db_path, world_roster)


def publish_training_run(db_path: Path, run: TrainingRun) -> None:
    """Publish the exact staged run while the owner holds both writer locks."""
    if not run_identity_path(db_path).exists() and not db_path.exists():
        _create_declaration(db_path, run)
    if read_training_run(db_path) != run:
        raise ValueError("training run declaration changed")


def _create_declaration(db_path: Path, proposed: TrainingRun) -> bool:
    path = run_identity_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-") as temp:
        temp.write(proposed.encode())
        temp.flush()
        os.fsync(temp.fileno())
        try:
            os.link(temp.name, path)
        except FileExistsError:
            return False
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return True


def _validate_training_run(db_path: Path, world_roster: WorldRosterDeclaration) -> TrainingRun:
    run = read_training_run(db_path)
    if run.world_roster != world_roster:
        raise ValueError("training run world roster differs from supplied declaration")
    return run
