"""Persistent checkpoint identity for a selected metrics run."""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from townlet.config.world_roster import WorldRosterDeclaration, canonical_bytes, canonical_hash
from townlet.training.load_modes import check_run_id, run_directory

TRANSFER_REPORT_SCHEMA = "policy-transfer-v3"


@dataclass(frozen=True, slots=True)
class TrainingRun:
    run_id: str
    world_roster: WorldRosterDeclaration

    def encode(self) -> bytes:
        return canonical_bytes({"schema": "training-run-v1", "run_id": self.run_id, "world_roster": self.world_roster.to_dict()}) + b"\n"


def run_identity_path(db_path: Path) -> Path:
    db_path = db_path.resolve()
    return db_path.with_name(f"{db_path.name}.run.json")


def transfer_report_path(db_path: Path) -> Path:
    """A transfer report follows the metrics run even when its checkpoint store changes."""
    db_path = db_path.resolve()
    return db_path.with_name(f"{db_path.name}.transfer.json")


def publish_transfer_report(db_path: Path, run: TrainingRun, report: str) -> None:
    """Record the transfer before publishing a run that must never restart from a seed."""
    path = transfer_report_path(db_path)
    contents = json.loads(report)
    record = {"schema": TRANSFER_REPORT_SCHEMA, "run_id": run.run_id, "report": contents, "report_hash": canonical_hash(contents)}
    if not _publish_new_file(path, canonical_bytes(record) + b"\n"):
        raise ValueError(f"Policy transfer report already exists at {path}. Use an unused metrics database.")


def require_transfer_checkpoint(db_path: Path, *, run_id: str, has_checkpoint: bool) -> str | None:
    """Never admit an interrupted transfer as an ordinary random initialization."""
    path = transfer_report_path(db_path)
    if not os.path.lexists(path):
        return None
    if not has_checkpoint:
        raise ValueError(
            f"Policy transfer at {path} has no published receiver checkpoint. "
            "Restore the receiver checkpoint and digest, or repeat the transfer with a new metrics database."
        )
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Invalid policy transfer report at {path}")
    try:
        record = json.loads(path.read_bytes())
        if type(record) is dict and record.get("schema") != TRANSFER_REPORT_SCHEMA:
            found = record.get("schema")
            raise ValueError(f"It is {found!r} and this version reads {TRANSFER_REPORT_SCHEMA!r}. Repeat the transfer in a new run.")
        if (
            type(record) is not dict
            or record.keys() != {"schema", "run_id", "report", "report_hash"}
            or record["run_id"] != run_id
            or type(record["report"]) is not dict
            or record["report_hash"] != canonical_hash(record["report"])
        ):
            raise ValueError("Transfer report does not identify the receiver")
        return str(record["report_hash"])
    except (ValueError, OSError) as error:
        raise ValueError(f"Invalid or mismatched policy transfer report at {path}. {error}") from error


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


def stage_training_run(db_path: Path, *, world_roster: WorldRosterDeclaration) -> TrainingRun:
    """Select an existing declaration or propose a new one without publishing it."""
    if not run_identity_path(db_path).exists() and not db_path.exists():
        return TrainingRun(uuid4().hex, world_roster)
    return _validate_training_run(db_path, world_roster)


def publish_training_run(db_path: Path, run: TrainingRun) -> None:
    """Publish the exact staged run while the owner holds both writer locks."""
    if not run_identity_path(db_path).exists() and not db_path.exists():
        _publish_new_file(run_identity_path(db_path), run.encode())
    if read_training_run(db_path) != run:
        raise ValueError("training run declaration changed")


def _publish_new_file(path: Path, content: bytes) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-") as temp:
        temp.write(content)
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
        raise ValueError("training run world roster differs from compiled run identity")
    return run
