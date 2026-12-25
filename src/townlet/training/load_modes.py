"""Current native checkpoint requests, numeric publication identity and boundary agreement."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Literal, cast

LoadMode = Literal["learned_fresh_episode", "inference", "cross_universe_transfer"]
SaveReason = Literal["capture", "periodic", "final", "manual"]
MODE_GUARANTEES = (
    ("learned_fresh_episode", "restore_native_completed_or_initial_boundary"),
    ("inference", "read_current_policy_without_training_restore"),
    ("cross_universe_transfer", "validate_source_for_explicit_target_policy"),
)


def load_mode(value: object) -> LoadMode:
    if type(value) is not str or value not in dict(MODE_GUARANTEES):
        raise ValueError("request exactly one current checkpoint load mode")
    return cast(LoadMode, value)


def check_run_id(value: Any) -> str:
    if type(value) is not str or not value:
        raise ValueError("checkpoint run_id must be a nonempty string")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("checkpoint run_id must be valid UTF-8") from exc
    return value


def _number(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid checkpoint {name}")
    return value


def digest_identity(value: Any, name: str) -> str:
    if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"invalid checkpoint {name}")
    return value


@dataclass(frozen=True, slots=True)
class CheckpointBoundary:
    last_completed_episode: int | None
    next_episode: int
    completed_batch_episodes: int
    checkpoint_sequence: int
    save_reason: SaveReason
    mode: LoadMode

    @classmethod
    def from_native(cls, checkpoint: Mapping[str, Any], *, checkpoint_sequence: int, save_reason: SaveReason) -> CheckpointBoundary:
        try:
            boundary = checkpoint["native_boundary"]
            world = boundary["world_state"]
            kind = world["kind"]
            if kind != boundary["kind"] or kind not in ("INITIAL", "COMPLETED"):
                raise ValueError("invalid checkpoint boundary kind")
            next_episode = _number(world["next_batch_episode"], "world next episode")
            completed = _number(checkpoint["population_state"]["clock_ledger"]["completed_batch_episodes"], "completed batches")
            episode = _number(checkpoint["episode"], "episode")
            if episode != next_episode or completed != next_episode:
                raise ValueError("checkpoint boundary disagrees with world or population")
            last = world["completed_boundary_key"]
            closed = world["last_closed_episode"]
            if kind == "INITIAL":
                if next_episode or last is not None or closed is not None:
                    raise ValueError("initial checkpoint claims a completed episode")
            elif (
                next_episode == 0
                or _number(last, "completed boundary") != next_episode - 1
                or _number(closed["batch_episode"], "last closure") != last
            ):
                raise ValueError("completed checkpoint disagrees with last world closure")
            sequence = _number(checkpoint_sequence, "sequence")
            if type(save_reason) is not str or save_reason not in ("capture", "periodic", "final", "manual"):
                raise ValueError("invalid checkpoint save reason")
            if (sequence == 0) != (save_reason == "capture") or (save_reason == "periodic" and kind != "COMPLETED"):
                raise ValueError("checkpoint save reason disagrees with sequence or boundary")
            return cls(last, next_episode, completed, sequence, save_reason, "learned_fresh_episode")
        except (KeyError, TypeError) as exc:
            raise ValueError("malformed native checkpoint boundary") from exc

    @classmethod
    def validate(cls, checkpoint: Mapping[str, Any]) -> CheckpointBoundary:
        try:
            raw = checkpoint["checkpoint_boundary"]
            if type(raw) is not dict:
                raise ValueError("invalid checkpoint boundary mapping")
            result = cls.from_native(checkpoint, checkpoint_sequence=raw["checkpoint_sequence"], save_reason=raw["save_reason"])
            expected = asdict(result)
            if raw.keys() != expected.keys() or any(
                type(raw[key]) is not type(value) or raw[key] != value for key, value in expected.items()
            ):
                raise ValueError("checkpoint boundary fields disagree with native state")
            return result
        except (KeyError, TypeError) as exc:
            raise ValueError("incomplete checkpoint boundary") from exc


@dataclass(frozen=True, slots=True)
class CheckpointRef:
    path: Path
    run_id: str
    sequence: int
    next_episode: int
    sha256: str
    device: str
    """The device the run trained on, as its curiosity BANK records it (``source_device``)."""


def run_directory(directory: Path, run_id: str) -> Path:
    name = hashlib.sha256(check_run_id(run_id).encode("utf-8")).hexdigest()
    return directory / ("run-" + name)


def recording_root_locator(value: object, *, context: str) -> Path:
    """Read a canonical recording subtree locator relative to the run directory."""
    if type(value) is not str or "\0" in value:
        raise ValueError(f"Invalid recording root locator in {context}: {value!r}")
    path = Path(value)
    if not path.parts or path.is_absolute() or ".." in path.parts or path.as_posix() != value or is_reserved_checkpoint_name(path.parts[0]):
        raise ValueError(f"Invalid recording root locator in {context}: {value!r}")
    return path


# Discovery, recording sinks and evaluation reports share this reserved namespace.
# The old spelling is discovered only to refuse it, including in mixed stores.
CHECKPOINT_GLOBS = ("checkpoint_save*.pt", "checkpoint_ep*.pt")
CHECKPOINT_WRITER_LOCK = "writer.lock"
CHECKPOINT_STAGING_PREFIX = ".checkpoint-"


def is_checkpoint_member(name: str) -> bool:
    """Reserve every name matched by discovery, including malformed checkpoints and digests."""
    return any(fnmatchcase(name, pattern) or fnmatchcase(name, pattern + ".sha256") for pattern in CHECKPOINT_GLOBS)


def is_reserved_checkpoint_name(name: str) -> bool:
    """Top-level members the checkpoint writer creates, replaces or removes."""
    return name == CHECKPOINT_WRITER_LOCK or name.startswith(CHECKPOINT_STAGING_PREFIX) or is_checkpoint_member(name)


def check_checkpoint_sequence(sequence: object) -> None:
    if type(sequence) is not int or sequence <= 0:
        raise ValueError("Expected a positive checkpoint sequence")


def _checkpoint_name(sequence: int, next_episode: int) -> str:
    return f"checkpoint_save{sequence:05d}_next{next_episode:05d}.pt"


def checkpoint_path(directory: Path, *, run_id: str, sequence: int, next_episode: int) -> Path:
    check_checkpoint_sequence(sequence)
    _number(next_episode, "next episode")
    return run_directory(directory, run_id) / _checkpoint_name(sequence, next_episode)


def filename_boundary(path: Path) -> tuple[int, int]:
    """Read a canonical save sequence and the next batch episode from a publication name."""
    name = path.name
    if name.startswith("checkpoint_ep"):
        raise ValueError(
            f"Unsupported checkpoint filename {name!r}. Old filenames lack the next episode. "
            "Please retrain from scratch in a new output directory."
        )
    match = re.fullmatch(r"checkpoint_save([0-9]+)_next([0-9]+)\.pt", name)
    if match:
        sequence, next_episode = map(int, match.groups())
        if sequence > 0 and name == _checkpoint_name(sequence, next_episode):
            return sequence, next_episode
    raise ValueError(f"invalid checkpoint filename: {name!r}")


def publications(folder: Path) -> dict[int, Path]:
    found: dict[int, Path] = {}
    for pattern in CHECKPOINT_GLOBS:
        for path in folder.glob(pattern):
            sequence, _ = filename_boundary(path)
            if sequence in found:
                raise ValueError(f"ambiguous checkpoint sequence {sequence}")
            found[sequence] = path
    return found


def _publication_namespace(directory: Path, run_id: str) -> Path | None:
    folder = run_directory(directory, run_id)
    if folder.exists():
        return folder
    if publications(directory):
        raise ValueError("unscoped checkpoint files require offline inspection")
    return None


def select_rewind_checkpoint(directory: Path, *, run_id: str, sequence: int) -> CheckpointRef:
    """Resolve the episode of an explicit save under the same lock as its verification."""
    import fcntl

    from townlet.training.checkpoint_utils import _demo_checkpoint_lock, _load_publication

    check_checkpoint_sequence(sequence)
    folder = _publication_namespace(directory, run_id)
    if folder is not None:
        with _demo_checkpoint_lock(folder, operation=fcntl.LOCK_SH):
            target = publications(folder).get(sequence)
            if target is not None:
                # A damaged tail must not prevent an explicit rewind to an intact save.
                ref, _ = _load_publication(target, source_run_id=run_id)
                return ref
    raise ValueError(f"Missing checkpoint for rewind to save sequence {sequence} in {run_directory(directory, run_id)}")


def select_latest_checkpoint(directory: Path, *, run_id: str) -> CheckpointRef | None:
    """Return the highest publication, validated under the shared directory lock."""
    import fcntl

    from townlet.training.checkpoint_utils import _demo_checkpoint_lock, _latest_publication

    folder = _publication_namespace(directory, run_id)
    if folder is None:
        return None
    with _demo_checkpoint_lock(folder, operation=fcntl.LOCK_SH):
        return _latest_publication(publications(folder), run_id)


@dataclass(frozen=True, slots=True)
class RefusedSave:
    """The latest save, which could not be served. Two are equal when they say the same about the same save."""

    path: Path | None
    """None when the store does not say which save is its latest."""
    digest: str | None
    """The digest that the save was published under. None when it cannot be read."""
    reason: str
    file_state: tuple[int, ...] | None = field(compare=False)
    """The file's inode, size and time when its bytes may not match the digest, and otherwise None.

    A copy that is completed or repaired keeps its digest, so only these say that the file has changed.
    """

    def still(self, path: Path, digest: str | None) -> bool:
        """Whether the latest save is this one, with nothing about it that is new."""
        return (path, digest) == (self.path, self.digest) and self.file_state in (None, _file_state(path))


class CheckpointRefusedError(ValueError):
    """The latest save cannot be served. The fault lies with the save, and not with the reader."""

    def __init__(self, save: RefusedSave) -> None:
        super().__init__(save.reason)
        self.save = save


def _file_state(path: Path) -> tuple[int, ...]:
    try:
        found = path.stat()
    except OSError:
        return ()
    return found.st_ino, found.st_size, found.st_mtime_ns


def load_changed_checkpoint(
    directory: Path, *, run_id: str, current: tuple[Path | None, str | None], refused: RefusedSave | None
) -> tuple[CheckpointRef, dict[str, Any]] | None:
    """Peek at the latest path and digest, then decode only a publication that is neither ``current`` nor ``refused``.

    Peek and load use the same shared lock, so a rewind cannot swap the file
    between the digest comparison and the verified load. A save that cannot be read
    raises ``CheckpointRefusedError``.
    """
    import fcntl

    from townlet.training.checkpoint_utils import _demo_checkpoint_lock, _load_publication, read_publication_digest

    path: Path | None = None
    digest: str | None = None
    state: tuple[int, ...] = ()
    try:
        folder = _publication_namespace(directory, run_id)
        if folder is None:
            return None
        with _demo_checkpoint_lock(folder, operation=fcntl.LOCK_SH):
            found = publications(folder)
            if not found:
                return None
            path = found[max(found)]
            # Before the read, so that bytes arriving during it count as a change.
            state = _file_state(path)
            with suppress(ValueError):  # The load below says what is wrong with it.
                digest = read_publication_digest(path)
            if (path, digest) == current or (refused is not None and refused.still(path, digest)):
                return None
            return _load_publication(path, source_run_id=run_id)
    except ValueError as error:
        raise CheckpointRefusedError(RefusedSave(path, digest, str(error), state)) from error
