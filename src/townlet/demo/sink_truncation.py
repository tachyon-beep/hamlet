"""Idempotent removal of file sinks beyond a verified checkpoint boundary."""

import os
import re
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from tensorboard.backend.event_processing.event_file_loader import RawEventFileLoader  # type: ignore[import-untyped]
from tensorboard.compat.proto.event_pb2 import Event  # type: ignore[import-untyped]

from townlet.training.tensorboard_segments import event_segment

_RECORDING_NAME = re.compile(r"episode_([0-9]+)\.msgpack(?:\.lz4)?")


def require_checkpoint_namespace(store: Path, namespace: Path) -> None:
    owner, resolved = store.resolve(), namespace.resolve()
    if resolved == owner or not resolved.is_relative_to(owner):
        raise ValueError(f"Checkpoint namespace escapes its checkpoint store {store}: {namespace}")


def require_output_directory(path: Path) -> None:
    """Check an existing directory or the ancestor of a not-yet-created directory."""
    for candidate in (path, *path.parents):
        try:
            candidate.stat()
        except NotADirectoryError:
            continue
        except FileNotFoundError:
            if not candidate.is_symlink():
                continue
        if not candidate.is_dir():
            raise ValueError(f"Output path is not a directory: {candidate}")
        break


@dataclass(frozen=True)
class RecordingCut:
    lane: Path
    root_stat: os.stat_result
    lane_stat: os.stat_result
    files: tuple[tuple[str, os.stat_result], ...]


def plan_recording_cleanup(namespace: Path, *, saved_roots: set[Path], next_episode: int) -> tuple[RecordingCut, ...]:
    """Plan cuts only in explicitly admitted, run-relative recording subtrees."""
    cut: list[RecordingCut] = []
    owner = namespace.resolve()
    for locator in sorted(saved_roots):
        root = owner / locator
        resolved = root.resolve()
        if not resolved.is_relative_to(owner):
            raise ValueError(f"Scoped recording namespace escapes the run directory: {root}")
        if resolved != root:
            raise ValueError(f"Admitted recording root was redirected: {root}")
        cut.extend(recording_files_to_truncate(root, next_episode=next_episode))
    return tuple(sorted(cut, key=lambda entry: entry.lane))


def recording_files_to_truncate(root: Path, *, next_episode: int) -> tuple[RecordingCut, ...]:
    require_output_directory(root)
    try:
        root_stat = root.lstat()
    except FileNotFoundError:
        return ()
    if not stat.S_ISDIR(root_stat.st_mode):
        raise ValueError(f"Invalid recording root: {root}")
    cut = []
    for lane in root.glob("lane-*"):
        lane_stat = lane.lstat()
        if not stat.S_ISDIR(lane_stat.st_mode) or not re.fullmatch(r"lane-(?:0|[1-9][0-9]*)", lane.name):
            raise ValueError(f"Invalid recording lane directory: {lane}")
        files = []
        for path in lane.iterdir():
            staged = path.name.startswith(".recording-")
            recording = path.name.startswith("episode_") and ".msgpack" in path.name
            if not (staged or recording):
                continue
            file_stat = path.lstat()
            if not stat.S_ISREG(file_stat.st_mode):
                raise ValueError(f"Invalid recording file: {path}")
            if not staged:
                match = _RECORDING_NAME.fullmatch(path.name)
                if match is None or match[1] != f"{int(match[1]):06d}":
                    raise ValueError(f"Invalid recording filename: {path}")
                if int(match[1]) < next_episode:
                    continue
            files.append((path.name, file_stat))
        if files:
            cut.append(RecordingCut(lane, root_stat, lane_stat, tuple(sorted(files))))
    return tuple(cut)


@contextmanager
def _verified_directory(path: Path, expected: os.stat_result, parent: int | None) -> Iterator[int]:
    try:
        fd = os.open(path if parent is None else path.name, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW, dir_fd=parent)
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise ValueError(f"Recording directory changed after planning: {path}") from exc
    try:
        if not os.path.samestat(expected, os.fstat(fd)):
            raise ValueError(f"Recording directory changed after planning: {path}")
        yield fd
    finally:
        os.close(fd)


def truncate_recording_files(cuts: tuple[RecordingCut, ...]) -> None:
    """Resolve each name relative to its verified lane through the unlink."""
    for cut in cuts:
        with (
            _verified_directory(cut.lane.parent, cut.root_stat, None) as root,
            _verified_directory(cut.lane, cut.lane_stat, root) as lane,
        ):
            for name, expected in cut.files:
                actual = os.stat(name, dir_fd=lane, follow_symlinks=False)
                if not os.path.samestat(expected, actual):
                    raise ValueError(f"Recording file changed after planning: {cut.lane / name}")
                os.unlink(name, dir_fd=lane)


def _judge_boundary_events(path: Path, *, next_episode: int, status: str) -> tuple[bool, bool]:
    """Keep final data at this sequence, but not a later, uncheckpointed batch."""
    terminal_found = False
    boundary_episode = max(0, next_episode - 1)
    for record in RawEventFileLoader(str(path)).Load():
        event = Event.FromString(record)
        for value in event.summary.value:
            if value.tag == "Owned/Batch/text_summary" and event.step >= next_episode:
                return False, False
            if value.tag == "Owned/Terminal_Status/text_summary":
                if event.step != boundary_episode or list(value.tensor.string_val) != [status.encode()]:
                    return False, False
                terminal_found = True
    return True, terminal_found


def event_files_to_truncate(
    directory: Path, *, sequence: int, next_episode: int, terminal_status: str | None
) -> tuple[tuple[Path, ...], bool]:
    require_output_directory(directory)
    cut = []
    terminal_found = False
    for path in directory.glob("events.out.tfevents.*"):
        index = event_segment(path)
        if not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError(f"Invalid TensorBoard event file: {path}")
        if index > sequence:
            cut.append(path)
        elif index == sequence:
            if terminal_status is None:
                cut.append(path)
            else:
                keep, has_terminal = _judge_boundary_events(path, next_episode=next_episode, status=terminal_status)
                if not keep:
                    cut.append(path)
                terminal_found |= has_terminal
    return tuple(cut), terminal_found


def truncate_events(paths: tuple[Path, ...]) -> None:
    for path in paths:
        path.unlink()
