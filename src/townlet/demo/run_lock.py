"""Exclusive trainer ownership of both independently movable halves of a run."""

import fcntl
import hashlib
import os
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from threading import Lock

from townlet.training.load_modes import CHECKPOINT_WRITER_LOCK

_descriptors: set[int] = set()
_guard = Lock()


def _close_in_child() -> None:
    for descriptor in _descriptors:
        os.close(descriptor)
    _descriptors.clear()
    _guard.release()


os.register_at_fork(before=_guard.acquire, after_in_parent=_guard.release, after_in_child=_close_in_child)


@contextmanager
def _writer_lock(path: Path) -> Iterator[None]:
    pid = os.getpid()
    with _guard:
        descriptor = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        _descriptors.add(descriptor)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            holder = os.pread(descriptor, 32, 0).decode("ascii", errors="replace").strip()
            if not holder:
                holder = "unknown"
            raise BlockingIOError(f"Run is being written by pid {holder} ({path})") from error
        os.pwrite(descriptor, f"{pid}\n".encode("ascii"), 0)
        os.ftruncate(descriptor, len(str(pid)) + 1)
        yield
    finally:
        if os.getpid() == pid:
            with _guard:
                _descriptors.remove(descriptor)
                os.close(descriptor)


@contextmanager
def _lock_path(path: Path) -> Iterator[None]:
    """Lock the destination without creating any of its output directories."""
    path = path.parent.resolve() / path.name
    name = f".townlet-{hashlib.sha256(os.fsencode(path)).hexdigest()}.lock"
    candidates = (path, *(parent / name for parent in list(path.parents)[1:]))
    if not any(candidate.exists() for candidate in candidates):
        candidate = next(candidate for candidate in candidates if candidate.parent.is_dir())
        fd = os.open(candidate, os.O_CREAT | os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        os.close(fd)
    # Recheck after creating our candidate. If two contenders chose different
    # ancestors as directories appeared, the later one sees the earlier file.
    # Never unlink or migrate a lock file while it could still be held.
    present = tuple(candidate for candidate in candidates if candidate.exists())
    if not present:
        raise FileNotFoundError(f"Run writer lock disappeared: {path}")
    with ExitStack() as locks:
        for candidate in present:
            locks.enter_context(_writer_lock(candidate))
        yield


@contextmanager
def run_writer_lock(db_path: Path, *, checkpoint_namespace: Callable[[], Path]) -> Iterator[None]:
    """Lock metrics first, then resolve and lock the namespace under that lock."""
    db_path = db_path.resolve()
    with _lock_path(db_path.with_name(f"{db_path.name}.writer.lock")):
        with _lock_path(checkpoint_namespace() / CHECKPOINT_WRITER_LOCK):
            yield
