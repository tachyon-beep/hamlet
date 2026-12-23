"""Immutable results for accepted recording work, and the errors of a recording that failed."""

import queue
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

StorageMode = Literal["file_only", "indexed"]


class RecordingPublicationError(RuntimeError):
    """Read-only observations of a failed, non-atomic publication."""

    def __init__(self, *, phase, cause, path, index_id, canonical_state, index_state):
        self._phase, self._cause = phase, cause
        self._path, self._index_id = path, index_id
        self._canonical_state, self._index_state = canonical_state, index_state
        super().__init__(f"Recording publication failed during {phase}: {type(cause).__name__}: {cause}; artifact={path}")

    @property
    def phase(self):
        return self._phase

    @property
    def cause(self):
        return self._cause

    @property
    def path(self):
        return self._path

    @property
    def index_id(self):
        return self._index_id

    @property
    def canonical_state(self):
        return self._canonical_state

    @property
    def index_state(self):
        return self._index_state


class RecordingQueueFullError(queue.Full):
    """The bounded queue cannot accept the next frame or the end of an episode."""

    def __init__(self, *, episode: int, max_queue_size: int):
        super().__init__(
            f"Recording failed in episode {episode}: the queue already holds recording.max_queue_size={max_queue_size} entries "
            "that are not written yet. Raise max_queue_size, or write to a faster disk."
        )


class RecordingWriteError(RuntimeError):
    """An earlier episode was not recorded, so the recorder accepts no more work."""

    def __init__(self, *, error: Exception, output_dir: str):
        super().__init__(f"Recording failed (recording.output_dir={output_dir!r}): {error}")


@dataclass(frozen=True)
class RecordingTicket:
    sequence: int
    episode: int
    lane: int


@dataclass(frozen=True)
class RecordingReceipt:
    ticket: RecordingTicket
    status: Literal["persisted", "not_selected", "discarded", "failed"]
    path: Path | None
    index_id: int | None
    error: Exception | None
    storage_mode: StorageMode


class RecordingDrainError(RuntimeError):
    """Retain the failed tickets and the actual failures of one closed admission set."""

    def __init__(self, run_id, receipts, errors, *, output_dir: str):
        self._run_id = run_id
        self._receipts = tuple(receipt for receipt in receipts if receipt.status == "failed")
        self._errors = tuple(errors)
        identities = "; ".join(f"{receipt.ticket}: {receipt.path}: {receipt.error}" for receipt in self._receipts)
        causes = "; ".join(str(error) for error in self._errors)
        super().__init__(f"Recording failed for run {run_id!r} (recording.output_dir={output_dir!r}): {causes}. Failed work: {identities}")

    @property
    def run_id(self):
        return self._run_id

    @property
    def receipts(self):
        return self._receipts

    @property
    def errors(self):
        return self._errors
