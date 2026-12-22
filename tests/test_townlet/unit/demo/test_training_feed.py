"""The feed file keeps a fixed size, overwrites its oldest records and never passes off a lost record as real."""

import fcntl
import os
import stat
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from townlet.demo.training_feed import (
    FEED_VERSION,
    MIN_FEED_BYTES,
    FeedIdentity,
    FeedReader,
    FeedRequest,
    FeedState,
    FeedWatch,
    FeedWriter,
    _encode,
    feed_path,
)
from townlet.demo.viewer_sessions import TrainingSource

ATTEMPT = "ab" * 16


def _writer(path: Path, limit: int = MIN_FEED_BYTES) -> FeedWriter:
    return FeedWriter(path, FeedIdentity("feed", "run", "L0", "w1", 1, limit))


def _entry(number: int, floats: int = 300) -> dict:
    """The stored form only needs observations. The number identifies the record."""
    reading = {"observation": [float(number)] * floats}
    return {"tick": number, "entry": reading, "successor": reading}


def _append(writer: FeedWriter, numbers) -> None:
    for number in numbers:
        writer.append(_encode(_entry(number)), attempt_id=ATTEMPT, attempt_first=0)


def test_a_full_feed_keeps_its_size_and_the_newest_records(tmp_path: Path) -> None:
    path = tmp_path / "feed"
    writer = _writer(path)
    assert path.stat().st_size == MIN_FEED_BYTES and stat.S_IMODE(path.stat().st_mode) == 0o600
    reader = FeedReader(path)
    assert reader.state.latest == -1
    for latest in range(100):
        # Records of changing size wrap at a different place on every lap.
        writer.append(_encode(_entry(latest, floats=100 + 37 * (latest % 9))), attempt_id=ATTEMPT, attempt_first=0)
        state = reader.refresh()
        assert state.latest == latest
        for cursor in range(state.first, latest + 1):
            slot, entry = reader.read(cursor)
            assert (slot.cursor, slot.attempt_id, entry["tick"], entry["successor"]["observation"][0]) == (cursor, ATTEMPT, cursor, cursor)
    assert path.stat().st_size == MIN_FEED_BYTES
    assert 0 < state.first < 80
    assert {reader.read(cursor) for cursor in range(state.first)} == {"overwritten"}
    assert reader.read(100) == "not recorded"


def test_a_decision_that_was_not_recorded_keeps_its_place(tmp_path: Path) -> None:
    writer = _writer(tmp_path / "feed")
    _append(writer, [0])
    writer.append(None, attempt_id=ATTEMPT, attempt_first=0)
    _append(writer, [2])
    reader = FeedReader(tmp_path / "feed")
    assert (reader.state.latest, reader.state.dropped) == (2, 1)
    assert reader.read(1) == "not recorded"
    assert reader.read(2)[1]["tick"] == 2


def test_a_record_overwritten_during_the_read_is_a_gap(tmp_path: Path) -> None:
    writer = _writer(tmp_path / "feed")
    _append(writer, [0])
    reader = FeedReader(tmp_path / "feed")
    slot = reader.slot(0)
    with (tmp_path / "feed").open("r+b") as stream:
        stream.seek(slot.offset + slot.length // 2)
        stream.write(b"\xff\x00\xff")
    assert reader.read(0) == "overwritten"


def test_a_state_caught_halfway_leaves_the_previous_one(tmp_path: Path) -> None:
    writer = _writer(tmp_path / "feed")
    _append(writer, [0, 1])
    reader = FeedReader(tmp_path / "feed")
    before = reader.state
    writer.publish(accepted=7)
    with (tmp_path / "feed").open("r+b") as stream:
        stream.seek(4096 + writer.state.revision % 2 * 512 + 20)
        stream.write(b"\x00\x01\x02")
    assert reader.refresh() == before


def test_an_attempts_last_decision_is_found_between_its_neighbours(tmp_path: Path) -> None:
    writer = _writer(tmp_path / "feed")
    lengths = (3, 1, 4)
    for number, length in enumerate(lengths, start=1):
        writer.publish(attempt=number)
        _append(writer, range(length))
        reader = FeedReader(tmp_path / "feed")
        firsts = [sum(lengths[:index]) for index in range(number)]
        assert [reader.last_cursor(index + 1, since=first) for index, first in enumerate(firsts)] == [
            first + count - 1 for first, count in zip(firsts, lengths, strict=False)
        ]


def test_a_reader_tells_a_living_writer_from_one_that_closed_and_one_that_vanished(tmp_path: Path) -> None:
    path = tmp_path / "feed"
    writer = _writer(path)
    reader, greedy = FeedReader(path), FeedReader(path)
    assert reader.end() is None
    # Even a reader that keeps the lock it only means to test cannot take the writer's or stand in its way.
    with pytest.raises(BlockingIOError):
        fcntl.flock(greedy._descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
    writer.publish(attempt=1)
    writer.close()
    fcntl.flock(greedy._descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
    assert reader.end() == "unknown" and reader.state.standing(1) == "open"
    successor = _writer(path)
    successor.publish(attempt=1)
    assert reader.end() == "unknown"
    follower = FeedReader(path)
    assert follower.end() is None
    successor.publish(ended="complete")
    assert follower.end() == "complete"
    successor.close()
    assert follower.end() == "complete"
    for open_reader in (reader, greedy, follower):
        open_reader.close()


def test_a_late_save_does_not_claim_the_next_attempts_decisions(tmp_path: Path) -> None:
    """The feed has overwritten the first attempt by the time a save holds it. Its end is known from the next start."""

    def append(first: int, numbers) -> None:
        for number in numbers:
            entry = {**_entry(number), "episode_reward": 1.0, "stage": 0, "layout": {}, "events": {"world_episode_seq": 1}}
            writer.append(_encode(entry), attempt_id=ATTEMPT, attempt_first=first)

    def standing() -> list[tuple]:
        return [(message["status"], message["first_cursor"], message["last_cursor"]) for message in source.changes()]

    writer = _writer(tmp_path / "feed")
    writer.publish(attempt=1)
    append(0, range(3))
    source = TrainingSource(FeedReader(tmp_path / "feed"), SimpleNamespace(decision=lambda entry, **identity: {}), None)  # type: ignore[arg-type]
    source.read(0)
    writer.publish(accepted=1)
    assert standing() == [("accepted", 0, 2)]
    writer.publish(attempt=2)
    append(3, [3])
    source.read(3)
    append(3, range(4, 100))
    assert source.range()[0] > 4
    writer.publish(retained=1)
    assert standing() == [("retained", 0, 2)]
    source.close()


def test_the_current_feed_is_opened_once_and_again_only_when_another_takes_its_place(tmp_path: Path, monkeypatch) -> None:
    opened: list[Path] = []
    initialise = FeedReader.__init__
    monkeypatch.setattr(FeedReader, "__init__", lambda self, path: (opened.append(path), initialise(self, path))[1])
    path = feed_path(tmp_path / "metrics.db")
    watch = FeedWatch(tmp_path / "metrics.db")
    with pytest.raises(FileNotFoundError):
        watch.reader()
    first = _writer(path)
    readers = {watch.reader() for _ in range(5)}
    assert len(readers) == len(opened) == 1
    first.publish(attempt=3)
    assert watch.reader().refresh().attempt == 3 and len(opened) == 1
    _writer(path)
    assert watch.reader() not in readers and watch.reader().state.attempt == 0 and len(opened) == 2
    # A file that cannot be read is refused again without being opened again.
    (tmp_path / "other").write_bytes(b"another format" * 1000)
    os.replace(tmp_path / "other", path)
    for _ in range(5):
        with pytest.raises(ValueError, match="not a training feed"):
            watch.reader()
    assert len(opened) == 3
    watch.close()


def test_standing_follows_the_order_of_acceptance() -> None:
    state = FeedState(attempt=5, accepted=4, retained=2, withdrawn=5)
    assert [state.standing(number) for number in range(1, 6)] == ["retained", "retained", "accepted", "accepted", "withdrawn"]
    assert FeedState(attempt=1).standing(1) == "open"


def test_a_new_feed_replaces_the_file_under_its_readers(tmp_path: Path) -> None:
    path = tmp_path / "feed"
    first = _writer(path)
    _append(first, [0])
    reader = FeedReader(path)
    assert not reader.replaced()
    _writer(path)
    assert reader.replaced()
    assert reader.read(0)[1]["tick"] == 0
    path.unlink()
    assert reader.replaced()


@pytest.mark.parametrize("limit", [0, MIN_FEED_BYTES - 1, 1e6])
def test_a_feed_too_small_to_be_useful_is_refused(limit) -> None:
    with pytest.raises(ValueError, match="at least 65536 bytes"):
        FeedRequest("w0", limit)


def test_another_feed_version_is_refused_with_a_reason(tmp_path: Path) -> None:
    _writer(tmp_path / "feed")
    descriptor = os.open(tmp_path / "feed", os.O_RDWR)
    os.pwrite(descriptor, struct.pack("<I", FEED_VERSION + 1), 8)
    os.close(descriptor)
    with pytest.raises(ValueError, match=f"version {FEED_VERSION + 1} training feed. This release reads version {FEED_VERSION}"):
        FeedReader(tmp_path / "feed")
    (tmp_path / "other").write_bytes(b"x" * 8192)
    with pytest.raises(ValueError, match="is not a training feed"):
        FeedReader(tmp_path / "other")
