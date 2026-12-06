"""The pair of writer locks protects both portable halves of one run."""

import os
from contextlib import closing

import pytest


def test_both_halves_are_locked_and_partial_acquisition_releases_db(tmp_path):
    from townlet.demo.run_lock import run_writer_lock

    db = tmp_path / "metrics.db"
    other_db = tmp_path / "copy.db"
    namespace = tmp_path / "run-hash"
    other_namespace = tmp_path / "run-other"
    namespace.mkdir()
    other_namespace.mkdir()
    with run_writer_lock(db, checkpoint_namespace=lambda: namespace):
        for contender, store in ((db, other_namespace), (other_db, namespace)):
            with pytest.raises(BlockingIOError, match=f"pid {os.getpid()}"):
                with run_writer_lock(contender, checkpoint_namespace=lambda: store):
                    pytest.fail("second writer acquired a held run half")
        with run_writer_lock(other_db, checkpoint_namespace=lambda: other_namespace):
            pass
    assert (tmp_path / "metrics.db.writer.lock").is_file()
    assert (namespace / "writer.lock").is_file()
    with run_writer_lock(db, checkpoint_namespace=lambda: namespace):
        pass


def test_locking_missing_paths_creates_only_lock_files(tmp_path):
    from townlet.demo.run_lock import run_writer_lock

    db = tmp_path / "outputs" / "metrics.db"
    namespace = tmp_path / "store" / "run-hash"
    with run_writer_lock(db, checkpoint_namespace=lambda: namespace):
        assert not db.parent.exists()
        assert not namespace.parent.exists()
        # A contender must still find both locks after the directories appear.
        db.parent.mkdir()
        namespace.mkdir(parents=True)
        for contender, store in ((db, tmp_path / "other"), (tmp_path / "copy.db", namespace)):
            with pytest.raises(BlockingIOError, match=f"pid {os.getpid()}"):
                with run_writer_lock(contender, checkpoint_namespace=lambda: store):
                    pytest.fail("second writer bypassed a lock in an ancestor")


def test_forked_child_does_not_keep_either_lock(tmp_path):
    from townlet.demo.run_lock import run_writer_lock

    db = tmp_path / "metrics.db"
    namespace = tmp_path / "run-hash"
    read_fd, write_fd = os.pipe()
    ready_read, ready_write = os.pipe()
    with closing(os.fdopen(write_fd, "wb")), closing(os.fdopen(ready_read, "rb")) as ready:
        with run_writer_lock(db, checkpoint_namespace=lambda: namespace):
            pid = os.fork()
            if pid == 0:
                os.close(write_fd)
                os.write(ready_write, b"1")
                os.read(read_fd, 1)
                os._exit(0)
            os.close(read_fd)
            os.close(ready_write)
            assert ready.read(1) == b"1"
        with run_writer_lock(db, checkpoint_namespace=lambda: namespace):
            assert os.waitpid(pid, os.WNOHANG) == (0, 0)
    assert os.waitpid(pid, 0) == (pid, 0)
