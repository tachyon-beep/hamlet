"""One restricted reader opens every save."""

import io
import os
import random
import re
import threading
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import torch

from townlet.training import checkpoint_utils
from townlet.training.checkpoint_utils import CHECKPOINT_FORMAT_VERSION, read_checkpoint
from townlet.training.prioritized_replay_buffer import PrioritizedReplayBuffer
from townlet.training.save_reader import UnreadableSaveError, read_save, recorded_version, require_plain_save

CPU = torch.device("cpu")


class RunsWhenLoaded:
    """Make a directory if anything ever builds this object."""

    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self):
        return os.mkdir, (str(self.marker),)


def _stream(value) -> io.BytesIO:
    stream = io.BytesIO()
    torch.save(value, stream)
    stream.seek(0)
    return stream


def _plain_save() -> dict:
    state = OrderedDict(weights=torch.arange(4.0), mask=torch.tensor([True, False]))
    state._metadata = {"": {"version": 1}}
    return {
        "version": CHECKPOINT_FORMAT_VERSION,
        "network": state,
        "scale": np.float32(0.1),
        "words": np.arange(624, dtype=np.uint32),
        "python": (3, tuple(range(625)), None),
        "other": [None, False, 2**100, 1.5, "label", b"raw", {(0, 1): "tuple key"}],
    }


def test_an_ordinary_save_comes_back_with_the_same_values_and_types(tmp_path):
    saved = _plain_save()
    path = tmp_path / "save.pt"
    torch.save(saved, path)
    for source in (path, _stream(saved)):
        loaded = read_save(source, device=CPU)
        assert type(loaded["network"]) is OrderedDict and loaded["network"]._metadata == {"": {"version": 1}}
        assert all(torch.equal(loaded["network"][name], value) for name, value in saved["network"].items())
        assert type(loaded["scale"]) is np.float32 and loaded["scale"] == saved["scale"]
        assert loaded["words"].dtype == np.uint32 and np.array_equal(loaded["words"], saved["words"])
        assert loaded["python"] == saved["python"] and loaded["other"] == saved["other"]


def test_an_object_that_runs_code_is_named_and_never_runs(tmp_path):
    marker = tmp_path / "ran"
    path = tmp_path / "save.pt"
    torch.save({**_plain_save(), "timestamp": RunsWhenLoaded(marker)}, path)
    with pytest.raises(ValueError, match=r"unsupported content posix\.mkdir"):
        read_checkpoint(path, device=CPU)
    assert not marker.exists()
    # The same file runs its object when it is opened without the restriction.
    torch.load(path, weights_only=False)
    assert marker.is_dir()


@pytest.mark.parametrize(
    ("value", "named"),
    [
        (Fraction(1, 3), "fractions.Fraction"),
        (np.arange(3, dtype=np.int64), "numpy.dtypes.Int64DType"),
        (np.float64(0.5), "numpy.dtypes.Float64DType"),
        (np.arange(3, dtype=np.float32), "numpy.ndarray of 1 dimensions and dtype float32 at nested.0"),
        (np.zeros((2, 2), dtype=np.uint32), "numpy.ndarray of 2 dimensions and dtype uint32 at nested.0"),
        (Counter("ab"), "collections.Counter at nested.0"),
        ({1, 2}, "builtins.set at nested.0"),
        (complex(1, 2), "builtins.complex at nested.0"),
        (torch.Size([2]), "torch.Size at nested.0"),
        (torch.nn.Parameter(torch.ones(2)), "torch.nn.parameter.Parameter at nested.0"),
        (torch.ones(2).to_sparse(), "tensor representation at nested.0"),
        (torch.ones(2, device="meta"), "tensor representation at nested.0"),
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_anything_outside_the_allowlist_is_refused_by_name(value, named):
    with pytest.raises(UnreadableSaveError) as refused:
        read_save(_stream({"nested": [value]}), device=CPU)
    assert f"unsupported content {named}" in str(refused.value)
    assert "weights_only" not in str(refused.value), "the message must not recommend the unrestricted mode"


def test_a_tensor_that_replaces_its_own_methods_is_refused():
    tensor = torch.ones(2)
    tensor.numel = "not a method"
    with pytest.raises(UnreadableSaveError, match="tensor representation at nested"):
        read_save(_stream({"nested": tensor}), device=CPU)


@pytest.mark.parametrize("content", [b"", b"not an archive", b"PK\x03\x04 cut short"])
def test_a_file_that_is_no_save_is_refused(tmp_path, content):
    path = tmp_path / "save.pt"
    path.write_bytes(content)
    with pytest.raises(UnreadableSaveError, match="not an archive written by torch.save"):
        read_save(path, device=CPU)
    assert recorded_version(path) is None


def test_the_old_single_stream_format_is_refused(tmp_path):
    marker = tmp_path / "ran"
    path = tmp_path / "save.pt"
    torch.save(RunsWhenLoaded(marker), path, _use_new_zipfile_serialization=False)
    with pytest.raises(UnreadableSaveError, match="not an archive written by torch.save"):
        read_save(path, device=CPU)
    assert not marker.exists()


def test_a_single_stream_save_with_an_archive_behind_it_is_refused(tmp_path):
    """PyTorch would decode the stream at the front, and the archive at the end is what makes the file look like a save."""
    old, path = io.BytesIO(), tmp_path / "save.pt"
    torch.save({"front": 1}, old, _use_new_zipfile_serialization=False)
    path.write_bytes(old.getvalue() + _stream(_plain_save()).getvalue())
    for source in (path, io.BytesIO(path.read_bytes())):
        with pytest.raises(UnreadableSaveError, match="not an archive written by torch.save"):
            read_save(source, device=CPU)


@pytest.mark.parametrize("replacement", [5, OrderedDict])
def test_a_state_dict_that_replaces_its_own_methods_is_refused(replacement):
    class Replaces:
        def __reduce__(self):
            return OrderedDict, (), {"items": replacement}

    with pytest.raises(UnreadableSaveError, match="unsupported content state-dict attributes at network"):
        read_save(_stream({"network": Replaces()}), device=CPU)


def test_a_type_registered_elsewhere_in_the_process_is_still_refused():
    with torch.serialization.safe_globals([Fraction]):
        before = frozenset(torch.serialization.get_safe_globals())
        stream = _stream({"value": Fraction(1, 3)})
        # PyTorch itself would now build the object.
        assert torch.load(stream, weights_only=True) == {"value": Fraction(1, 3)}
        with pytest.raises(UnreadableSaveError, match=r"unsupported content fractions\.Fraction"):
            read_save(stream, device=CPU)
        assert frozenset(torch.serialization.get_safe_globals()) == before


@pytest.mark.parametrize("extra", [{}, {"refused": Fraction(1, 3)}], ids=["read", "refused"])
def test_a_read_leaves_the_process_as_it_was(extra):
    stream = _stream({**_plain_save(), **extra})
    registered = frozenset(torch.serialization.get_safe_globals())
    draws = random.getstate(), np.random.get_state()[1].tolist(), torch.get_rng_state().tolist()
    if extra:
        with pytest.raises(UnreadableSaveError):
            read_save(stream, device=CPU)
    else:
        read_save(stream, device=CPU)
    assert frozenset(torch.serialization.get_safe_globals()) == registered
    assert (random.getstate(), np.random.get_state()[1].tolist(), torch.get_rng_state().tolist()) == draws


def test_overlapping_reads_do_not_disturb_each_other():
    registered = frozenset(torch.serialization.get_safe_globals())
    good, bad = _stream(_plain_save()).getvalue(), _stream({"value": Fraction(1, 3)}).getvalue()
    start = threading.Barrier(8)

    def read(index: int) -> bool:
        start.wait(timeout=15)
        for _ in range(20):
            if index % 2:
                read_save(io.BytesIO(good), device=CPU)
            else:
                with pytest.raises(UnreadableSaveError, match="Fraction"):
                    read_save(io.BytesIO(bad), device=CPU)
        return True

    with ThreadPoolExecutor(8) as pool:
        assert all(pool.map(read, range(8)))
    assert frozenset(torch.serialization.get_safe_globals()) == registered


def test_a_tensor_on_the_readers_own_device_is_admitted():
    """The check admits the CPU and the one device that the run uses. The meta device stands in for an accelerator here."""
    save = {"weights": torch.ones(2, device="meta"), "draws": torch.ones(2)}
    require_plain_save(save, device=torch.device("meta"))
    with pytest.raises(UnreadableSaveError, match="tensor representation at weights"):
        require_plain_save(save, device=CPU)


def test_a_cyclic_or_shared_value_is_read_once():
    shared = [torch.ones(1)]
    save: dict = {"a": shared, "b": shared}
    save["self"] = save
    require_plain_save(save, device=CPU)


@pytest.mark.parametrize("version", [3, 42, 300, 70_000])
def test_the_version_is_read_from_the_bytes_alone(tmp_path, version):
    marker = tmp_path / "ran"
    path = tmp_path / "save.pt"
    torch.save({"version": version, "timestamp": RunsWhenLoaded(marker)}, path)
    assert recorded_version(path) == version
    assert not marker.exists()


@pytest.mark.parametrize("save", [{"timestamp": 1, "version": 42}, {"version": "42"}, {"version": True}, [42], "version"])
def test_only_the_opening_entry_of_a_save_names_its_version(save):
    assert recorded_version(_stream(save)) is None


def test_an_older_save_with_numpy_replay_is_refused_by_its_version():
    """0.3.0 saved flat prioritized replay as NumPy arrays, which the decoder does not build."""
    replay = {"priorities": np.ones(4, dtype=np.float32), "unit_ids": np.arange(4, dtype=np.int64)}
    with pytest.raises(ValueError) as refused:
        read_checkpoint(_stream({"version": 42, "replay": replay}), device=CPU)
    message = str(refused.value)
    assert message.startswith(f"Unsupported checkpoint version: 42\nExpected version {CHECKPOINT_FORMAT_VERSION}.")
    assert "Use the matching version" in message and "unsupported content numpy.dtypes.Int64DType" in message


@pytest.mark.parametrize("mode", ["successive_without_replacement", "independent_with_replacement"])
def test_prioritized_replay_samples_the_same_after_a_saved_file_is_read(tmp_path, mode):
    def ring() -> PrioritizedReplayBuffer:
        return PrioritizedReplayBuffer(6, 0.6, 0.4, True, CPU, sampling_mode=mode, rng=np.random.default_rng(3))

    source, target = ring(), ring()
    for start in (0.0, 4.0):  # the second block wraps, so rows, priorities and unit IDs are out of order
        rows = torch.arange(start, start + 4)[:, None].repeat(1, 3)
        source.push(rows, torch.arange(4) % 2, rows[:, 0], rows + 1, torch.zeros(4, dtype=torch.bool))
    source.update_priorities(np.array([0, 3, 5]), torch.tensor([0.1, 7.3, 1e-7]))
    path = tmp_path / "save.pt"
    torch.save(source.serialize(), path)
    saved = read_save(path, device=CPU)
    assert saved["priorities"].numpy().tobytes() == source.priorities.tobytes()
    assert saved["unit_ids"].numpy().tobytes() == source.unit_ids.tobytes()
    target.load_from_serialized(saved, lineage=None)
    for _ in range(20):
        expected, actual = source.sample(4, lineage=None), target.sample(4, lineage=None)
        assert expected.keys() == actual.keys()
        for name, value in expected.items():
            same = np.array_equal(value, actual[name]) if isinstance(value, np.ndarray) else torch.equal(value, actual[name])
            assert same, name
        errors = torch.tensor([0.5, 2.0, 0.25, 9.0])
        source.update_priorities(expected["indices"], errors)
        target.update_priorities(actual["indices"], errors)


def test_nothing_reopens_the_unrestricted_mode():
    assert not hasattr(checkpoint_utils, "safe_torch_load")
    root = Path(checkpoint_utils.__file__).resolve().parents[3]
    loads = [
        f"{path}:{number}: {line.strip()}"
        for folder in ("src", "scripts")
        for path in sorted((root / folder).rglob("*.py"))
        for number, line in enumerate(path.read_text().splitlines(), start=1)
        if re.search(r"\btorch\.load\(|\bpickle\.loads?\(|allow_pickle|allow_unsafe_pickle", line)
    ]
    assert len(loads) > 1
    assert [line for line in loads if "weights_only=True" not in line] == []
