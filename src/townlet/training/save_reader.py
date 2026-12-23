"""Read a save as data. Every path that opens a checkpoint decodes it here."""

from __future__ import annotations

import pickle
import pickletools
import re
import threading
import zipfile
from collections import OrderedDict
from itertools import islice
from pathlib import Path
from typing import IO, Any

import numpy as np
import torch
from numpy._core.multiarray import _reconstruct, scalar

# What a save holds beside the tensors, storages and ordered dicts that PyTorch's restricted
# decoder always reads: float32 scalars and uint32 vectors. The last two name their dtypes.
_ADMITTED: tuple[Any, ...] = (np.dtype, np.ndarray, scalar, _reconstruct, type(np.dtype(np.float32)), type(np.dtype(np.uint32)))
_ADMITTED_NAMES = frozenset(f"{item.__module__}.{item.__name__}" for item in _ADMITTED)
_PLAIN = frozenset({type(None), str, bytes, bool, int, float, np.float32})
_MEMO_OPS = frozenset({"PUT", "BINPUT", "LONG_BINPUT", "MEMOIZE"})
_CPU = torch.device("cpu")

# PyTorch keeps one list of admitted types for the process. A read replaces it and puts it back.
_registry_lock = threading.Lock()


class UnreadableSaveError(ValueError):
    """The file holds something other than plain values, tensors and the admitted arrays."""


def read_save(source: Path | IO[bytes], *, device: torch.device) -> Any:
    """Decode a save without running anything in it, then check every value it holds.

    CPU storages stay on the CPU. A storage saved on another accelerator moves to ``device``, so a
    save reaches the device check of its reader instead of a raw deserialize error.
    """
    target = str(device)

    def place(storage: Any, location: str) -> Any:
        if location in ("cpu", target):
            return None
        return torch.serialization.default_restore_location(storage, target)

    if not _is_archive(source):
        raise UnreadableSaveError("the file is not an archive written by torch.save")
    with _registry_lock:
        registered = torch.serialization.get_safe_globals()
        torch.serialization.clear_safe_globals()
        try:
            torch.serialization.add_safe_globals(list(_ADMITTED))
            save = torch.load(source, map_location=place, weights_only=True)
        except OSError:
            raise
        except Exception as error:
            # PyTorch's own text recommends the unrestricted mode, so it is not repeated.
            raise UnreadableSaveError(f"the file cannot be read as data: {_refused_content(source, error)}") from None
        finally:
            torch.serialization.clear_safe_globals()
            torch.serialization.add_safe_globals(registered)
    require_plain_save(save, device=device)
    return save


def _is_archive(source: Path | IO[bytes]) -> bool:
    """PyTorch picks its decoder from the first bytes, and an archive is found from the last. A save has both."""
    if isinstance(source, Path):
        with source.open("rb") as stream:
            return _is_archive(stream)
    found = zipfile.is_zipfile(source)
    source.seek(0)
    opening = source.read(4)
    source.seek(0)
    return found and opening == b"PK\x03\x04"


def _rewind(source: Path | IO[bytes]) -> None:
    if not isinstance(source, Path):
        source.seek(0)


def _refused_content(source: Path | IO[bytes], error: Exception) -> str:
    """Name the types that stopped the decoder. This lists the names in the file and loads nothing."""
    _rewind(source)
    try:
        names = set(torch.serialization.get_unsafe_globals_in_checkpoint(source)) - _ADMITTED_NAMES
    except Exception as failure:
        return f"{type(failure).__name__}: {failure}"
    if names:
        return f"unsupported content {', '.join(sorted(names))}"
    # An admitted array can still hold a dtype that is not. The original error names that class.
    reason: BaseException = error
    if isinstance(error, pickle.UnpicklingError) and error.__context__ is not None:
        reason = error.__context__
    if refused := re.search(r"<class '([^']+)'>", str(reason)):
        return f"unsupported content {refused[1]}"
    return f"{type(reason).__name__}: {reason}"


def require_plain_save(save: Any, *, device: torch.device) -> None:
    """Check every mapping entry, sequence item and state-dict attribute, with tensors on the CPU or ``device``."""
    pending: list[tuple[Any, Any]] = [(save, None)]
    seen: set[int] = set()
    while pending:
        value, where = pending.pop()
        kind = type(value)
        if kind in _PLAIN or id(value) in seen:
            continue
        seen.add(id(value))
        if kind is dict or kind is OrderedDict:
            # An attribute can replace a method, so look for one before calling any.
            if kind is OrderedDict:
                attributes = vars(value)
                if attributes.keys() - {"_metadata"}:
                    raise _unsupported("state-dict attributes", where)
                pending.extend((item, (where, name)) for name, item in attributes.items())
            for key, item in value.items():
                if type(key) not in _PLAIN:
                    pending.append((key, (where, key)))
                if type(item) not in _PLAIN:
                    pending.append((item, (where, key)))
        elif kind is tuple or kind is list:
            pending.extend((item, (where, index)) for index, item in enumerate(value) if type(item) not in _PLAIN)
        elif kind is torch.Tensor:
            # As above, attributes come first.
            if vars(value) or value.layout != torch.strided or value.is_nested or value.is_quantized or value.device not in (_CPU, device):
                raise _unsupported("tensor representation", where)
        elif kind is not np.ndarray or value.dtype != np.uint32 or value.dtype.metadata is not None or value.ndim != 1:
            described = f"{kind.__module__}.{kind.__qualname__}"
            if kind is np.ndarray:
                described = f"{described} of {value.ndim} dimensions and dtype {value.dtype}"
            raise _unsupported(described, where)


def _unsupported(content: str, where: Any) -> UnreadableSaveError:
    keys: list[str] = []
    while where is not None:
        where, key = where
        keys.append(str(key))
    location = ".".join(reversed(keys))
    return UnreadableSaveError(f"unsupported content {content} at {location or 'the top level'}")


def recorded_version(source: Path | IO[bytes]) -> int | None:
    """Read the version that opens a Hamlet save from its bytes, without decoding any object."""
    _rewind(source)
    try:
        with zipfile.ZipFile(source) as archive:
            name = next(name for name in archive.namelist() if name.endswith("/data.pkl"))
            with archive.open(name) as stream:
                operations = ((code.name, argument) for code, argument, _ in pickletools.genops(stream) if code.name not in _MEMO_OPS)
                opening = list(islice(operations, 5))
    except Exception:
        # The caller already refuses this file. No version only means a less specific message.
        return None
    match opening:
        case [("PROTO", _), ("EMPTY_DICT", _), ("MARK", _), ("BINUNICODE", "version"), ("BININT" | "BININT1" | "BININT2", int(version))]:
            return version
    return None
