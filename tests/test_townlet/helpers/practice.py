"""Copies of the two-counter practice pack, edited in place so that line numbers stay checkable."""

from __future__ import annotations

from pathlib import Path
from shutil import copytree, ignore_patterns

from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError, CompilationMessage

COUNTERS = Path(__file__).resolve().parents[3] / "configs/test/practice_counters"
LEVEL = "L0_counters"
LEVEL_FILES = f"levels/{LEVEL}"


def copy_counters(directory: Path) -> Path:
    return copytree(COUNTERS, directory / "pack", ignore=ignore_patterns(".compiled"))


def edit(pack: Path, file: str, old: str, new: str) -> None:
    """Replace the one occurrence of ``old``."""
    path = pack / file
    text = path.read_text()
    assert text.count(old) == 1, f"{file} holds {text.count(old)} copies of {old!r}"
    path.write_text(text.replace(old, new))


def line_of(pack: Path, file: str, marker: str) -> str:
    """``path:line`` of the one line holding ``marker``."""
    (line,) = [number for number, text in enumerate((pack / file).read_text().splitlines(), 1) if marker in text]
    return f"{pack / file}:{line}"


def compile_pack(pack: Path) -> CompiledUniverse:
    return UniverseCompiler().compile(pack, use_cache=False)


def refusals(pack: Path) -> list[CompilationMessage]:
    try:
        compile_pack(pack)
    except CompilationError as error:
        return error.issues
    return []


def refused_at(pack: Path, file: str, marker: str) -> list[CompilationMessage]:
    """The refusals on the line holding ``marker``."""
    place = line_of(pack, file, marker)
    return [issue for issue in refusals(pack) if issue.location is not None and (issue.location + ":").startswith(place + ":")]
