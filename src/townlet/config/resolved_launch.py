"""Resolve a launch directory once through the compiler's declaration authority."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError, CompilationMessage
from townlet.universe.stages import CompilationStage


@dataclass(frozen=True)
class ResolvedLaunch:
    """A selected compiled level, and declaration origins."""

    root: Path
    level_name: str
    compiled: CompiledUniverse
    declaration_origins: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "declaration_origins", MappingProxyType(dict(self.declaration_origins)))


def _located_error(code: ErrorCode, message: str, path: Path) -> CompilationError:
    return CompilationError(
        CompilationStage.PREFLIGHT.label,
        [CompilationMessage(code=code, message=message, location=f"{path}:1")],
    )


def resolve_launch(path: Path, *, level_name: str | None) -> ResolvedLaunch:
    """Resolve a pack or its direct ``levels/<name>`` directory without filename inference.

    A direct-level input selects that level. A pack input requires an explicit
    selection unless it declares exactly one level. Discovery and compilation
    retain authority over declarations and complete level replacements.
    """
    entry = Path(path).resolve()
    if not entry.is_dir():
        raise _located_error(ErrorCode.CONFIG_PATH_INVALID, f"Launch input must be a pack or direct-level directory: {entry}", entry)

    direct_level: str | None
    if entry.parent.name == "levels":
        direct_level = entry.name
        root = entry.parent.parent
    else:
        direct_level = None
        root = entry
    compiler = UniverseCompiler()
    declarations = compiler._preflight(root)
    available = declarations.level_names
    levels_path = root / "levels"

    if level_name is not None and level_name not in available:
        raise _located_error(
            ErrorCode.LEVEL_UNKNOWN,
            f"Level '{level_name}' not found. Available: {list(available)}",
            levels_path,
        )
    if direct_level is not None:
        if direct_level not in available:
            raise _located_error(
                ErrorCode.LEVEL_UNKNOWN,
                f"Direct-level input '{direct_level}' is not declared. Available: {list(available)}",
                entry,
            )
        if level_name is not None and level_name != direct_level:
            raise _located_error(
                ErrorCode.DECLARATION_SCOPE,
                f"Direct-level input selects '{direct_level}', conflicting with explicit level '{level_name}'.",
                entry,
            )
        selected = direct_level
    elif level_name is not None:
        selected = level_name
    elif len(available) == 1:
        selected = available[0]
    elif not available:
        raise _located_error(ErrorCode.DECLARATION_MISSING, "Launch pack declares no levels.", levels_path)
    else:
        raise _located_error(
            ErrorCode.DECLARATION_SCOPE,
            f"Launch pack declares multiple levels; level_name is required. Available: {list(available)}",
            levels_path,
        )

    # Reuse the snapshot that selected this level, including its source marks.
    # Launch validation must not create a compiled artifact in the authored pack.
    compiled = compiler._compile_declarations(declarations, use_cache=True, write_cache=False)
    return ResolvedLaunch(
        root=root,
        level_name=selected,
        compiled=compiled,
        declaration_origins={declaration.key: declaration.origin.location for declaration in declarations.declarations.values()},
    )
