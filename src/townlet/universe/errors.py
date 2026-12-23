"""Compilation error helpers for the Universe Compiler."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from townlet.universe.error_codes import DiagnosticSeverity, ErrorCode

if TYPE_CHECKING:
    from townlet.universe.compiled import CompiledUniverse
    from townlet.universe.source_map import SourceMap
    from townlet.vfs.vtc import VTCWriteRefusalError


@dataclass(frozen=True)
class CompilationMessage:
    """Structured compiler diagnostic with code and location metadata."""

    code: str | None
    message: str
    location: str | None = None
    suggested_edit: str | None = None
    field_path: str | None = None
    column: int | None = None
    severity: DiagnosticSeverity = field(init=False)
    help_ref: str | None = field(init=False)

    def __post_init__(self) -> None:
        # Expression checkers may supply the serialized spelling of a code.
        if self.code is not None and self.code in ErrorCode:
            registered = ErrorCode(self.code)
            object.__setattr__(self, "severity", registered.severity)
            object.__setattr__(self, "help_ref", registered.help_ref)
        else:
            object.__setattr__(self, "severity", DiagnosticSeverity.ERROR)
            object.__setattr__(self, "help_ref", None)

    def format(self) -> str:
        parts: list[str] = []
        if self.code:
            parts.append(f"[{self.code}]")
        if self.location:
            parts.append(self.location)
        prefix = " ".join(parts)
        if prefix:
            return f"{prefix} - {self.message}"
        return self.message


class CompilationError(Exception):
    """Raised when a compilation stage encounters validation failures."""

    def __init__(
        self,
        stage: str,
        errors: Iterable[CompilationMessage | str],
        hints: Iterable[CompilationMessage | str] | None = None,
        warnings: Iterable[CompilationMessage | str] | None = None,
    ):
        self.stage = stage
        self.issues = [_coerce_issue(issue, None) for issue in errors]
        self.errors = [issue.format() for issue in self.issues]
        advice = tuple(dict.fromkeys(_coerce_issue(hint, ErrorCode.COMPILER_HINT) for hint in hints or ()))
        notices = tuple(dict.fromkeys(_coerce_issue(warning, ErrorCode.COMPILER_WARNING) for warning in warnings or ()))
        self.diagnostics = (*self.issues, *advice, *notices)
        self.hints = [hint.message for hint in advice]
        self.warnings = [warning.message for warning in notices]
        message_lines = [f"{stage} failed:"] + [f"  - {msg}" for msg in self.errors]
        if self.hints:
            message_lines.append("Hints:")
            message_lines.extend(f"  • {hint}" for hint in self.hints)
        if self.warnings:
            message_lines.append("Warnings:")
            message_lines.extend(f"  ! {warning}" for warning in self.warnings)
        super().__init__("\n".join(message_lines))


def _coerce_issue(issue: CompilationMessage | str, code: ErrorCode | None) -> CompilationMessage:
    if isinstance(issue, CompilationMessage):
        return issue
    return CompilationMessage(code=code, message=str(issue), location=None)


def refused_writes(exc: VTCWriteRefusalError, source_map: SourceMap | None) -> CompilationError:
    """The located refusal of each authored transition write, the same on compilation and on load."""
    from townlet.universe.source_map import locate
    from townlet.universe.stages import CompilationStage

    codes = {
        "type": ErrorCode.VTC_WRITE_TYPE,
        "depth": ErrorCode.EXPRESSION_DEPTH,
        "phase": ErrorCode.UAC_STATIC_WRITE,
        "scope": ErrorCode.UAC_STATIC_WRITE,
    }
    return CompilationError(
        CompilationStage.LEVELS.label,
        [
            CompilationMessage(
                code=codes[refusal.kind],
                message=refusal.message,
                location=refusal.origin.location if refusal.origin is not None else locate(source_map, refusal.origin_key),
            )
            for refusal in exc.refusals
        ],
    )


def compilation_advisories(compiled: CompiledUniverse, source_map: SourceMap | None) -> tuple[CompilationMessage, ...]:
    """Locate the artifact's level advisories against this compile's source snapshot, even on cache hits."""
    from townlet.universe.advisories import level_advisories

    if source_map is None:
        source_map = compiled.source_map
    return tuple(
        issue
        for level in compiled.all_levels.values()
        for issue in level_advisories(compiled, level, source_map, episodes=level.run.identity.episodes)
    )


@dataclass
class CompilationErrorCollector:
    """Collects compilation errors across stages before raising."""

    stage: str = ""
    _issues: list[CompilationMessage] = field(default_factory=list)
    hints: list[CompilationMessage | str] = field(default_factory=list)
    warnings: list[CompilationMessage | str] = field(default_factory=list)

    @property
    def errors(self) -> list[str]:
        return [issue.format() for issue in self._issues]

    @property
    def issues(self) -> list[CompilationMessage]:
        return list(self._issues)

    def add(self, message: CompilationMessage | str, *, code: str | None = None, location: str | None = None) -> None:
        if isinstance(message, CompilationMessage):
            self._issues.append(message)
        else:
            self._issues.append(CompilationMessage(code=code, message=message, location=location))

    def add_hint(self, hint: CompilationMessage | str) -> None:
        self.hints.append(hint)

    def extend(self, messages: Iterable[CompilationMessage | str]) -> None:
        for message in messages:
            self.add(message)

    def check_and_raise(self, stage_label: str | None = None) -> None:
        if self._issues:
            raise CompilationError(
                stage_label or self.stage or "Compiler",
                # The same pack declaration can be checked once per inheriting level.
                dict.fromkeys(self._issues),
                self.hints,
                self.warnings,
            )
