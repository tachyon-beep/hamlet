"""Tests for the universe-compiler error-code registry."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from pathlib import Path

import townlet
import townlet.universe as universe_pkg
from townlet.universe.error_codes import ErrorCode


def test_error_code_values_are_unique() -> None:
    values = [code.value for code in ErrorCode]
    assert len(values) == len(set(values))


def test_error_codes_format_as_their_value() -> None:
    assert f"{ErrorCode.DRIVE_TERM}" == "DRIVE-TERM"
    assert f"{ErrorCode.YAML_SYNTAX_ERROR}" == "YAML_SYNTAX_ERROR"


def test_no_stray_code_literals_in_the_compiler_package() -> None:
    """Every diagnostic code must come from the registry, not a string literal."""
    package_root = Path(universe_pkg.__file__).parent
    offenders: list[str] = []
    for path in sorted(package_root.rglob("*.py")):
        if path.name == "error_codes.py":
            continue
        for lineno, line in enumerate(path.read_text().splitlines(), 1):
            if re.search(r'code="', line):
                offenders.append(f"{path.relative_to(package_root)}:{lineno}")
    assert not offenders, f"string-literal diagnostic codes outside the registry: {offenders}"


#: Calls whose first argument is a diagnostic code.
_CODE_FIRST = {"CompilationMessage", "ErrorCode", "FunctionProblem"}


def _code_literals(tree: ast.AST) -> Iterator[tuple[int, str]]:
    """Every string that this module gives a diagnostic as its code.

    A code is what a ``code`` keyword, attribute or variable holds, the first argument of a diagnostic, or any
    string spelled in the hyphenated form that only codes use (``EXPRESSION-DEPTH``), wherever it stands.
    """
    for node in ast.walk(tree):
        held: list[ast.expr | None] = []
        if isinstance(node, ast.keyword) and node.arg == "code":
            held = [node.value]
        elif isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "code" for target in node.targets):
            held = [node.value]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "code":
            held = [node.value]
        elif isinstance(node, ast.Call) and node.args and isinstance(node.func, ast.Name) and node.func.id in _CODE_FIRST:
            held = [node.args[0]]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and re.fullmatch(r"[A-Z]{2,}(-[A-Z0-9]+)+", node.value):
            held = [node]
        for value in held:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                yield value.lineno, value.value


def test_every_literal_diagnostic_code_is_registered() -> None:
    """The expression layer cannot import the registry, so it spells its codes. One that is missing breaks its own report."""
    root = Path(townlet.__file__).parent
    registered = {code.value for code in ErrorCode}
    found = {
        (code, f"{path.relative_to(root)}:{line}")
        for path in sorted(root.rglob("*.py"))
        if path.name != "error_codes.py"
        for line, code in _code_literals(ast.parse(path.read_text()))
    }
    codes = {code for code, _ in found}
    # One of each spelling, so that a scan which stops seeing them fails here.
    assert {"EXPRESSION-DEPTH", "EXPRESSION-VECTOR-WIDTH", "EXPRESSION-DRAW-RANGE", "FUNCTION-BODY"} <= codes
    unregistered = sorted(site for site in found if site[0] not in registered)
    assert not unregistered, f"diagnostic codes missing from the registry: {unregistered}"


def test_no_diagnostic_cites_the_ghost_drive_filename() -> None:
    """drive_as_code.yaml exists in no pack; diagnostics must cite levels/<level>/drive.yaml."""
    package_root = Path(universe_pkg.__file__).parent
    offenders = [
        str(path.relative_to(package_root)) for path in sorted(package_root.rglob("*.py")) if "drive_as_code.yaml" in path.read_text()
    ]
    assert not offenders, f"diagnostics still cite the nonexistent drive_as_code.yaml: {offenders}"
