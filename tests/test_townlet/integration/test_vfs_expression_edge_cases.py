"""Edge case tests for VFS expression evaluation."""

from pathlib import Path

import pytest

from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError


def test_circular_dependency_detected_at_compile_time():
    """Circular VFS dependencies should fail at compile time, not runtime."""
    # Setup: Create config with circular dependency
    # a = b + 1
    # b = a + 1
    config_dir = Path(__file__).parent.parent.parent.parent / "configs" / "test" / "vfs_circular_dependency"

    # Exercise & Verify: Compilation should fail with clear error
    with pytest.raises(CompilationError, match="[Cc]ircular"):
        compiler = UniverseCompiler()
        compiler.compile(config_dir, use_cache=False)


def test_missing_vfs_variable_reference():
    """VFS expression referencing undefined variable should fail at compile time."""
    # Setup: Config with VFS var referencing nonexistent var
    # my_var = undefined_var + 1
    config_dir = Path(__file__).parent.parent.parent.parent / "configs" / "test" / "vfs_undefined_var"

    # Exercise & Verify: Compilation should fail
    with pytest.raises(CompilationError, match="names no variable"):
        compiler = UniverseCompiler()
        compiler.compile(config_dir, use_cache=False)


def test_type_mismatch_in_vfs_expression():
    """VFS expression with type mismatch should fail at compile time."""
    # Setup: Canonical scalar state assigned a boolean expression.
    config_dir = Path(__file__).parent.parent.parent.parent / "configs" / "test" / "vfs_type_mismatch"

    # Exercise & Verify: Compilation should fail with type error
    with pytest.raises(CompilationError, match="declared as scalar but expression returns bool"):
        compiler = UniverseCompiler()
        compiler.compile(config_dir, use_cache=False)
