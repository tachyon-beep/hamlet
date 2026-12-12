"""Integration tests for compile-time VFS profiles + effects catalog."""

from pathlib import Path

from tests.test_townlet._fixtures.lifecycle_programs import symbols_for_level
from tests.test_townlet.helpers.meter_variables import declared_meters
from townlet.universe.compiler import UniverseCompiler


def test_compiler_wires_vfs_and_effects_together():
    """UniverseCompiler should compile VFS profiles and effects together."""
    # Setup: Use effects_smoke test config (has both VFS global profiles and effects)
    config_dir = Path(__file__).parent.parent.parent.parent / "configs" / "test" / "effects_smoke"

    # Exercise
    compiler = UniverseCompiler()
    compiled = compiler.compile(config_dir, primary_level="L0_effects", use_cache=False)

    # Verify: Both artifacts present
    assert compiled.compiled_vfs_profiles is not None
    assert compiled.compiled_effect_catalog is not None

    # Verify: Effects catalog has effects that can reference VFS
    energy_regen = compiled.compiled_effect_catalog.get("energy_regen")
    assert energy_regen is not None
    assert len(energy_regen.on_tick) > 0


def test_compiler_handles_a_meters_only_variable_catalog():
    """A catalog that declares only the meters compiles with no global state and no expressions."""
    config_dir = Path(__file__).parent.parent.parent.parent / "configs" / "test" / "action_masking"

    # Exercise
    compiler = UniverseCompiler()
    compiled = compiler.compile(config_dir, primary_level="L0_masking", use_cache=False)

    # Verify: no global state; the agent profile is exactly the meters (stored, no expressions)
    assert compiled.compiled_vfs_profiles is not None
    assert compiled.compiled_vfs_profiles.global_profile is None
    agent_profile = compiled.compiled_vfs_profiles.agent_profile
    assert agent_profile is not None
    meters = list(declared_meters(config_dir))
    assert meters
    assert [var.name for var in agent_profile.variables] == meters
    assert all(var.ast is None for var in agent_profile.variables)
    # Effects catalog should still compile (no VFS dependencies required)
    assert compiled.compiled_effect_catalog is not None


def test_command_namespace_includes_bars_and_globals():
    """The compiler's command namespace reads meters and globals by bare id (VFS round-2 S5)."""
    from townlet.vfs.namespace import EFFECT_PIPELINE

    config_dir = Path(__file__).parent.parent.parent.parent / "configs" / "test" / "effects_smoke"
    compiled = UniverseCompiler().compile(config_dir, primary_level="L0_effects", use_cache=False)
    schema = symbols_for_level(compiled, "L0_effects").namespace.schema(EFFECT_PIPELINE)
    assert schema["energy"] == "float"
    assert schema["health"] == "float"
    assert schema["day_count"] == "float"
