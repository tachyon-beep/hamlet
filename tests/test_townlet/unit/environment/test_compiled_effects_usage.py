"""Tests for using compiled effect catalog at runtime."""

from pathlib import Path

from tests.test_townlet.helpers.manual_episode import create_world_environment, start_named_action_episode
from townlet.universe.compiler import UniverseCompiler


def test_env_uses_compiled_effect_catalog():
    """VectorizedHamletEnv should use compiled effect catalog from CompiledUniverse."""
    # Setup: Compile universe with effects
    config_dir = Path(__file__).parent.parent.parent.parent.parent / "configs" / "test" / "effects_smoke"

    compiler = UniverseCompiler()
    compiled = compiler.compile(config_dir, primary_level="L0_effects", use_cache=False)

    # Verify: Compiled catalog exists
    assert compiled.compiled_effect_catalog is not None
    assert len(compiled.compiled_effect_catalog.effects) > 0

    # Exercise: Create environment
    env = create_world_environment(compiled, level="L0_effects", worlds=("north", "south", "east", "west"), device="cpu")

    # Verify: Environment uses compiled catalog (not rebuilt from YAML)
    assert env.effect_manager is not None
    assert env.effect_manager.catalog is compiled.compiled_effect_catalog


def test_missing_optional_catalog_runs_without_effect_manager(config_pack_factory):
    pack = config_pack_factory(name="without_effects")
    (pack / "effects.yaml").unlink()
    compiled = UniverseCompiler().compile(pack, primary_level="L0_test", use_cache=False)
    env, step = start_named_action_episode(compiled, level="L0_test", worlds=("alone",))
    assert compiled.compiled_effect_catalog is None
    assert env.effect_manager is None
    assert step("WAIT").physical_tick == 1
