"""Tests for using compiled effect catalog at runtime."""

from pathlib import Path

from tests.test_townlet.helpers.execution_limits import remove_affordance_programs
from tests.test_townlet.helpers.manual_episode import create_world_environment, start_named_action_episode
from townlet.universe.compiler import UniverseCompiler


def test_env_uses_compiled_effect_catalog():
    """VectorizedHamletEnv should use compiled effect catalog from CompiledUniverse."""
    # Setup: Compile universe with effects
    config_dir = Path(__file__).parent.parent.parent.parent.parent / "configs" / "test" / "effects_smoke"

    compiler = UniverseCompiler()
    compiled = compiler.compile(config_dir, use_cache=False)

    # Verify: Compiled catalog exists
    assert compiled.compiled_effect_catalog is not None
    assert len(compiled.compiled_effect_catalog.effects) > 0

    # Exercise: Create environment
    env = create_world_environment(compiled, level="L0_effects", worlds=("north", "south", "east", "west"), device="cpu")

    # Each environment owns its bound catalog, including nested command lists.
    assert env.effect_manager is not None
    other = create_world_environment(compiled, level="L0_effects", worlds=("south",), device="cpu")
    owned = env.effect_manager.catalog
    independent = other.effect_manager.catalog
    assert owned is not independent and owned == independent == compiled.compiled_effect_catalog
    owned.effects["energy_regen"].on_tick.clear()
    assert independent.effects["energy_regen"].on_tick
    assert independent == compiled.compiled_effect_catalog


def test_missing_optional_catalog_runs_without_effect_manager(config_pack_factory):
    pack = config_pack_factory(name="without_effects")
    (pack / "effects.yaml").unlink()
    remove_affordance_programs(pack)
    compiled = UniverseCompiler().compile(pack, use_cache=False)
    env, step = start_named_action_episode(compiled, level="L0_test", worlds=("alone",))
    assert compiled.compiled_effect_catalog is None
    assert env.effect_manager is None
    assert step("WAIT").physical_tick == 1
