"""Tests for Effects catalog compilation in UniverseCompiler."""

from pathlib import Path

import yaml

from tests.test_townlet.helpers.config_builder import prepare_config_dir
from tests.test_townlet.helpers.execution_limits import STARTING_LIMITS, remove_affordance_programs
from tests.test_townlet.helpers.meter_variables import keep_pack_meters
from townlet.universe.compiler import UniverseCompiler


def test_compiler_compiles_effects_catalog_per_level(tmp_path: Path):
    """UniverseCompiler should compile effects.yaml into catalog artifact."""
    # Setup: Create minimal config pack with effects.yaml
    experiment_dir = prepare_config_dir(tmp_path, name="test_experiment")

    # Add VFS profiles with a global variable
    profiles = {
        "variables": {
            "version": "1.0",
            "traits": {},
            "declarations": [
                {
                    "readable_by": ["engine", "agent"],
                    "writable_by": ["engine"],
                    "id": "day_count",
                    "scope": "global",
                    "type": "scalar",
                    "lifetime": "persistent",
                    "expression": None,
                    "exposed_to": [],
                    "bounds": None,
                    "initial_value": 0,
                }
            ],
        }
    }
    (experiment_dir / "variables.yaml").write_text(yaml.dump(keep_pack_meters(experiment_dir, profiles)))

    # Create effects.yaml at EXPERIMENT ROOT (not in level directory)
    effects = {
        "version": "1.0",
        "max_active_effects": {"global": 8, "agent": 8, "item": 8, "affordance": 8},
        "traits": {},
        "execution_limits": STARTING_LIMITS,
        "effect_definitions": [
            {
                "id": "energy_regen",
                "scope": "agent",
                "duration": 1,
                "reapply_policy": "stack",
                "observable": True,
                "subject_disclosure": None,
                "on_spawn": [{"modify": "energy", "value": "energy + 0.2"}],
                "on_tick": [],
                "on_despawn": [],
                "on_interrupt": [],
            }
        ],
    }
    (experiment_dir / "effects.yaml").write_text(yaml.dump({"effects": effects}))

    # Exercise
    compiler = UniverseCompiler()
    compiled = compiler.compile(experiment_dir, use_cache=False)

    # Verify: CompiledUniverse has compiled effect catalog
    assert compiled.compiled_effect_catalog is not None
    assert len(compiled.compiled_effect_catalog.effects) > 0
    assert "energy_regen" in compiled.compiled_effect_catalog.effects


def test_compiler_allows_missing_effects_yaml(tmp_path: Path):
    """UniverseCompiler should allow missing effects.yaml (optional)."""
    # Setup: Config pack with valid configs but missing effects.yaml
    experiment_dir = prepare_config_dir(tmp_path, name="test_experiment")

    # Add VFS profiles with a global variable
    profiles = {
        "variables": {
            "version": "1.0",
            "traits": {},
            "declarations": [
                {
                    "readable_by": ["engine", "agent"],
                    "writable_by": ["engine"],
                    "id": "day_count",
                    "scope": "global",
                    "type": "scalar",
                    "lifetime": "persistent",
                    "expression": None,
                    "exposed_to": [],
                    "bounds": None,
                    "initial_value": 0,
                }
            ],
        }
    }
    (experiment_dir / "variables.yaml").write_text(yaml.dump(keep_pack_meters(experiment_dir, profiles)))

    # Remove effects.yaml (prepare_config_dir copies it from skeleton)
    effects_yaml = experiment_dir / "effects.yaml"
    if effects_yaml.exists():
        effects_yaml.unlink()
    remove_affordance_programs(experiment_dir)

    # Exercise
    compiler = UniverseCompiler()
    compiled = compiler.compile(experiment_dir, use_cache=False)

    # Verify: compiled_effect_catalog should be None when file missing
    assert compiled.compiled_effect_catalog is None
