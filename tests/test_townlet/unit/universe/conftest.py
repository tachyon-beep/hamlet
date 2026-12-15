"""Fixtures for universe compiler tests."""

from pathlib import Path

import pytest
import yaml

from tests.test_townlet.helpers.config_builder import prepare_config_dir
from tests.test_townlet.helpers.meter_variables import keep_pack_meters
from townlet.universe.compiler import UniverseCompiler


@pytest.fixture
def minimal_compiled_universe_with_profiles(tmp_path: Path):
    """Create a minimal CompiledUniverse with VFS profiles."""
    # Setup: Create minimal config pack with VFS profiles
    experiment_dir = prepare_config_dir(tmp_path, name="test_profiles")

    # Add VFS profiles with global variables
    profiles = {
        "variables": {
            "version": "1.0",
            "traits": {},
            "item_profiles": [],
            "declarations": [
                {
                    "readable_by": ["engine", "agent"],
                    "writable_by": ["engine"],
                    "id": "day_count",
                    "scope": "global",
                    "type": "scalar",
                    "lifetime": "persistent",
                    "expression": None,
                    "semantic_type": "custom",
                    "exposed_to": [],
                    "bounds": None,
                    "initial_value": 0,
                },
                {
                    "readable_by": ["engine", "agent"],
                    "writable_by": ["engine"],
                    "id": "total_earnings",
                    "scope": "global",
                    "type": "scalar",
                    "lifetime": "persistent",
                    "expression": None,
                    "semantic_type": "custom",
                    "exposed_to": [],
                    "bounds": None,
                    "initial_value": 0.0,
                },
            ],
        }
    }
    (experiment_dir / "variables.yaml").write_text(yaml.dump(keep_pack_meters(experiment_dir, profiles)))

    # Compile
    compiler = UniverseCompiler()
    compiled = compiler.compile(experiment_dir, use_cache=False)

    return compiled


@pytest.fixture
def minimal_compiled_universe_with_effects(tmp_path: Path):
    """Create a minimal CompiledUniverse with effects catalog."""
    # Setup: Create minimal config pack with effects
    experiment_dir = prepare_config_dir(tmp_path, name="test_effects")

    # Add VFS profiles (required for effects)
    profiles = {
        "variables": {
            "version": "1.0",
            "traits": {},
            "item_profiles": [],
            "declarations": [
                {
                    "readable_by": ["engine", "agent"],
                    "writable_by": ["engine"],
                    "id": "day_count",
                    "scope": "global",
                    "type": "scalar",
                    "lifetime": "persistent",
                    "expression": None,
                    "semantic_type": "custom",
                    "exposed_to": [],
                    "bounds": None,
                    "initial_value": 0,
                }
            ],
        }
    }
    (experiment_dir / "variables.yaml").write_text(yaml.dump(keep_pack_meters(experiment_dir, profiles)))

    # Add effects.yaml
    effects = {
        "version": "1.0",
        "traits": {},
        "effect_definitions": [
            {
                "id": "energy_regen",
                "scope": "agent",
                "duration": 1,
                "reapply_policy": "stack",
                "observable": True,
                "on_spawn": [{"modify": "energy", "value": "energy + 0.2"}],
                "on_tick": [],
                "on_despawn": [],
                "on_interrupt": [],
            },
            {
                "id": "speed_boost",
                "scope": "agent",
                "duration": 5,
                "reapply_policy": "replace",
                "observable": True,
                "on_spawn": [],
                "on_tick": [],
                "on_despawn": [],
                "on_interrupt": [],
            },
        ],
        # Required whenever any effect is declared (token-obs spec §2 capacity table).
        "max_active_effects": {"global": 0, "agent": 2, "item": 0, "affordance": 0},
    }
    (experiment_dir / "effects.yaml").write_text(yaml.dump({"effects": effects}))

    # Compile
    compiler = UniverseCompiler()
    compiled = compiler.compile(experiment_dir, use_cache=False)

    return compiled
