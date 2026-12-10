"""Fixtures for variable-meter configurations used in tests.

These fixtures intentionally construct synthetic config packs that exercise
the variable-meter and VFS plumbing without claiming to be production packs.

Key design points:
    - Base packs are cloned from the canonical v2.1 test config
      (configs/test/model_config) via the shared test_config_pack_path fixture.
    - bars.yaml and cascades.yaml are rewritten to use 4 or 12 meters.
    - variables.yaml is generated alongside bars.yaml and must match
      the meter vocabulary; this drives the VFS layer for TASK-001 scenarios.
    - The cloned canonical variable roster is explicitly replaced for sizing tests;
      no retired observation overlay or feasibility bypass is emitted.

Use these fixtures ONLY in variable-meter tests. For production
curriculum behavior, prefer test_config_pack_path/basic_env and related
fixtures that compile the default_curriculum or model_config packs directly.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
import yaml

from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.universe.compiled import CompiledUniverse


def _meter(name: str, initial: float) -> dict:
    """A meter: a bounded agent scalar in [0, 1], observed by the meter token."""
    return {
        "id": name,
        "readable_by": ["engine", "agent"],
        "writable_by": ["engine"],
        "scope": "agent",
        "type": "scalar",
        "lifetime": "episode",
        "semantic_type": "custom",
        "exposed_to": ["agent"],
        "initial_value": initial,
        "bounds": [0.0, 1.0],
        "normalization": {"kind": "minmax", "clip": True, "min": 0.0, "max": 1.0},
    }


# =============================================================================
# Variable meter config fixtures
# =============================================================================


@pytest.fixture
def task001_config_4meter(tmp_path: Path, test_config_pack_path: Path) -> Path:
    """Create temporary 4-meter config pack for TASK-001 testing.

    Meters: energy, health, money, mood
    Use ONLY for: TASK-001 variable meter tests
    Do NOT use for: L0 curriculum (use separate curriculum fixtures)

    Args:
        tmp_path: pytest's temporary directory
        test_config_pack_path: Path to source config pack

    Returns:
        Path to temporary 4-meter config pack directory
    """
    config_4m = tmp_path / "config_4m"
    # Use dedicated 4-meter model pack as source of truth
    repo_root = Path(__file__).parent.parent.parent.parent
    source_pack = repo_root / "configs" / "test" / "model_config_4meter"
    shutil.copytree(source_pack, config_4m)

    # Create 4-meter bars.yaml in v2.1 BarsV2Config shape
    bars_v21 = {
        "version": "1.0",
        "meters": [
            {
                "name": "energy",
                "depletion": {
                    "passive": 0.005,
                    "move": 0.0,
                    "interact": 0.0,
                },
                "recovery": {"natural": 0.0},
                "bounds": {
                    "lethal_min": True,
                    "lethal_max": False,
                },
            },
            {
                "name": "health",
                "depletion": {
                    "passive": 0.0,
                    "move": 0.0,
                    "interact": 0.0,
                },
                "recovery": {"natural": 0.001},
                "bounds": {
                    "lethal_min": True,
                    "lethal_max": False,
                },
            },
            {
                "name": "money",
                "depletion": {
                    "passive": 0.0,
                    "move": 0.0,
                    "interact": 0.0,
                },
                "recovery": {"natural": 0.0},
                "bounds": {
                    "lethal_min": False,
                    "lethal_max": False,
                },
            },
            {
                "name": "mood",
                "depletion": {
                    "passive": 0.001,
                    "move": 0.0,
                    "interact": 0.0,
                },
                "recovery": {"natural": 0.0},
                "bounds": {
                    "lethal_min": False,
                    "lethal_max": False,
                },
            },
        ],
        "cascades": [
            {
                "source": "mood",
                "target": "energy",
                "threshold": 0.2,
                "strength": 0.01,
            }
        ],
    }

    # Write v2.1 bars.yaml for all curriculum levels in the pack
    levels_dir = config_4m / "levels"
    for level_dir in levels_dir.iterdir():
        if not level_dir.is_dir():
            continue
        with open(level_dir / "bars.yaml", "w") as f:
            yaml.safe_dump({"bars": bars_v21}, f, sort_keys=False)

    # NOTE: 4-meter pack now uses dedicated v2.1 model_config_4meter affordances.yaml;
    # we no longer override per-level affordances here.

    # Generate matching variables.yaml for 4 meters
    # Must match bars_config meter count to avoid VFS/bars mismatch
    vfs_config = {
        "variables": {
            "version": "1.0",
            "item_profiles": ["default_item"],
            "declarations": [
                {
                    "readable_by": ["engine", "agent"],
                    "writable_by": ["engine"],
                    "id": "grid_encoding",
                    "scope": "agent",
                    "type": "vecNf",
                    "dims": 64,
                    "lifetime": "tick",
                    "description": "8×8 grid encoding",
                    "bounds": None,
                    "initial_value": [
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                    ],
                    "semantic_type": "custom",
                    "exposed_to": [],
                },
                {
                    "readable_by": ["engine", "agent"],
                    "writable_by": ["engine"],
                    "id": "local_window",
                    "scope": "agent",
                    "type": "vecNf",
                    "dims": 25,
                    "lifetime": "tick",
                    "description": "5×5 local window for POMDP",
                    "bounds": None,
                    "initial_value": [
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                    ],
                    "semantic_type": "custom",
                    "exposed_to": [],
                },
                {
                    "readable_by": ["engine", "agent"],
                    "writable_by": ["engine"],
                    "id": "position",
                    "scope": "agent",
                    "type": "vecNf",
                    "dims": 2,
                    "lifetime": "episode",
                    "description": "Normalized agent position (x, y)",
                    "bounds": None,
                    "initial_value": [0.0, 0.0],
                    "semantic_type": "custom",
                    "exposed_to": [],
                },
                {
                    "readable_by": ["engine", "agent"],
                    "writable_by": ["engine"],
                    "id": "affordance_at_position",
                    "scope": "agent",
                    "type": "vecNf",
                    "dims": 15,
                    "lifetime": "tick",
                    "bounds": None,
                    "initial_value": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                    "semantic_type": "custom",
                    "exposed_to": [],
                },
                {
                    "readable_by": ["engine", "agent"],
                    "writable_by": ["engine"],
                    "id": "time_sin",
                    "scope": "global",
                    "type": "scalar",
                    "lifetime": "tick",
                    "bounds": None,
                    "initial_value": 0.0,
                    "semantic_type": "custom",
                    "exposed_to": [],
                },
                {
                    "readable_by": ["engine", "agent"],
                    "writable_by": ["engine"],
                    "id": "time_cos",
                    "scope": "global",
                    "type": "scalar",
                    "lifetime": "tick",
                    "bounds": None,
                    "initial_value": 1.0,
                    "semantic_type": "custom",
                    "exposed_to": [],
                },
                {
                    "readable_by": ["engine", "agent"],
                    "writable_by": ["engine"],
                    "id": "interaction_progress",
                    "scope": "agent",
                    "type": "scalar",
                    "lifetime": "tick",
                    "bounds": None,
                    "initial_value": 0.0,
                    "semantic_type": "custom",
                    "exposed_to": [],
                },
                {
                    "readable_by": ["engine", "agent"],
                    "writable_by": ["engine"],
                    "id": "lifetime_progress",
                    "scope": "agent",
                    "type": "scalar",
                    "lifetime": "episode",
                    "bounds": None,
                    "initial_value": 0.0,
                    "semantic_type": "custom",
                    "exposed_to": [],
                },
            ],
        }
    }

    meters = [_meter("energy", 1.0), _meter("health", 1.0), _meter("money", 0.5), _meter("mood", 0.7)]
    declarations = vfs_config["variables"]["declarations"]
    vfs_config["variables"]["declarations"] = meters + [{**declaration, "bounds": None} for declaration in declarations]
    with open(config_4m / "variables.yaml", "w") as f:
        yaml.safe_dump(vfs_config, f, sort_keys=False)

    return config_4m


@pytest.fixture
def task001_config_12meter(tmp_path: Path, test_config_pack_path: Path) -> Path:
    """Create temporary 12-meter config pack for TASK-001 testing.

    Meters: 8 standard + reputation, skill, spirituality, community_trust
    Use ONLY for: TASK-001 variable meter scaling tests
    Do NOT use for: L2 curriculum (use separate curriculum fixtures)

    Args:
        tmp_path: pytest's temporary directory
        test_config_pack_path: Path to source config pack

    Returns:
        Path to temporary 12-meter config pack directory
    """
    config_12m = tmp_path / "config_12m"
    # Use dedicated 12-meter model pack as source of truth
    repo_root = Path(__file__).parent.parent.parent.parent
    source_pack = repo_root / "configs" / "test" / "model_config_12meter"
    shutil.copytree(source_pack, config_12m)

    # Generate matching variables.yaml for 12 meters
    # Must match bars_config meter count to avoid VFS/bars mismatch
    vfs_config = {
        "variables": {
            "version": "1.0",
            "item_profiles": ["default_item"],
            "declarations": [
                {
                    "readable_by": ["engine", "agent"],
                    "writable_by": ["engine"],
                    "id": "grid_encoding",
                    "scope": "agent",
                    "type": "vecNf",
                    "dims": 64,
                    "lifetime": "tick",
                    "description": "8×8 grid encoding",
                    "bounds": None,
                    "initial_value": [
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                    ],
                    "semantic_type": "custom",
                    "exposed_to": [],
                },
                {
                    "readable_by": ["engine", "agent"],
                    "writable_by": ["engine"],
                    "id": "local_window",
                    "scope": "agent",
                    "type": "vecNf",
                    "dims": 25,
                    "lifetime": "tick",
                    "description": "5×5 local window for POMDP",
                    "bounds": None,
                    "initial_value": [
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                    ],
                    "semantic_type": "custom",
                    "exposed_to": [],
                },
                {
                    "readable_by": ["engine", "agent"],
                    "writable_by": ["engine"],
                    "id": "position",
                    "scope": "agent",
                    "type": "vecNf",
                    "dims": 2,
                    "lifetime": "episode",
                    "description": "Normalized agent position (x, y)",
                    "bounds": None,
                    "initial_value": [0.0, 0.0],
                    "semantic_type": "custom",
                    "exposed_to": [],
                },
                {
                    "readable_by": ["engine", "agent"],
                    "writable_by": ["engine"],
                    "id": "affordance_at_position",
                    "scope": "agent",
                    "type": "vecNf",
                    "dims": 15,
                    "lifetime": "tick",
                    "bounds": None,
                    "initial_value": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                    "semantic_type": "custom",
                    "exposed_to": [],
                },
                {
                    "readable_by": ["engine", "agent"],
                    "writable_by": ["engine"],
                    "id": "time_sin",
                    "scope": "global",
                    "type": "scalar",
                    "lifetime": "tick",
                    "bounds": None,
                    "initial_value": 0.0,
                    "semantic_type": "custom",
                    "exposed_to": [],
                },
                {
                    "readable_by": ["engine", "agent"],
                    "writable_by": ["engine"],
                    "id": "time_cos",
                    "scope": "global",
                    "type": "scalar",
                    "lifetime": "tick",
                    "bounds": None,
                    "initial_value": 1.0,
                    "semantic_type": "custom",
                    "exposed_to": [],
                },
                {
                    "readable_by": ["engine", "agent"],
                    "writable_by": ["engine"],
                    "id": "interaction_progress",
                    "scope": "agent",
                    "type": "scalar",
                    "lifetime": "tick",
                    "bounds": None,
                    "initial_value": 0.0,
                    "semantic_type": "custom",
                    "exposed_to": [],
                },
                {
                    "readable_by": ["engine", "agent"],
                    "writable_by": ["engine"],
                    "id": "lifetime_progress",
                    "scope": "agent",
                    "type": "scalar",
                    "lifetime": "episode",
                    "bounds": None,
                    "initial_value": 0.0,
                    "semantic_type": "custom",
                    "exposed_to": [],
                },
            ],
        }
    }

    # The pack's meters (its bounded variables) lead the roster; each other declaration is unbounded.
    pack_declarations = yaml.safe_load((config_12m / "variables.yaml").read_text())["variables"]["declarations"]
    meters = [declaration for declaration in pack_declarations if declaration["bounds"] is not None]
    declarations = vfs_config["variables"]["declarations"]
    vfs_config["variables"]["declarations"] = meters + [{**declaration, "bounds": None} for declaration in declarations]
    with open(config_12m / "variables.yaml", "w") as f:
        yaml.safe_dump(vfs_config, f, sort_keys=False)

    return config_12m


@pytest.fixture
def task001_env_4meter(
    env_factory,
    compile_universe: Callable[[Path | str], CompiledUniverse],
    cpu_device: torch.device,
    task001_config_4meter: Path,
) -> VectorizedHamletEnv:
    """4-meter environment for TASK-001 testing.

    Args:
        cpu_device: CPU device for deterministic behavior
        task001_config_4meter: Path to 4-meter config pack

    Returns:
        VectorizedHamletEnv instance with 4 meters
    """
    universe = compile_universe(task001_config_4meter)
    target_level = universe.metadata.primary_level
    return env_factory(universe=universe, level_name=target_level, num_agents=1, device_override=cpu_device)


@pytest.fixture
def task001_env_12meter(
    env_factory,
    compile_universe: Callable[[Path | str], CompiledUniverse],
    cpu_device: torch.device,
    task001_config_12meter: Path,
) -> VectorizedHamletEnv:
    """12-meter environment for TASK-001 testing.

    Args:
        cpu_device: CPU device for deterministic behavior
        task001_config_12meter: Path to 12-meter config pack

    Returns:
        VectorizedHamletEnv instance with 12 meters
    """
    universe = compile_universe(task001_config_12meter)
    target_level = universe.metadata.primary_level
    return env_factory(universe=universe, level_name=target_level, num_agents=1, device_override=cpu_device)
