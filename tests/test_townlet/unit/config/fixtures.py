"""Test fixtures and utilities for configuration DTO tests.

This module provides reusable test data and utilities to avoid magic numbers
and ensure consistency across all config DTO tests.

Philosophy: Test data should be explicit, realistic, and reusable.
"""

from pathlib import Path
from typing import Any

# ==============================================================================
# PRODUCTION CONFIG PACK PATHS
# ==============================================================================

HAMLET_ROOT = Path(__file__).parent.parent.parent.parent.parent
CONFIGS_DIR = HAMLET_ROOT / "configs"

# Config v2.1: Only active curriculum levels
PRODUCTION_CONFIG_PACKS = {
    "L0_0_minimal": CONFIGS_DIR / "default_curriculum" / "levels" / "L0_0_minimal",
    "L0_5_dual_resource": CONFIGS_DIR / "default_curriculum" / "levels" / "L0_5_dual_resource",
    "L1_full_observability": CONFIGS_DIR / "default_curriculum" / "levels" / "L1_full_observability",
    "L2_partial_observability": CONFIGS_DIR / "default_curriculum" / "levels" / "L2_partial_observability",
    "L3_temporal_mechanics": CONFIGS_DIR / "default_curriculum" / "levels" / "L3_temporal_mechanics",
}

# ==============================================================================
# VALID DTO PARAMETERS (realistic values from production configs)
# ==============================================================================

VALID_ENVIRONMENT_PARAMS = {
    "partial_observability": False,
    "vision_range": 8,
    "enable_temporal_mechanics": False,
    "enabled_affordances": [],  # Explicit empty list deploys no affordances.
}

VALID_CURRICULUM_PARAMS = {
    "episode": {"time_limit": 1000},
    "enabled_affordances": [],
    "enabled_actions": None,
    "active_vision": "global",
    "vision_range": None,
    "active_temporal": False,
    "day_length": None,
}

VALID_EXPLORATION_PARAMS = {
    "type": "epsilon_greedy",
    "start": 1.0,
    "end": 0.01,
    "decay": 0.995,
}

VALID_BAR_PARAMS = {
    "name": "energy",
    "index": 0,
    "tier": "pivotal",
    "range": [0.0, 1.0],
    "initial": 1.0,
    "base_depletion": 0.005,
}

VALID_CASCADE_PARAMS = {
    "name": "satiation_to_health",
    "description": "Starvation makes you sick",
    "source": "satiation",
    "target": "health",
    "threshold": 0.3,
    "strength": 0.004,
}

VALID_AFFORDANCE_PARAMS = {
    "id": "0",
    "name": "Bed",
    "costs": [{"meter": "money", "amount": 0.05}],
    "effects": [{"meter": "energy", "amount": 0.50}],
}

# ==============================================================================
# UTILITY FUNCTIONS
# ==============================================================================


def make_valid_params(base_params: dict[str, Any], **overrides) -> dict[str, Any]:
    """Create valid parameters with optional overrides.

    Args:
        base_params: Base parameter dict (e.g., VALID_EXPLORATION_PARAMS)
        **overrides: Parameter overrides

    Returns:
        Merged parameter dict

    Example:
        >>> params = make_valid_params(VALID_EXPLORATION_PARAMS, start=0.5)
        >>> params["start"]
        0.5
    """
    return {**base_params, **overrides}


def make_temp_yaml(tmp_path: Path, section: str, data: dict[str, Any]) -> Path:
    """Create temporary YAML file for testing.

    Args:
        tmp_path: pytest tmp_path fixture
        section: Section name (e.g., "curriculum", "bars")
        data: Data to write to section

    Returns:
        Path to created YAML file

    Example:
        >>> path = make_temp_yaml(tmp_path, "curriculum", VALID_CURRICULUM_PARAMS)
        >>> # Creates tmp_path/curriculum.yaml with curriculum: {...}
    """
    import yaml

    yaml_path = tmp_path / f"{section}.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump({section: data}, f)
    return yaml_path
