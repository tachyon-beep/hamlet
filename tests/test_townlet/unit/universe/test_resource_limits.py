"""Guardrail tests for v2.1 config size limits."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from tests.test_townlet.helpers.config_builder import prepare_config_dir
from tests.test_townlet.helpers.meter_variables import keep_pack_meters
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError
from townlet.universe.loaders.v21 import load_v21_configs
from townlet.universe.validation import limits
from townlet.universe.validation.limits import MAX_ACTIVE_EFFECTS_PER_SCOPE, MAX_ITEM_TYPES, MAX_VFS_PROFILES


def _make_item_types(count: int, *, profile: str = "default") -> list[dict]:
    """Generate minimal item_type entries."""
    return [
        {
            "id": f"item_{idx}",
            "name": f"Item {idx}",
            "icon": "i",
            "exclusive": True,
            "vfs_profile": profile,
            "duration": None,
            "cooldown": None,
            "interactions": {
                "on_pickup": [],
                "on_use": [],
                "on_drop": [],
                "local_commands": [],
                "inventory_commands": [],
            },
        }
        for idx in range(count)
    ]


def _write_items_catalog(config_dir: Path, *, item_types: list[dict]) -> None:
    """Override items.yaml with provided catalog."""
    catalog = {
        "items": {
            "version": "1.0",
            "max_items_per_agent": 3,
            "max_items_in_world": 50,
            "item_types": item_types,
        }
    }
    (config_dir / "items.yaml").write_text(yaml.safe_dump(catalog))


def _write_variables(config_dir: Path, *, profile_count: int) -> None:
    """Declare explicit item-profile groups and one scalar variable in each."""
    profiles = [f"profile_{idx}" for idx in range(profile_count)]
    variables = {
        "variables": {
            "version": "1.0",
            "traits": {},
            "item_profiles": profiles,
            "declarations": [
                {
                    "readable_by": ["engine", "agent"],
                    "writable_by": ["engine"],
                    "id": "value",
                    "profile": profile,
                    "scope": "item",
                    "type": "scalar",
                    "lifetime": "episode",
                    "expression": None,
                    "semantic_type": "custom",
                    "bounds": None,
                    "initial_value": idx,
                    "exposed_to": [],
                }
                for idx, profile in enumerate(profiles)
            ],
        }
    }
    (config_dir / "variables.yaml").write_text(yaml.safe_dump(keep_pack_meters(config_dir, variables)))


def test_item_catalog_rejects_more_than_max_item_types(tmp_path: Path) -> None:
    """items.yaml should fail fast when item_types exceeds MAX_ITEM_TYPES."""
    config_dir = prepare_config_dir(tmp_path, name="too_many_items")
    _write_variables(config_dir, profile_count=1)
    _write_items_catalog(config_dir, item_types=_make_item_types(MAX_ITEM_TYPES + 1))

    compiler = UniverseCompiler()
    with pytest.raises(CompilationError, match="item_types exceeds safety limit"):
        compiler.compile(config_dir, use_cache=False)


def test_item_catalog_limit_is_enforced_by_limits_validation_after_dto_load(tmp_path: Path) -> None:
    """Stage 1 should load DTOs; the limits validator should own safety limit policy."""
    config_dir = prepare_config_dir(tmp_path, name="too_many_items_limits_module")
    _write_variables(config_dir, profile_count=1)
    _write_items_catalog(config_dir, item_types=_make_item_types(MAX_ITEM_TYPES + 1))

    raw = load_v21_configs(config_dir)

    with pytest.raises(CompilationError, match="item_types exceeds safety limit"):
        limits.validate_v21_limits(raw, config_dir, source_map=None)


def test_item_profile_group_count_is_capped(tmp_path: Path) -> None:
    """Named item groups are bounded independently of their variable counts."""
    config_dir = prepare_config_dir(tmp_path, name="too_many_profiles")
    _write_variables(config_dir, profile_count=MAX_VFS_PROFILES + 1)
    path = config_dir / "variables.yaml"
    data = yaml.safe_load(path.read_text())
    data["variables"]["declarations"] = []
    path.write_text(yaml.safe_dump(data))
    _write_items_catalog(config_dir, item_types=_make_item_types(1, profile="profile_0"))

    compiler = UniverseCompiler()
    with pytest.raises(CompilationError, match="Variables item profile count exceeds safety limit") as caught:
        compiler.compile(config_dir, use_cache=False)
    assert f"{MAX_VFS_PROFILES + 1} (max {MAX_VFS_PROFILES})" in str(caught.value)
    assert caught.value.issues[0].code == "CONFIG_LIMIT_EXCEEDED"
    assert caught.value.issues[0].location == f"{config_dir / 'variables.yaml'}:1"


EFFECTS_PACK = Path(__file__).resolve().parents[4] / "configs" / "test" / "effects_smoke"


@pytest.mark.parametrize("budget", [MAX_ACTIVE_EFFECTS_PER_SCOPE + 1, 5_000_000])
def test_effect_scope_budget_is_capped(tmp_path: Path, budget: int) -> None:
    """Each scope's effect budget multiplies into the observation width; an unbounded one
    (`agent: 5000000` compiled to a 30M-wide observation) is refused at the limits stage."""
    config_dir = tmp_path / "effect_budget"
    shutil.copytree(EFFECTS_PACK, config_dir, ignore=shutil.ignore_patterns(".compiled"))
    path = config_dir / "effects.yaml"
    data = yaml.safe_load(path.read_text())
    data["effects"]["max_active_effects"]["agent"] = budget
    path.write_text(yaml.safe_dump(data, sort_keys=False))

    with pytest.raises(CompilationError, match="max_active_effects") as caught:
        UniverseCompiler().compile(config_dir, use_cache=False)
    assert f"agent: {budget} (max {MAX_ACTIVE_EFFECTS_PER_SCOPE})" in str(caught.value)
    assert caught.value.issues[0].code == "CONFIG_LIMIT_EXCEEDED"
    assert caught.value.issues[0].location.startswith(str(config_dir / "effects.yaml"))


def test_effect_scope_budget_at_the_cap_compiles(tmp_path: Path) -> None:
    config_dir = tmp_path / "effect_budget_cap"
    shutil.copytree(EFFECTS_PACK, config_dir, ignore=shutil.ignore_patterns(".compiled"))
    path = config_dir / "effects.yaml"
    data = yaml.safe_load(path.read_text())
    data["effects"]["max_active_effects"]["agent"] = MAX_ACTIVE_EFFECTS_PER_SCOPE
    path.write_text(yaml.safe_dump(data, sort_keys=False))

    UniverseCompiler().compile(config_dir, use_cache=False)
