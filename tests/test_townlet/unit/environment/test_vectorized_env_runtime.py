"""Runtime-specific tests for VectorizedHamletEnv."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

import townlet.environment.vectorized_env as vectorized_env_module
from tests.test_townlet.helpers.config_builder import PRIMARY_LEVEL_NAME, prepare_config_dir
from tests.test_townlet.helpers.manual_episode import create_world_environment
from townlet.substrate.grid2d import Grid2DSubstrate
from townlet.universe.compiler import UniverseCompiler
from townlet.vfs.namespace import EFFECT_PIPELINE, ItemBinding


@pytest.mark.parametrize("config_name", ["configs/default_curriculum/levels/L0_0_minimal"])
def test_vectorized_env_avoids_runtime_yaml_reads(monkeypatch, config_name: str) -> None:
    """Ensure compiled environments no longer reopen bars/variables/action label YAML files."""

    # v2.1: UniverseCompiler expects an experiment root directory (containing
    # experiment.yaml, stratum.yaml, environment.yaml, etc.). The param here
    # points at a specific level directory; derive experiment_dir + level_name
    # from that path instead of compiling the level folder directly.
    compiler = UniverseCompiler()
    config_path = Path(config_name)

    if "levels" not in config_path.parts:
        experiment_dir = config_path
        level_name: str | None = None
    else:
        # configs/default_curriculum/levels/<level_name> → experiment_dir = configs/default_curriculum
        level_name = config_path.name
        experiment_dir = config_path.parents[1]

    compiled = compiler.compile(experiment_dir, primary_level=level_name)

    blocked = {"bars.yaml", "variables.yaml", "action_labels.yaml"}
    original_open = Path.open

    def guarded_open(self: Path, *args, **kwargs):  # type: ignore[override]
        if self.name in blocked:
            raise AssertionError(f"Unexpected runtime read of {self}")
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open, raising=False)

    env = create_world_environment(compiled, worlds=("runtime",), level=level_name, device="cpu")
    assert env.observation_dim == compiled.metadata.observation_dim


def test_vectorized_env_uses_compiled_vfs_variables_without_profile_synthesis(tmp_path: Path) -> None:
    """Runtime VFS registry should consume compiler-emitted variables directly."""
    experiment_dir = prepare_config_dir(tmp_path, name="experiment")
    profiles = {
        "variables": {
            "version": "1.0",
            "item_profiles": [],
            "declarations": [
                {
                    "readable_by": ["engine", "agent"],
                    "writable_by": ["engine"],
                    "id": "day_count",
                    "scope": "global",
                    "type": "scalar",
                    "lifetime": "persistent",
                    "semantic_type": "custom",
                    "initial_value": 0,
                    "exposed_to": [],
                },
                {
                    "readable_by": ["engine", "agent"],
                    "writable_by": ["engine"],
                    "id": "motivation",
                    "scope": "agent",
                    "type": "scalar",
                    "lifetime": "episode",
                    "semantic_type": "custom",
                    "initial_value": 0.5,
                    "exposed_to": [],
                },
            ],
        }
    }
    (experiment_dir / "variables.yaml").write_text(yaml.dump(profiles))

    compiled = UniverseCompiler().compile(experiment_dir, primary_level=PRIMARY_LEVEL_NAME, use_cache=False)

    compiled_variable_ids = [var.id for var in compiled.get_level(PRIMARY_LEVEL_NAME).vfs_variables]
    assert compiled_variable_ids.count("day_count") == 1
    assert compiled_variable_ids.count("motivation") == 1

    env = create_world_environment(compiled, worlds=("runtime",), level=PRIMARY_LEVEL_NAME, device="cpu")

    runtime_variable_ids = [var.id for var in env.vfs_variables]
    assert runtime_variable_ids == compiled_variable_ids


def test_vectorized_env_builds_the_command_namespace_from_the_compiled_roster(tmp_path: Path) -> None:
    """The environment's command namespace is the compiler's, built from the same compiled products (S5)."""
    experiment_dir = prepare_config_dir(tmp_path, name="experiment")
    profiles = {
        "variables": {
            "version": "1.0",
            "item_profiles": [],
            "declarations": [
                {
                    "readable_by": ["engine", "agent"],
                    "writable_by": ["engine"],
                    "id": "day_count",
                    "scope": "global",
                    "type": "scalar",
                    "lifetime": "persistent",
                    "semantic_type": "custom",
                    "initial_value": 0,
                    "exposed_to": [],
                },
                {
                    "readable_by": ["engine", "agent"],
                    "writable_by": ["engine"],
                    "id": "motivation",
                    "scope": "agent",
                    "type": "scalar",
                    "lifetime": "episode",
                    "semantic_type": "custom",
                    "initial_value": 0.5,
                    "exposed_to": [],
                },
            ],
        }
    }
    (experiment_dir / "variables.yaml").write_text(yaml.dump(profiles))

    compiled = UniverseCompiler().compile(experiment_dir, primary_level=PRIMARY_LEVEL_NAME, use_cache=False)
    env = create_world_environment(compiled, worlds=("runtime",), level=PRIMARY_LEVEL_NAME, device="cpu")

    schema = env.command_symbols.namespace.schema(EFFECT_PIPELINE)
    assert schema["day_count"] == "float"
    assert schema["motivation"] == "float"


def test_vectorized_env_passes_its_command_symbols_to_item_manager(monkeypatch: pytest.MonkeyPatch) -> None:
    """Item interaction compilation receives the environment's command symbols."""
    compiled = UniverseCompiler().compile(Path("configs/test/items_smoke"), primary_level="L0_smoke", use_cache=False)

    captured: dict[str, object] = {}
    original_item_manager = vectorized_env_module.ItemManager

    class CapturingItemManager(original_item_manager):
        def __init__(self, *args, symbols=None, **kwargs):
            captured["symbols"] = symbols
            super().__init__(*args, symbols=symbols, **kwargs)

    monkeypatch.setattr(vectorized_env_module, "ItemManager", CapturingItemManager)

    env = create_world_environment(compiled, worlds=("runtime",), level="L0_smoke", device="cpu")

    assert captured["symbols"] is env.command_symbols
    assert "item.durability" in env.command_symbols.namespace.schema(EFFECT_PIPELINE.with_item(ItemBinding.of_profile("medical")))


def test_vectorized_env_uses_compiled_runtime_action_space_without_substrate_rebuild(monkeypatch: pytest.MonkeyPatch) -> None:
    """Runtime action-space construction should not re-read substrate defaults."""
    compiled = UniverseCompiler().compile(Path("configs/test/action_space/grid2d"), primary_level="L0", use_cache=False)
    runtime_action_space = compiled.get_level("L0").runtime_action_space

    def fail_get_default_actions(self: Grid2DSubstrate):  # type: ignore[override]
        raise AssertionError("Runtime must consume compiled runtime_action_space instead of substrate defaults")

    monkeypatch.setattr(Grid2DSubstrate, "get_default_actions", fail_get_default_actions)

    env = create_world_environment(compiled, worlds=("runtime",), level="L0", device="cpu")

    assert env.action_space.action_dim == runtime_action_space.action_dim
    assert env.action_ids == runtime_action_space.action_ids
