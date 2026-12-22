"""Runtime-specific tests for VectorizedHamletEnv."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tests.test_townlet.helpers.config_builder import TEST_LEVEL_NAME, prepare_config_dir
from tests.test_townlet.helpers.manual_episode import create_world_environment
from tests.test_townlet.helpers.meter_variables import keep_pack_meters
from townlet.substrate.grid2d import Grid2DSubstrate
from townlet.universe.compiler import UniverseCompiler


@pytest.mark.parametrize("config_name", ["configs/default_curriculum/levels/L0_0_minimal"])
def test_vectorized_env_avoids_runtime_yaml_reads(monkeypatch, config_name: str) -> None:
    """Ensure compiled environments no longer reopen bars/variables/action label YAML files."""

    # UniverseCompiler expects an experiment root directory (containing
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

    compiled = compiler.compile(experiment_dir)

    blocked = {"variables.yaml", "rules.yaml", "terminals.yaml", "action_labels.yaml"}
    original_open = Path.open

    def guarded_open(self: Path, *args, **kwargs):  # type: ignore[override]
        if self.name in blocked:
            raise AssertionError(f"Unexpected runtime read of {self}")
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open, raising=False)

    env = create_world_environment(compiled, worlds=("runtime",), level=level_name, device="cpu")
    assert env.observation_dim == compiled.level_summary(level_name).observation_dim


def test_vectorized_env_uses_compiled_vfs_variables_without_profile_synthesis(tmp_path: Path) -> None:
    """Runtime VFS registry should consume compiler-emitted variables directly."""
    experiment_dir = prepare_config_dir(tmp_path, name="experiment")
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
                    "bounds": None,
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
                    "expression": None,
                    "bounds": None,
                    "initial_value": 0.5,
                    "exposed_to": [],
                },
            ],
        }
    }
    (experiment_dir / "variables.yaml").write_text(yaml.dump(keep_pack_meters(experiment_dir, profiles)))

    compiled = UniverseCompiler().compile(experiment_dir, use_cache=False)

    compiled_variable_ids = [var.id for var in compiled.get_level(TEST_LEVEL_NAME).vfs_variables]
    assert compiled_variable_ids.count("day_count") == 1
    assert compiled_variable_ids.count("motivation") == 1

    env = create_world_environment(compiled, worlds=("runtime",), level=TEST_LEVEL_NAME, device="cpu")

    runtime_variable_ids = [var.id for var in env.vfs_variables]
    assert runtime_variable_ids == compiled_variable_ids


def test_vectorized_env_uses_level_programs_without_parsing_or_lowering(monkeypatch: pytest.MonkeyPatch) -> None:
    from townlet.effects.compiler import CommandCompiler
    from townlet.effects.parser import CommandParser
    from townlet.universe.compiled import CompiledUniverse

    compiled = UniverseCompiler().compile(Path("configs/test/items_smoke"), use_cache=False)
    restored = CompiledUniverse.from_dict(compiled.to_dict())

    def unexpected(*args, **kwargs):
        pytest.fail("environment construction called the command frontend")

    monkeypatch.setattr(CommandParser, "parse_command", unexpected)
    monkeypatch.setattr(CommandCompiler, "compile_at", unexpected)
    for universe in (compiled, restored):
        env = create_world_environment(universe, worlds=("runtime",), level="L0_smoke", device="cpu")
        level = universe.get_level("L0_smoke")
        assert env.item_manager is not None
        assert env.item_manager.catalog is env.level.interactions.items
        assert env.affordance_engine.compiled_affordances is env.level.interactions.affordances
        assert env.level.interactions is not level.interactions
        assert env.level.interactions == level.interactions


def test_vectorized_env_uses_compiled_runtime_action_space_without_substrate_rebuild(monkeypatch: pytest.MonkeyPatch) -> None:
    """Runtime action-space construction should not re-read substrate defaults."""
    compiled = UniverseCompiler().compile(Path("configs/test/action_space/grid2d"), use_cache=False)
    runtime_action_space = compiled.get_level("L0").runtime_action_space

    def fail_get_default_actions(self: Grid2DSubstrate):  # type: ignore[override]
        raise AssertionError("Runtime must consume compiled runtime_action_space instead of substrate defaults")

    monkeypatch.setattr(Grid2DSubstrate, "get_default_actions", fail_get_default_actions)

    env = create_world_environment(compiled, worlds=("runtime",), level="L0", device="cpu")

    assert env.action_space.action_dim == runtime_action_space.action_dim
    assert env.action_ids == runtime_action_space.action_ids
