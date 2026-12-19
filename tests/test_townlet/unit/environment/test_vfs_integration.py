"""VFS integration tests for variable-meter universes.

These tests ensure that:
    - Compiled universes respect the configured meter count (4 / 12 meters).
    - Observation dimensions change when the meter vocabulary changes.
    - Environment meter tensors and name/index mappings stay aligned with
      the compiled universe metadata.
    - Cross-file meter misconfiguration fails loudly.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.test_townlet.helpers.group_declarations import agent_members
from tests.test_townlet.helpers.manual_episode import start_manual_episode
from tests.test_townlet.helpers.meter_variables import meter_columns, meter_roster
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.universe.compiled import CompiledUniverse


class TestVariableMeterVFSIntegration:
    """Integration tests for VFS + variable meter packs."""

    def test_4meter_universe_metadata_matches_env(
        self,
        compile_universe: callable,
        task001_config_4meter: Path,
        task001_env_4meter: VectorizedHamletEnv,
    ) -> None:
        """4-meter pack should compile with 4 meters and consistent env."""
        compiled: CompiledUniverse = compile_universe(task001_config_4meter)

        # Universe metadata
        assert len(meter_roster(compiled.get_level(task001_env_4meter.level_name))) == 4
        assert compiled.level_summary(task001_env_4meter.level_name).observation_dim > 0

        # Environment should agree with compiled universe
        assert task001_env_4meter.vfs_registry.agent_state().shape[1] == len(task001_env_4meter.vfs_registry.agent_state_names)
        assert len(meter_columns(task001_env_4meter)) == 4
        assert task001_env_4meter.observation_dim == compiled.level_summary(task001_env_4meter.level_name).observation_dim

        obs, _ = start_manual_episode(task001_env_4meter)
        assert obs.shape[1] == task001_env_4meter.observation_dim

    def test_12meter_universe_metadata_matches_env(
        self,
        compile_universe: callable,
        task001_config_12meter: Path,
        task001_env_12meter: VectorizedHamletEnv,
    ) -> None:
        """12-meter pack should compile with 12 meters and consistent env."""
        compiled: CompiledUniverse = compile_universe(task001_config_12meter)

        assert len(meter_roster(compiled.get_level(task001_env_12meter.level_name))) == 12
        assert compiled.level_summary(task001_env_12meter.level_name).observation_dim > 0

        assert task001_env_12meter.vfs_registry.agent_state().shape[1] == len(task001_env_12meter.vfs_registry.agent_state_names)
        assert len(meter_columns(task001_env_12meter)) == 12
        assert task001_env_12meter.observation_dim == compiled.level_summary(task001_env_12meter.level_name).observation_dim

        obs, _ = start_manual_episode(task001_env_12meter)
        assert obs.shape[1] == task001_env_12meter.observation_dim

    def test_obs_dim_increases_when_meter_count_increases(
        self,
        compile_universe: callable,
        task001_config_4meter: Path,
        task001_config_12meter: Path,
    ) -> None:
        """Compiled obs_dim should increase when we add meters."""
        compiled_4 = compile_universe(task001_config_4meter)
        compiled_12 = compile_universe(task001_config_12meter)

        (level_4,) = compiled_4.all_levels
        (level_12,) = compiled_12.all_levels
        assert len(meter_roster(compiled_4.get_level(level_4))) == 4
        assert len(meter_roster(compiled_12.get_level(level_12))) == 12
        assert compiled_12.level_summary(level_12).observation_dim > compiled_4.level_summary(level_4).observation_dim


def test_meter_affordance_mismatch_fails_fast(tmp_path: Path, compile_universe: callable, test_config_pack_path: Path) -> None:
    """Universe compiler should reject mismatched meter and affordance vocabularies.

    This creates a minimal broken pack by copying the canonical test config and
    removing one meter's variable declaration while retaining the affordances and rules
    that read and write it.
    """
    from shutil import copytree

    import yaml

    from townlet.universe.errors import CompilationError

    broken_pack = tmp_path / "broken_vfs_pack"
    copytree(test_config_pack_path, broken_pack, ignore=lambda *_: {".compiled"})
    variables_path = broken_pack / "groups.yaml"
    document = yaml.safe_load(variables_path.read_text())
    declarations = agent_members(document)
    assert any(declaration["id"] == "hygiene" for declaration in declarations)
    declarations[:] = [declaration for declaration in declarations if declaration["id"] != "hygiene"]
    variables_path.write_text(yaml.safe_dump(document, sort_keys=False))

    # Leave affordances and rules unchanged; their references to the removed meter must refuse.
    with pytest.raises(CompilationError) as refused:
        compile_universe(broken_pack)
    message = str(refused.value)
    assert "'hygiene' names no variable" in message
    assert "affordances.yaml" in message
