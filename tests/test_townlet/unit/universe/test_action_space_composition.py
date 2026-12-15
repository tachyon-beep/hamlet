"""Tests for action space composition and legacy action-effect rejection."""

import shutil
import tempfile
from pathlib import Path

import pytest
import yaml

from townlet.universe.compiler import UniverseCompiler

LEVEL_NAME = "L0"


@pytest.fixture
def temp_config_with_global_actions():
    """Create a temporary config directory and manage actions.yaml safely."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir)

        # Copy static v2.1 action-space test pack as the base (known to compile successfully)
        repo_root = Path(__file__).parent.parent.parent.parent.parent
        source_config = repo_root / "configs" / "test" / "action_space" / "grid2d"

        # Copy entire experiment pack structure (experiment.yaml, stratum.yaml, levels/, etc.)
        shutil.copytree(source_config, config_path, dirs_exist_ok=True)

        actions_path = config_path / "actions.yaml"
        backup_content = actions_path.read_text() if actions_path.exists() else None

        try:
            yield {
                "config_dir": config_path,
                "actions_path": actions_path,
            }
        finally:
            # Restore original content if we had a backup
            if backup_content is not None:
                actions_path.write_text(backup_content)
            # No cleanup/deletion - CI environment is transitory


class TestLegacyActionEffectRejection:
    """Legacy custom action meter effects must fail at the config boundary."""

    def test_action_with_legacy_costs_fails_compilation(self, temp_config_with_global_actions):
        """Action costs now belong in VTC writes, not actions.yaml custom action fields."""
        config_dir = temp_config_with_global_actions["config_dir"]
        actions_path = temp_config_with_global_actions["actions_path"]

        actions_path.write_text("""
actions:
  version: "1.0"
  custom_actions:
    - name: REST
      when: "true"
      description: "Rest to recover energy"
      source_affordance: null
      writes: []
      commands: []
      costs:
        energy: -0.1
  labels:
    preset: gaming
""")

        compiler = UniverseCompiler()

        with pytest.raises(Exception) as exc_info:
            compiler.compile(config_dir, use_cache=False)

        error_msg = str(exc_info.value)
        assert "costs" in error_msg
        assert "extra" in error_msg.lower() or "not permitted" in error_msg.lower()

    def test_action_with_legacy_effects_fails_compilation(self, temp_config_with_global_actions):
        """Action effects now belong in VTC writes, not actions.yaml custom action fields."""
        config_dir = temp_config_with_global_actions["config_dir"]
        actions_path = temp_config_with_global_actions["actions_path"]

        actions_path.write_text("""
actions:
  version: "1.0"
  custom_actions:
    - name: MEDITATE
      when: "true"
      description: "Meditate to improve mood"
      source_affordance: null
      writes: []
      commands: []
      effects:
        mood: 0.3
  labels:
    preset: gaming
""")

        compiler = UniverseCompiler()

        with pytest.raises(Exception) as exc_info:
            compiler.compile(config_dir, use_cache=False)

        error_msg = str(exc_info.value)
        assert "effects" in error_msg
        assert "extra" in error_msg.lower() or "not permitted" in error_msg.lower()

    @pytest.mark.parametrize(("selected", "expected"), [([], set()), (["REST"], {"REST"})])
    def test_custom_actions_are_enabled_only_by_level(self, temp_config_with_global_actions, selected, expected):
        """An unselected custom definition compiles but never becomes enabled."""
        config_dir = temp_config_with_global_actions["config_dir"]
        actions_path = temp_config_with_global_actions["actions_path"]

        actions_path.write_text("""
actions:
  version: "1.0"
  custom_actions:
    - name: REST
      when: "true"
      description: "Do nothing"
      source_affordance: null
      writes: []
      commands: []
  labels:
    preset: gaming
""")

        level_path = config_dir / "levels" / LEVEL_NAME / "level.yaml"
        level_doc = yaml.safe_load(level_path.read_text())
        level_doc["level"]["enabled_actions"] = {"custom": selected}
        level_path.write_text(yaml.safe_dump(level_doc, sort_keys=False))
        evaluation = level_path.with_name("evaluation.yaml")
        protocol = yaml.safe_load(evaluation.read_text())
        del protocol["evaluation"]["baselines"]["wait"]
        evaluation.write_text(yaml.safe_dump(protocol, sort_keys=False))

        result = UniverseCompiler().compile(config_dir, use_cache=False)
        actions = result.get_level(LEVEL_NAME).action_metadata.actions
        assert {action.name for action in actions if action.source == "custom" and action.enabled} == expected
        assert any(action.source == "substrate" and action.enabled for action in actions)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
