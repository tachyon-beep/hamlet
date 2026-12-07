"""Action labels flowing from compiler metadata rather than runtime file loading."""

import shutil
from pathlib import Path

import pytest
import yaml

from tests.test_townlet.utils import builders
from tests.test_townlet.utils.builders import make_vectorized_env_from_pack


@pytest.fixture(autouse=True)
def invalidate_compiled_cache(test_config_pack_path):
    """Force recompilation so action labels from the compiler are present.

    Removes the whole ``.compiled`` directory rather than a single filename. Since
    WS-1(a) there is one artifact per level (``universe-<level>.msgpack``), so the
    old ``unlink("universe.msgpack")`` would silently delete nothing and this suite
    would run against a stale cache — passing for the wrong reason.
    """
    pack_path = Path(test_config_pack_path).resolve()
    builders._UNIVERSE_CACHE.pop(pack_path, None)
    shutil.rmtree(pack_path / ".compiled", ignore_errors=True)


class TestActionLabelLoading:
    """Test action labels provided via compiler metadata."""

    def test_custom_action_labels_from_config(self, cpu_device, tmp_path):
        """Should propagate custom action labels through compiler metadata.

        Users can supply `action_labels.yaml`; the compiler should embed those
        labels into ActionSpaceMetadata and VectorizedHamletEnv should reflect
        them at runtime.
        """
        config_dir = tmp_path / "custom_labels_config"
        # Use model_config as v2.1-compatible base pack.
        shutil.copytree(Path("configs/test/model_config"), config_dir)

        action_labels_config = {
            "custom": {
                0: "PORT",  # Custom name for LEFT
                1: "STARBOARD",  # Custom name for RIGHT
                2: "AFT",  # Custom name for DOWN
                3: "FORE",  # Custom name for UP
                4: "USE",  # A pack may relabel INTERACT; its canonical name stays
                5: "WAIT",
            }
        }
        with open(config_dir / "action_labels.yaml", "w") as f:
            yaml.safe_dump({"action_labels": action_labels_config}, f, sort_keys=False)

        env = make_vectorized_env_from_pack(
            config_dir,
            level_name="L0_test",
            num_agents=1,
            device=cpu_device,
        )

        # Labels should be present in compiler metadata and exposed on the env.
        compiled_labels = env.level.action_metadata.labels
        assert env.action_labels is not None  # Rehydrated ActionLabels wrapper
        assert env.action_labels.labels == compiled_labels  # runtime view mirrors compiler metadata
        label_values = list(compiled_labels.values())
        assert "PORT" in label_values, "Custom label 'PORT' should be loaded"
        assert "STARBOARD" in label_values, "Custom label 'STARBOARD' should be loaded"
        assert "AFT" in label_values, "Custom label 'AFT' should be loaded"
        assert "FORE" in label_values, "Custom label 'FORE' should be loaded"
        # Canonical names are untouched by labels; the viewer keys INTERACT on them.
        assert env.get_action_label_names()[4] == "USE"
        assert env.get_action_names()[4] == "INTERACT"
        assert env.get_action_names() == {action.id: action.name for action in env.level.action_metadata.actions}

    def test_default_action_labels_when_no_config(self, cpu_device, test_config_pack_path):
        """Should use default 'gaming' preset when no action_labels.yaml exists."""
        # test_config_pack_path doesn't have action_labels.yaml, so should use default
        env = make_vectorized_env_from_pack(
            test_config_pack_path,
            level_name="L0_test",
            num_agents=1,
            device=cpu_device,
        )

        # Verify default labels are embedded via compiler metadata and match runtime view
        compiled_labels = env.level.action_metadata.labels
        assert env.action_labels is not None
        assert env.action_labels.labels == compiled_labels
        # Default preset should cover canonical movement + meta actions (custom actions may extend the set)
        base_labels = {"UP", "DOWN", "LEFT", "RIGHT", "INTERACT", "WAIT"}
        assert base_labels.issubset(set(compiled_labels.values()))
