"""Unit tests for dynamic tensor sizing in engine layer.

Tests that VectorizedHamletEnv creates correctly-sized
tensors based on the declared meters (bounded agent scalars) instead of hardcoded 8.
"""

from typing import TYPE_CHECKING

from tests.test_townlet.helpers.meter_variables import meter_columns

if TYPE_CHECKING:  # pragma: no cover - typing only
    from townlet.environment.vectorized_env import VectorizedHamletEnv


def _expected_observation_dim(env: VectorizedHamletEnv) -> int:
    """Helper to use compiled metadata for observation dimension."""

    return env.metadata.observation_dim


class TestVectorizedEnvDynamicSizing:
    """Test that VectorizedHamletEnv creates correct-sized tensors."""

    def test_4meter_meters_tensor_size(self, task001_env_4meter):
        """VectorizedHamletEnv should create [num_agents, 4] meters tensor for 4-meter config."""
        env = task001_env_4meter
        num_agents = env.num_agents

        # Meters tensor should be [num_agents, 4] not [num_agents, 8]
        # The agent state roster is every stored agent scalar: the 4 meters, each at its own column, and the
        # pack's other stored agent scalars.
        roster = env.vfs_registry.agent_state_names
        assert env.vfs_registry.agent_state().shape == (num_agents, len(roster))
        assert len(meter_columns(env)) == 4
        assert all(roster[column] == name for name, column in meter_columns(env).items())

    def test_12meter_meters_tensor_size(self, task001_env_12meter):
        """VectorizedHamletEnv should create [num_agents, 12] meters tensor for 12-meter config."""
        env = task001_env_12meter
        num_agents = env.num_agents

        # Meters tensor should be [num_agents, 12] not [num_agents, 8]
        # The agent state roster is every stored agent scalar: the 12 meters, each at its own column, and the
        # pack's other stored agent scalars.
        roster = env.vfs_registry.agent_state_names
        assert env.vfs_registry.agent_state().shape == (num_agents, len(roster))
        assert len(meter_columns(env)) == 12
        assert all(roster[column] == name for name, column in meter_columns(env).items())

    def test_4meter_observation_dim_full_obs(self, task001_env_4meter):
        """VectorizedHamletEnv should compute correct obs_dim for 4-meter full obs config."""

        env = task001_env_4meter
        expected_dim = _expected_observation_dim(env)
        assert env.observation_dim == expected_dim, f"Expected obs_dim={expected_dim} for 4-meter full obs, got {env.observation_dim}"

    def test_12meter_observation_dim_full_obs(self, task001_env_12meter):
        """VectorizedHamletEnv should compute correct obs_dim for 12-meter full obs config."""
        env = task001_env_12meter
        expected_dim = _expected_observation_dim(env)
        assert env.observation_dim == expected_dim, f"Expected obs_dim={expected_dim} for 12-meter full obs, got {env.observation_dim}"
