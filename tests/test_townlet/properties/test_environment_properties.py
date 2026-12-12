"""Property-based tests for VectorizedHamletEnv.

These tests use Hypothesis to generate random inputs and verify that
universal invariants hold across all possible inputs.

Properties tested:
1. Agent positions never leave grid bounds after any action sequence
2. Meter values stay within each authored range after any interaction sequence
3. Observations always match expected dimensions regardless of state
4. Temporal features are always valid (sin² + cos² = 1)

Note: ObservationBuilder was removed in VFS integration.
"""

from pathlib import Path

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.test_townlet.helpers.manual_episode import start_manual_episode
from tests.test_townlet.helpers.meter_variables import meter_roster
from tests.test_townlet.utils.builders import make_vectorized_env_from_pack
from townlet.determinism import seed_all


def _draw_legal_actions(env, data):
    masks = env.get_action_masks()
    actions = []
    for lane, mask in enumerate(masks):
        if env.dones[lane]:
            actions.append(env.action_ids["WAIT"])
        else:
            legal = mask.nonzero().flatten().tolist()
            assert legal, "live lane must have a legal action"
            actions.append(data.draw(st.sampled_from(legal)))
    return torch.tensor(actions, device=env.device)


class TestEnvironmentBoundaryProperties:
    """Property tests for environment boundaries and constraints."""

    @given(
        action_sequence=st.lists(st.integers(min_value=0, max_value=5), min_size=1, max_size=50),
    )
    @settings(max_examples=50)  # Reduce examples for faster tests
    def test_agents_never_leave_grid_bounds(self, action_sequence):
        """Property: Agent positions remain inside each substrate axis after any action sequence.

        This tests the fundamental spatial constraint that agents cannot move
        outside the grid boundaries, regardless of action sequence.

        The substrate is the sole shape authority.
        """
        seed_all(42)
        env = make_vectorized_env_from_pack(
            Path("configs/default_curriculum"),
            level_name="L1_full_observability",
            num_agents=1,
            device=torch.device("cpu"),
        )

        # Reset environment
        obs, step = start_manual_episode(env)
        assert obs.shape[0] == 1  # Single agent

        width = env.substrate.width
        height = env.substrate.height

        # Execute action sequence
        for action in action_sequence:
            actions = torch.tensor([action])
            if env.get_action_masks()[0, action]:
                step(actions)
            else:
                before = env.positions.clone()
                with pytest.raises(ValueError, match="manual actions must be legal"):
                    step(actions)
                assert torch.equal(env.positions, before)

            # PROPERTY: Positions always in bounds
            positions = env.positions
            assert torch.all(positions[:, 0] >= 0), f"X position {positions[0, 0]} < 0"
            assert torch.all(positions[:, 0] < width), f"X position {positions[0, 0]} >= {width}"
            assert torch.all(positions[:, 1] >= 0), f"Y position {positions[0, 1]} < 0"
            assert torch.all(positions[:, 1] < height), f"Y position {positions[0, 1]} >= {height}"

            # Stop if agent dies (no more actions possible)
            if env.dones[0]:
                break

    @given(
        num_agents=st.integers(min_value=1, max_value=8),
        num_steps=st.integers(min_value=1, max_value=30),
        data=st.data(),
    )
    @settings(max_examples=30)
    def test_meters_stay_in_valid_range(self, num_agents, num_steps, data):
        """Every physical transition keeps each meter within its declared bounds."""
        seed_all(42)
        env = make_vectorized_env_from_pack(
            Path("configs/default_curriculum"),
            level_name="L1_full_observability",
            num_agents=num_agents,
            device=torch.device("cpu"),
        )

        _, step = start_manual_episode(env)

        # Execute random actions
        for _ in range(num_steps):
            actions = _draw_legal_actions(env, data)
            result = step(actions)

            meters = [variable for variable in env.level.vfs_variables if variable.id in meter_roster(env.level)]
            assert meters
            for meter in meters:
                low, high = meter.bounds
                column = env.vfs_registry.agent_state()[:, env.vfs_registry.agent_state_columns[meter.id]]
                assert torch.all(column >= low), (meter.id, column, low)
                assert torch.all(column <= high), (meter.id, column, high)

            # Stop if all agents dead
            if torch.all(result.dones):
                break

    @given(
        config_name=st.sampled_from(
            [
                "configs/default_curriculum",
            ]
        ),
        num_agents=st.integers(min_value=1, max_value=4),
        data=st.data(),
    )
    @settings(max_examples=40)
    def test_observations_always_match_expected_dimensions(self, config_name, num_agents, data):
        """Property: Observations always match observation_dim regardless of state.

        The observation dimension is computed at initialization and should
        never change during environment execution.
        """

        seed_all(42)
        env = make_vectorized_env_from_pack(
            Path(config_name),
            level_name="L1_full_observability",
            num_agents=num_agents,
            device=torch.device("cpu"),
        )

        # Reset and check initial observation
        obs, step = start_manual_episode(env)
        expected_dim = env.observation_dim

        # PROPERTY: Initial observations match expected dimension
        assert obs.shape == (num_agents, expected_dim), f"Expected {(num_agents, expected_dim)}, got {obs.shape}"

        # Execute random actions and verify dimensions persist
        for _ in range(10):
            actions = _draw_legal_actions(env, data)
            result = step(actions)

            # PROPERTY: Observations always match expected dimension
            obs = result.observations
            assert obs.shape == (num_agents, expected_dim), f"Expected {(num_agents, expected_dim)}, got {obs.shape}"

            if torch.all(result.dones):
                break
