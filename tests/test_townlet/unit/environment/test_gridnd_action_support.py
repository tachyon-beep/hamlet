"""Tests for N-dimensional substrate support in VectorizedHamletEnv.

These tests guard against regressions when enabling GridND/ContinuousND
substrates with position_dim >= 4. They focus on action execution and masking,
which are critical for the new high-dimensional environments.
"""

from __future__ import annotations

import itertools
import shutil
from pathlib import Path

import pytest
import torch

from tests.test_townlet.helpers.manual_episode import create_world_environment, start_manual_episode
from townlet.environment.vectorized_env import VectorizedHamletEnv


@pytest.fixture
def gridnd_4d_config_pack(tmp_path: Path) -> Path:
    """Create a temporary config pack backed by a 4D GridND substrate."""
    project_root = Path(__file__).parent.parent.parent.parent.parent
    source_config = project_root / "configs" / "test" / "gridnd_4d_pack"
    dest_config = tmp_path / "gridnd_4d_support"

    shutil.copytree(source_config, dest_config)
    cache_dir = dest_config / ".compiled"
    if cache_dir.exists():
        shutil.rmtree(cache_dir)

    return dest_config


@pytest.fixture
def gridnd_env(
    gridnd_4d_config_pack: Path,
    cpu_device: torch.device,
) -> VectorizedHamletEnv:
    """Instantiate a 4D GridND environment for action support tests."""
    from townlet.universe.compiler import UniverseCompiler

    universe = UniverseCompiler().compile(gridnd_4d_config_pack, primary_level="L0_test", use_cache=False)
    return create_world_environment(universe, level="L0_test", worlds=("four-dimensional",), device=cpu_device)


def _walk(env, step, destination):
    moves = {tuple(action.delta): action.id for action in env.action_space.actions if action.type == "movement"}
    for axis in range(env.substrate.position_dim):
        distance = int(destination[axis] - env.positions[0, axis])
        delta = [0] * env.substrate.position_dim
        delta[axis] = 1 if distance > 0 else -1
        for _ in range(abs(distance)):
            assert not step(torch.tensor([moves[tuple(delta)]], device=env.device)).dones.item()
    assert torch.equal(env.positions[0], destination)


class TestGridNDActions:
    """Validate VectorizedHamletEnv behavior for N-dimensional substrates."""

    def test_interact_mask_uses_nd_index(self, gridnd_env: VectorizedHamletEnv) -> None:
        """INTERACT mask should live at index 2 * position_dim for GridND."""
        env = gridnd_env
        _, step = start_manual_episode(env)

        interact_idx = 2 * env.substrate.position_dim

        # Find a position that is guaranteed to be off all affordances.
        occupied_positions = {tuple(pos[0].tolist()) for _, pos in env.affordance_layout.items()}
        cells = itertools.product(*(range(size) for size in env.substrate.dimension_sizes))
        start = env.positions[0].tolist()
        nearest_free = min(
            (cell for cell in cells if cell not in occupied_positions),
            key=lambda cell: sum(abs(x - y) for x, y in zip(cell, start, strict=True)),
        )
        _walk(env, step, env.positions.new_tensor(nearest_free))
        action_masks = env.get_action_masks()

        assert not action_masks[0, interact_idx], "INTERACT should be masked off-affordance at index 2 * position_dim"

    def test_execute_actions_supports_high_dim_movements(self, gridnd_env: VectorizedHamletEnv) -> None:
        """_execute_actions should handle ± movements for every GridND axis."""
        env = gridnd_env
        _, step = start_manual_episode(env)

        dim_sizes = env.substrate.dimension_sizes
        last_dim = env.substrate.position_dim - 1

        start_position = torch.tensor(
            [size // 2 for size in dim_sizes],
            dtype=env.positions.dtype,
            device=env.device,
        )
        _walk(env, step, start_position)

        positive_action_index = env.substrate.position_dim + last_dim  # D{last_dim}_POS
        actions = torch.tensor([positive_action_index], device=env.device)

        step(actions)

        expected_position = start_position.clone()
        expected_position[last_dim] = min(dim_sizes[last_dim] - 1, start_position[last_dim].item() + 1)

        assert torch.equal(env.positions[0], expected_position), "High-dimensional movement should update the targeted axis"
