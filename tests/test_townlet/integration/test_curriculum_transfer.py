"""Tests for checkpoint transfer across curriculum levels."""

from pathlib import Path

import torch

from tests.test_townlet.utils.builders import make_vectorized_env_from_pack


def test_l0_and_l1_have_same_action_dim():
    """L0 and L1 should have same action_dim (enables checkpoint transfer)."""
    env_l0 = make_vectorized_env_from_pack(
        Path("configs/default_curriculum"),
        level_name="L0_0_minimal",
        num_agents=1,
        device=torch.device("cpu"),
    )

    env_l1 = make_vectorized_env_from_pack(
        Path("configs/default_curriculum"),
        level_name="L1_full_observability",
        num_agents=1,
        device=torch.device("cpu"),
    )

    # CRITICAL: Same action_dim enables checkpoint transfer
    assert (
        env_l0.action_dim == env_l1.action_dim
    ), f"L0 and L1 must have same action_dim for checkpoint transfer. L0: {env_l0.action_dim}, L1: {env_l1.action_dim}"


def test_l0_and_l1_share_global_vocabulary():
    """L0 and L1 should share the same compiled action vocabulary."""
    env_l0 = make_vectorized_env_from_pack(
        Path("configs/default_curriculum"),
        level_name="L0_0_minimal",
        num_agents=1,
        device=torch.device("cpu"),
    )

    env_l1 = make_vectorized_env_from_pack(
        Path("configs/default_curriculum"),
        level_name="L1_full_observability",
        num_agents=1,
        device=torch.device("cpu"),
    )

    # A transferred action head needs each name at the same index.
    assert env_l0.action_ids == env_l1.action_ids, "L0 and L1 must share the same action IDs"
    for env in (env_l0, env_l1):
        assert env.action_space.get_action_by_name("WAIT").source == "custom"
