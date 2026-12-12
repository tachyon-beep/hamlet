"""One-tick vertical trace through the sole compact token transport."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from tests.test_townlet._fixtures.brain_configs import flat_brain
from tests.test_townlet.helpers.manual_episode import create_world_environment, start_manual_episode
from townlet.agent.network_factory import NetworkFactory
from townlet.training.replay_buffer import ReplayBuffer
from townlet.universe.compiler import UniverseCompiler


def test_l1_compact_vertical_trace() -> None:
    device = torch.device("cpu")
    universe = UniverseCompiler().compile(
        Path("configs/default_curriculum"),
        primary_level="L1_full_observability",
        use_cache=False,
    )
    env = create_world_environment(universe, level="L1_full_observability", worlds=("a", "b"), device=device)
    observations, step = start_manual_episode(env)
    actions = torch.full((env.num_agents,), env.action_ids["WAIT"], dtype=torch.long)
    result = step(actions)
    next_observations, rewards, dones = result.observations, result.rewards, result.dones
    assert observations.shape == next_observations.shape == (env.num_agents, 102)
    assert env.token_spec.total_dims == env.observation_dim == 102

    replay = ReplayBuffer(capacity=4, device=device)
    replay.push(
        observations,
        actions,
        rewards,
        next_observations,
        dones,
    )
    batch = replay.sample(batch_size=2, lineage=None)
    assert batch["observations"].shape == (2, 102)

    flat = NetworkFactory.build(
        flat_brain(hidden=[16], activation="relu", dropout=0.0, layer_norm=False),
        obs_dim=env.token_spec.total_dims,
        action_dim=env.action_dim,
        token_spec=None,
    )
    assert flat(batch["observations"]).shape == (2, env.action_dim)

    from townlet.agent.token_input import TokenInputAssembler

    variable_type = env.token_spec.get_type("variable_element")
    variable_layout = env.token_spec.compact_layout().get_type("variable_element")
    assert variable_type is not None and variable_layout is not None
    compact_variable_rows = batch["observations"][:, variable_layout.start : variable_layout.end].view(
        2,
        variable_layout.capacity,
        variable_layout.compact_row_width,
    )
    fixed_variable_rows = TokenInputAssembler(env.token_spec).expand_type("variable_element", compact_variable_rows)
    projection = nn.Linear(len(variable_type.payload_features), 8)
    projected = projection(fixed_variable_rows[:, :, 1:])
    assert fixed_variable_rows.shape == (2, variable_type.capacity, variable_type.fixed_row_width)
    assert projected.shape == (2, variable_type.capacity, 8)
