"""Build the declared brain against compiled observation and action dimensions."""

from __future__ import annotations

from typing import TYPE_CHECKING

from townlet.agent.networks import QNetwork

if TYPE_CHECKING:
    from townlet.config.brain_config import BrainConfig
    from townlet.universe.dto.token_spec import TokenSpec


class NetworkFactory:
    @staticmethod
    def build(config: BrainConfig, *, obs_dim: int, action_dim: int, token_spec: TokenSpec | None) -> QNetwork:
        return QNetwork(config, obs_dim=obs_dim, action_dim=action_dim, token_spec=token_spec)
