"""Check reset and stepped observation widths under each declared vision mode."""

import pytest
import torch

from tests.test_townlet.helpers.config_builder import mutate_curriculum_yaml
from tests.test_townlet.helpers.manual_episode import start_manual_episode


@pytest.mark.parametrize(("vision", "radius"), [("global", None), ("partial", 0.5)])
def test_observation_width_matches_substrate_schema(config_pack_factory, cpu_env_factory, vision, radius):
    pack = config_pack_factory(name=vision)
    mutate_curriculum_yaml(pack, lambda doc: doc["curriculum"].update(active_vision=vision, vision_range=radius))
    env = cpu_env_factory(config_dir=pack, num_agents=1)
    observation, step = start_manual_episode(env)
    assert observation.shape == (1, env.observation_dim)
    assert step(torch.tensor([env.action_ids["WAIT"]])).observations.shape == observation.shape
