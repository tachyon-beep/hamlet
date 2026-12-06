"""Partial observability filters tokens without allocating raster windows."""

import torch
import yaml

from tests.test_townlet.helpers.config_builder import mutate_curriculum_yaml, mutate_stratum_yaml
from tests.test_townlet.utils.builders import make_vectorized_env_from_pack


def test_gridnd_4d_partial_observability_is_supported(config_pack_factory) -> None:
    config_dir = config_pack_factory(name="gridnd_4d_partial")

    def set_gridnd(data: dict) -> None:
        data["stratum"]["substrate"] = {
            "type": "gridnd",
            "gridnd": {
                "rank": 4,
                "distance_metric": "manhattan",
                "topology": "hypercube",
            },
        }

    mutate_stratum_yaml(config_dir, set_gridnd)
    mutate_curriculum_yaml(config_dir, lambda data: data["curriculum"].update({"active_vision": "partial", "vision_range": 0.5}))
    arena_path = config_dir / "levels" / "L0_test" / "arena.yaml"
    arena = yaml.safe_load(arena_path.read_text())
    arena["arena"]["axes"] = [{"size": 5, "boundary": "clamp"}] * 4
    arena_path.write_text(yaml.safe_dump(arena, sort_keys=False))

    env = make_vectorized_env_from_pack(
        config_dir,
        level_name="L0_test",
        num_agents=1,
        device=torch.device("cpu"),
    )

    assert env.partial_observability is True
    assert env.substrate.position_dim == 4
    assert not hasattr(env, "local_window_size")
    assert not hasattr(env, "vision_radius")
