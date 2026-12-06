"""Arrange a reachable level-start item before the environment captures its reset state."""

from pathlib import Path

import pytest
import torch
import yaml

from townlet.environment.vectorized_env import VectorizedHamletEnv


def place_start_item_at_origin(pack: Path, level: str, item_type: str) -> None:
    path = pack / "levels" / level / "items.yaml"
    appearance = yaml.safe_load(path.read_text())
    rule = next(rule for rule in appearance["items_appearance"]["items"] if rule["item_type"] == item_type)
    rule.update(spawn_count=1, placement={"mode": "fixed", "fixed_positions": [[0, 0]]})
    appearance["items_appearance"]["items"] = [rule]
    path.write_text(yaml.safe_dump(appearance, sort_keys=False))


def place_agents_at_origin(env: VectorizedHamletEnv, monkeypatch: pytest.MonkeyPatch) -> None:
    place_layout = env._place_episode_layout

    def at_origin(context):
        return torch.zeros_like(place_layout(context))

    monkeypatch.setattr(env, "_place_episode_layout", at_origin)
