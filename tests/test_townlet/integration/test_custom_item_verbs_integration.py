"""Integration coverage for custom item verbs (local/inventory) in action space and runtime."""

import shutil
from pathlib import Path

import torch
import yaml

from tests.test_townlet.helpers.item_episode import place_agents_at_origin, place_start_item_at_origin
from tests.test_townlet.helpers.manual_episode import start_manual_episode
from tests.test_townlet.utils.builders import make_vectorized_env_from_pack
from townlet.config.items_config import build_item_command_action_name
from townlet.universe.compiler import UniverseCompiler


def test_custom_item_verbs_flow_from_config_to_runtime(tmp_path, monkeypatch):
    """Custom item verbs should surface in action metadata, mask correctly, and execute effects."""
    source_pack = Path("configs/test/items_smoke")
    config_pack = tmp_path / "pack"
    shutil.copytree(source_pack, config_pack)

    items_path = config_pack / "items.yaml"
    data = yaml.safe_load(items_path.read_text())
    apple = next(it for it in data["items"]["item_types"] if it["id"] == "apple")
    apple["interactions"]["local_commands"] = [
        {
            "name": "EAT_LOCAL",
            "description": "Eat an apple on the ground",
            "effects": [{"modify": "bar.energy", "value": "bar.energy - 0.05"}],
        }
    ]
    apple["interactions"]["inventory_commands"] = [
        {
            "name": "EAT_HELD",
            "description": "Eat an apple while holding it",
            "effects": [{"modify": "bar.energy", "value": "bar.energy - 0.10"}],
        }
    ]
    items_path.write_text(yaml.safe_dump(data, sort_keys=False))

    place_start_item_at_origin(config_pack, "L0_smoke", "apple")

    compiler = UniverseCompiler()
    universe = compiler.compile(config_pack, primary_level="L0_smoke", use_cache=False)

    local_action = build_item_command_action_name("apple", "EAT_LOCAL", "local")
    inventory_action = build_item_command_action_name("apple", "EAT_HELD", "inventory")
    action_names = {a.name for a in universe.get_level("L0_smoke").action_metadata.actions}
    assert local_action in action_names
    assert inventory_action in action_names

    env = make_vectorized_env_from_pack(config_pack, level_name="L0_smoke", num_agents=1, device="cpu")
    place_agents_at_origin(env, monkeypatch)
    _, step = start_manual_episode(env)
    energy_idx = env.meter_name_to_index["energy"]

    masks = env.get_action_masks()
    local_id = env.action_space.get_action_by_name(local_action).id
    assert bool(masks[0, local_id].item()) is True

    before = env.vfs_registry.agent_state()[0, energy_idx].item()
    step(torch.tensor([local_id], device=env.device))
    after = env.vfs_registry.agent_state()[0, energy_idx].item()
    assert after < before

    step(torch.tensor([env.action_ids["GET"]], device=env.device))
    masks = env.get_action_masks()
    inventory_id = env.action_space.get_action_by_name(inventory_action).id
    assert bool(masks[0, inventory_id].item()) is True

    before = env.vfs_registry.agent_state()[0, energy_idx].item()
    step(torch.tensor([inventory_id], device=env.device))
    after = env.vfs_registry.agent_state()[0, energy_idx].item()
    assert after < before
