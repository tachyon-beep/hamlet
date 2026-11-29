"""Integration test for items modifying their own VFS state."""

from pathlib import Path

import torch

from tests.test_townlet.helpers.manual_episode import start_vector_action_episode, walk_to_positions
from townlet.universe.compiler import UniverseCompiler


def test_item_use_modifies_item_durability():
    """Using an item should decrease its durability via Effects."""
    compiler = UniverseCompiler()
    universe = compiler.compile(Path("configs/test/items_smoke"), primary_level="L0_smoke", use_cache=False)

    env, step = start_vector_action_episode(universe, level="L0_smoke", worlds=("patient",))
    (medkit_instance,) = [item for item in env.item_manager.worlds[0].active.values() if item.item_type == "medkit"]
    walk_to_positions(env, step, env.positions.new_tensor([medkit_instance.position]))
    step(torch.tensor([env.action_ids["GET"]]))

    # Check initial durability
    initial_durability = env.vfs_registry.read_item(
        profile_name=medkit_instance.vfs_profile, var_name="durability", vfs_index=medkit_instance.vfs_index, reader="engine"
    )
    assert initial_durability == 100.0

    # Use item (USE_SLOT_0 action)
    step(torch.tensor([env.action_ids["USE_SLOT_0"]]))

    # Durability should decrease
    final_durability = env.vfs_registry.read_item(
        profile_name=medkit_instance.vfs_profile, var_name="durability", vfs_index=medkit_instance.vfs_index, reader="engine"
    )
    assert final_durability < initial_durability
    assert final_durability == 90.0  # Expect -10 per use
