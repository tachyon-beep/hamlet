"""Integration test for observing item VFS state."""

from pathlib import Path

from tests.test_townlet.helpers.manual_episode import start_named_action_episode
from townlet.universe.compiler import UniverseCompiler


def test_item_durability_roundtrips_through_vfs_registry(monkeypatch):
    """Item durability should round-trip through the item VFS registry."""
    compiler = UniverseCompiler()
    universe = compiler.compile(Path("configs/test/items_smoke"), primary_level="L0_smoke", use_cache=False)

    env, step = start_named_action_episode(universe, level="L0_smoke", worlds=("owner",))
    (item,) = [item for item in env.item_manager.worlds[0].active.values() if item.item_type == "medkit"]
    execute = env._action_executor._execute_actions

    def write_durability(actions):
        env.vfs_registry.write_item(
            profile_name=item.vfs_profile, var_name="durability", value=75.0, vfs_index=item.vfs_index, writer="engine"
        )
        return execute(actions)

    monkeypatch.setattr(env._action_executor, "_execute_actions", write_durability)
    step("WAIT")
    durability = env.vfs_registry.read_item(profile_name=item.vfs_profile, var_name="durability", vfs_index=item.vfs_index, reader="engine")

    assert durability == 75.0
