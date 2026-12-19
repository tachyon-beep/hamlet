"""Integration tests for item VFS in agent observations."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from tests.test_townlet.helpers.manual_episode import create_world_environment, start_manual_episode
from tests.test_townlet.regressions.fixtures.episode_lanes import build_compiled_parent, step_named_actions
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.universe.compiler import UniverseCompiler
from townlet.vfs.schema import VariableScope

# The variable_element token publishes every exposed registry variable: the pack's three
# exposed agent scalars (its meters, in declaration order) and the item-arena slots.
ITEMS_SMOKE_AGENT_ROWS = ["energy", "health", "money"]


def _item_slots(env) -> list[int]:
    """The variable_element slots bound to item-scope variables; the agent rows are pinned apart."""
    bindings = env.token_spec.get_type("variable_element").slot_bindings
    assert [b.filler_ref for b in bindings if b.scope is not VariableScope.ITEM] == ITEMS_SMOKE_AGENT_ROWS
    item_slots = [b.slot_index for b in bindings if b.scope is VariableScope.ITEM]
    assert item_slots and all(bindings[slot].filler_ref.startswith("medkit.durability[") for slot in item_slots)
    return item_slots


# These tests pin profile-driven item VFS observations, and verify test isolation and
# registry cleanup.


def spawn_and_pickup_item(
    env: VectorizedHamletEnv,
    agent_idx: int,
    item_type: str,
    initial_state: dict[str, float] | None = None,
) -> int:
    """Helper to spawn item and assign to agent inventory.

    Bypasses the GET action and adds the freshly-spawned item to the agent's
    inventory directly, then lifts it from the world if exclusive. This
    sidesteps GET's position-arbitration (which picks the oldest item at the
    cell by insertion order) so a co-located initial-spawned item cannot
    shadow the helper's spawn. Side effects of GET that this helper does NOT
    reproduce: `take` interaction commands, env tick advancement, and
    bar depletion. None of the tests in this file depend on those.

    Args:
        env: Environment instance
        agent_idx: Which agent should pick up the item
        item_type: Type of item to spawn (e.g., "apple", "medkit")
        initial_state: Optional custom VFS state for the item

    Returns:
        instance_id: The item instance ID
    """
    # Get agent's current position
    agent_pos = tuple(env.positions[agent_idx].tolist())

    current_tick = env.step_counts[0].item() if env.step_counts.numel() > 0 else 0

    # Spawn item at agent's position
    item = env.item_manager.spawn_item(
        env.item_manager.world_of_agent(agent_idx),
        item_type=item_type,
        position=agent_pos,
        current_tick=current_tick,
        initial_state=initial_state,
    )

    if item is None:
        raise RuntimeError(f"Failed to spawn {item_type} at {agent_pos}")

    # Add directly to inventory rather than firing GET. GET picks the first
    # item it finds at the agent's cell by insertion order, so an
    # initial-spawned item from `spawn_initial_items` co-located with the
    # agent would shadow this helper's spawn — silently turning every
    # `initial_state` override into the profile default. Direct insertion
    # guarantees the test sees the item it asked for.
    if not env.item_manager.collections.add(agent_idx, "bag", item, slot=None, owner=None):
        raise RuntimeError(f"Inventory full; could not add {item_type} for agent {agent_idx}")

    assert env.item_manager.attach_item(item.instance_id, index=agent_idx, is_item=False)
    return item.instance_id


def test_spawn_and_pickup_helper_is_robust_to_colocated_items():
    """Regression: spawn_and_pickup_item must pick up its own spawn, not a co-located pre-existing item.

    The items_smoke level spawns 3 apples + 1 medkit at random positions via
    ``spawn_initial_items``. When one of those happens to land on agent 0's
    starting cell, the GET action picks the older item (insertion order),
    so the test's freshly-spawned apple with a custom ``initial_state`` is
    silently shadowed. This caused `test_item_vfs_masking_with_different_profiles`
    to flake (~10-20% of full-suite runs).
    """
    config_dir = Path("configs/test/items_smoke")

    compiler = UniverseCompiler()
    compiled = compiler.compile(config_dir, use_cache=False)

    env = create_world_environment(compiled, level="L0_smoke", worlds=("item-world",), device="cpu")

    start_manual_episode(env)

    # Force the collision: spawn a default apple at agent 0's exact cell BEFORE
    # the helper runs. Without the despawn-co-located fix, the helper's GET
    # would pick this one (freshness=100) rather than the helper's spawn.
    agent_pos = tuple(env.positions[0].tolist())
    preexisting = env.item_manager.spawn_item(0, item_type="apple", position=agent_pos, current_tick=0)
    assert preexisting is not None, "Pre-existing apple must spawn successfully"
    preexisting_id = preexisting.instance_id

    helper_id = spawn_and_pickup_item(env, 0, "apple", initial_state={"freshness": 42.0})

    held_id = env.item_manager.collections.get(0, "bag", 0, owner=None).instance_id
    assert held_id == helper_id, (
        f"Helper's spawn (instance_id={helper_id}) should be in slot 0; " f"got instance_id={held_id} (pre-existing was {preexisting_id})."
    )

    held_instance = env.item_manager.live_items[held_id]
    freshness_idx = env.vfs_registry.item_profile_map["apple"]["freshness"]
    held_freshness = env.vfs_registry.item_vfs[held_instance.vfs_index, freshness_idx].item()
    assert held_freshness == 42.0, (
        f"Held apple's freshness should be the helper's custom value 42.0, got {held_freshness}. "
        "This indicates the pre-existing co-located apple was picked up instead."
    )


def test_exposed_item_variable_publishes_through_the_item_arena():
    """Config-in/behaviour-out for the item-arena `variable_element` scope: `durability` is
    declared exposed on the `medkit` profile, so a world-resident medkit's row carries its
    normalized value and toggles absent when the item leaves the world.

    `items_smoke`'s `L0_smoke` level auto-spawns one medkit (and three apples) at reset
    (`levels/L0_smoke/items.yaml`), so the medkit `durability` row is already
    present before any test-driven spawn: the present-row count increases by exactly one
    after a spawn, and the newly-present row carries the spawned item's own value. A lifted
    (held) exclusive item keeps its row: the item batch is every live item of the world,
    ground and held.
    """
    universe = UniverseCompiler().compile(Path("configs/test/items_smoke"), use_cache=False)
    env = create_world_environment(universe, level="L0_smoke", worlds=("item-world",), device="cpu")
    start_manual_episode(env)
    layout = env.token_spec.compact_layout().get_type("variable_element")
    assert layout is not None and layout.capacity > 0
    v0 = layout.dynamic_features.index("value_0")
    item_slots = _item_slots(env)

    def rows():
        obs = env._get_observations()
        return obs[0, layout.start : layout.start + layout.capacity * layout.compact_row_width].view(
            layout.capacity, layout.compact_row_width
        )[item_slots]

    def present_count(r: torch.Tensor) -> int:
        return int((r[:, 0] == 1.0).sum().item())

    before = rows()
    baseline = present_count(before)
    # Pins the profile-match fix (token_publishers.py `ItemArenaVariableElementPublisher`):
    # `L0_smoke` auto-spawns 3 apples (`apple` profile) + 1 medkit (`medkit` profile) at
    # reset. Without the occupant-profile check, ANY live item in a compiled item-token
    # slot would satisfy this `medkit.durability` declaration — including the 3 apples,
    # whose `apple.freshness` shares column 0 with `medkit.durability` in items_smoke —
    # making baseline 4, not 1. Asserting the exact value (not just the later relative
    # deltas) is what actually exercises the profile check: reverting it leaves every
    # relative assertion below unchanged but flips this one from 1 to 4.
    assert baseline == 1

    # World-resident spawn (no pickup): proves presence toggling, per-instance value, and
    # normalization for the item-arena scope on its own terms.
    agent_pos = tuple(env.positions[0].tolist())
    spawned = env.item_manager.spawn_item(0, item_type="medkit", position=agent_pos, current_tick=0, initial_state={"durability": 50.0})
    assert spawned is not None
    after_spawn = rows()
    after_spawn_present = after_spawn[:, 0] == 1.0
    assert present_count(after_spawn) == baseline + 1
    newly_present = after_spawn_present & ~(before[:, 0] == 1.0)
    assert newly_present.sum().item() == 1
    assert after_spawn[newly_present][0, v0].item() == pytest.approx(0.5)  # minmax 0..100

    # Lifting the same instance (GET's exclusive-pickup semantics) moves it to held state;
    # the item and its VFS state still exist, so its durability row stays present.
    assert env.item_manager.collections.add(0, "bag", spawned, slot=None, owner=None)
    assert env.item_manager.attach_item(spawned.instance_id, index=0, is_item=False)
    assert not env.item_manager.is_placed(spawned) and env.item_manager.collections.contains(0, "bag", spawned, owner=None)
    after_lift = rows()
    assert present_count(after_lift) == baseline + 1
    assert after_lift[newly_present][0, v0].item() == pytest.approx(0.5)


@pytest.mark.parametrize("cached", [False, True])
def test_qualified_item_policy_and_observation_cold_cache_two_resets(tmp_path, cached):
    """Controlled live spawns qualify roles, not initial appearance cache fidelity.

    The initial appearance declaration is explicitly removed. Items are per world (S1):
    the items spawned into world 0 publish in world 0 only.
    """
    import shutil

    import yaml

    from townlet.environment.observation_encoder import build_token_observation_encoder
    from townlet.universe.compiled import CompiledUniverse

    pack = tmp_path / "items"
    shutil.copytree("configs/test/items_smoke", pack)
    (pack / "levels/L0_smoke/items.yaml").unlink()
    path = pack / "groups.yaml"
    declarations = yaml.safe_load(path.read_text())
    apple_group = next(g for g in declarations["groups"]["groups"] if g["name"] == "apple")
    freshness = next(m for m in apple_group["members"] if m["id"] == "freshness")
    freshness["readable_by"] = ["engine"]
    path.write_text(yaml.safe_dump(declarations, sort_keys=False))
    training_path = pack / "levels/L0_smoke/run.yaml"
    training = yaml.safe_load(training_path.read_text())
    training["run"]["identity"]["worlds"] = 2
    training_path.write_text(yaml.safe_dump(training))
    universe = UniverseCompiler().compile(pack, use_cache=False)
    if cached:
        artifact = tmp_path / "items.msgpack"
        universe.save_to_cache(artifact)
        universe = CompiledUniverse.load_from_cache(artifact)
    assert universe.get_level("L0_smoke").items_appearance is None
    parent = build_compiled_parent(universe, ("item-world", "empty-world"), level_name="L0_smoke")
    env = parent.env
    layout = env.token_spec.compact_layout().get_type("variable_element")
    value_lane = layout.dynamic_features.index("value_0")
    item_slots = _item_slots(env)

    def observations():
        obs = env._get_observations()
        return obs[:, layout.start : layout.start + layout.capacity * layout.compact_row_width].reshape(
            2, layout.capacity, layout.compact_row_width
        )[:, item_slots]

    def advance_with_item_event(event):
        execute = env._action_executor.interact

        def execute_and_publish(actions, **kwargs):
            interactions = execute(actions, **kwargs)
            event()
            return interactions

        with patch.object(env._action_executor, "interact", execute_and_publish):
            step_named_actions(parent, ("WAIT", "WAIT"))

    for episode in range(2):
        parent.enter(batch=episode)
        assert not observations()[:, :, 0].any()
        spawned = []

        def spawn():
            spawned.append(env.item_manager.spawn_item(0, "apple", (0, 0), current_tick=env.global_tick, initial_state={"freshness": 42.0}))
            spawned.append(
                env.item_manager.spawn_item(0, "medkit", (1, 1), current_tick=env.global_tick, initial_state={"durability": 30.0})
            )

        advance_with_item_event(spawn)
        apple, medkit = spawned
        assert apple is not None and medkit is not None
        with pytest.raises(PermissionError, match="apple.*freshness"):
            env.vfs_registry.read_item("apple", "freshness", apple.vfs_index, reader="agent")
        assert env.vfs_registry.read_item("medkit", "durability", medkit.vfs_index, reader="agent") == 30.0
        variable = env.vfs_registry.item_profiles["medkit"].variables[0]
        variable.readable_by = ("engine",)
        variable.exposed_to = ()
        # Reconstruct from the same immutable policy authority after source DTO mutation.
        env._observation_encoder = build_token_observation_encoder(env)
        rows = observations()
        present = rows[0, :, 0].bool()
        assert int(present.sum()) == 1
        assert torch.allclose(rows[0, present, value_lane], torch.full((1,), 0.3))
        assert not rows[1, :, 0].any()  # world 1 has no items of its own
        advance_with_item_event(lambda: env.item_manager.despawn_item(medkit.instance_id, current_tick=env.global_tick))
        assert not observations()[:, :, 0].any()
        parent.complete()
