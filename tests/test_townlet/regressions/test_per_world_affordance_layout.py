"""S1 layout identity and row-wise spatial consumers."""

from pathlib import Path

import torch

from tests.test_townlet.helpers.manual_episode import create_world_environment, start_manual_episode, start_vector_action_episode
from townlet.universe.compiler import UniverseCompiler
from townlet.vfs.random_draws import VFSWorldContext

LEVEL = "L0_test"
WORLDS = ("north", "east", "south")


def test_fixed_map_first_spawn_and_action_mask():
    level = "L0_smoke"
    universe = UniverseCompiler().compile(Path("configs/test/items_smoke"), primary_level=level, use_cache=False)
    # Use the authored seed (42) and the world IDs from the fixed-placement parity probe.
    worlds = ("w0", "w1", "w2", "w3")
    pair, _ = start_vector_action_episode(universe, level=level, worlds=worlds[:2])
    assert pair.positions.tolist() == [[4, 4], [3, 0]]
    # This is the mask for choosing the first action, before any world has stepped.
    legal_actions = [{name for name, action_id in pair.action_ids.items() if row[action_id]} for row in pair.get_action_masks().tolist()]
    assert legal_actions == [{"UP", "LEFT", "WAIT"}, {"DOWN", "LEFT", "RIGHT", "WAIT"}]

    batch, _ = start_vector_action_episode(universe, level=level, worlds=worlds)
    assert torch.equal(pair.positions, batch.positions[:2])


def test_random_layout_is_local_to_each_world(compile_universe, test_config_pack_path):
    universe = compile_universe(test_config_pack_path)

    def reset(worlds):
        env = create_world_environment(universe, level=LEVEL, worlds=worlds, device="cpu")
        start_manual_episode(env)
        return env

    batch = reset(WORLDS)
    assert not torch.equal(batch.affordance_positions[0], batch.affordance_positions[1])
    solo = reset(("east",))
    reordered = reset(tuple(reversed(WORLDS)))
    assert torch.equal(solo.affordance_positions[0], batch.affordance_positions[1])
    assert torch.equal(solo.positions[0], batch.positions[1])
    assert torch.equal(reordered.affordance_positions.flip(0), batch.affordance_positions)
    assert torch.equal(reordered.positions.flip(0), batch.positions)


def test_seed_world_and_episode_reproduce_layout_after_stepping(compile_universe, test_config_pack_path):
    universe = compile_universe(test_config_pack_path)
    live = create_world_environment(universe, level=LEVEL, worlds=WORLDS, device="cpu")
    _, step = start_manual_episode(live)
    step(torch.full((len(WORLDS),), live.action_ids["WAIT"], dtype=torch.long))
    assert live.global_tick == 1

    fresh = create_world_environment(universe, level=LEVEL, worlds=("south",), device="cpu")
    seed = universe.get_level(LEVEL).run.identity.seed
    torch.rand(17)
    for seq in (live.accepted_episode_seqs["south"], live.accepted_episode_seqs["south"] + 1):
        context = VFSWorldContext(training_seed=seed, world_ids=("south",), world_episode_seqs=(seq,))
        fresh._place_episode_layout(context)
        matches_live = torch.equal(fresh.affordance_positions[0], live.affordance_positions[2])
        assert matches_live == (seq == live.accepted_episode_seqs["south"])
