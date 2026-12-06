"""PW13 item placement follows authored world identity through the real ENV reset."""

from pathlib import Path

import torch

from tests.test_townlet.helpers.manual_episode import start_manual_episode
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.universe.compiler import UniverseCompiler


def test_item_positions_and_future_draws_follow_world_identity() -> None:
    level = "L0_demo"
    universe = UniverseCompiler().compile(Path("configs/reference/model_pack"), primary_level=level, use_cache=False)
    roster = WorldRosterDeclaration(("peer", "target", "other"))

    def capture(ids: tuple[str, ...], seed: int, ambient: int):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(ambient)
            env = VectorizedHamletEnv.from_universe(
                universe, level_name=level, num_agents=len(ids), device="cpu", world_roster=roster, training_seed=seed, lane_world_ids=ids
            )
            start_manual_episode(env)
            manager = env.item_manager
            assert manager is not None
            result = {}
            for row, world_id in enumerate(ids):
                base = row * manager.items_per_world
                items = manager.items_in_world(row)
                assert sum(item.item_type == "apple" for item in items) == 2
                assert all(manager.live_items[item.instance_id] is item for item in items)
                slots = {item.vfs_index - base for item in items}
                free = {index - base for index in manager.worlds[row].free_rows}
                assert slots.isdisjoint(free) and slots | free == set(range(manager.items_per_world))
                positions = tuple((item.item_type, item.position, item.vfs_index - base) for item in items)
                draws = torch.randint(1000000, (8,), generator=manager.world_rngs[row]).tolist()
                result[world_id] = positions, draws
            return result

    first = capture(roster.world_ids, 17, 21)
    reordered = capture(("other", "peer", "target"), 17, 21)
    assert first == reordered
    assert first == capture(roster.world_ids, 17, 57)
    assert first["target"] != first["peer"]
    changed = capture(roster.world_ids, 31, 21)
    assert changed["target"][0] != first["target"][0]
    assert changed["target"][1] != first["target"][1]
