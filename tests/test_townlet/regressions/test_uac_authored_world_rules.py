"""Authored UAC contracts exercised through the CPU environment's issued physical session."""

import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from math import sqrt
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import set_meter_tick_rates, terminal_pay_terms
from tests.test_townlet.helpers.group_declarations import group
from tests.test_townlet.helpers.manual_episode import (
    start_manual_episode,
    start_vector_action_episode,
    walk_to_affordances,
    walk_to_positions,
)
from tests.test_townlet.helpers.meter_variables import edit_meter_variable
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler

LEVEL = "L0_smoke"
WORLDS = ("actor", "control")


@pytest.fixture
def pack(tmp_path: Path) -> Path:
    return Path(shutil.copytree("configs/test/items_smoke", tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled")))


@contextmanager
def edit(path: Path) -> Iterator[dict[str, Any]]:
    document = yaml.safe_load(path.read_text())
    yield document
    path.write_text(yaml.safe_dump(document, sort_keys=False))


def episode(pack: Path, *, cached: bool = False):
    universe = UniverseCompiler().compile(pack, use_cache=False)
    if cached:
        artifact = pack.parent / "uac-universe.msgpack"
        universe.save_to_cache(artifact)
        universe = CompiledUniverse.load_from_cache(artifact)
    return start_vector_action_episode(universe, level=LEVEL, worlds=WORLDS)


def action_pair(env, actor: str, control: str) -> torch.Tensor:
    return torch.tensor([env.action_ids[actor], env.action_ids[control]], dtype=torch.long)


@pytest.mark.parametrize("cached", [False, True], ids=["direct", "artifact"])
def test_dropping_an_item_executes_its_hook_once_in_the_owning_world(pack: Path, cached: bool) -> None:
    with edit(pack / "items.yaml") as catalog:
        apple = next(item for item in catalog["items"]["item_types"] if item["id"] == "apple")
        apple["programs"]["take"] += [{"modify": "money", "value": "money + 2.0"}]
        apple["programs"]["release"] += [{"modify": "money", "value": "money + 3.0"}]
    with edit(pack / "levels" / LEVEL / "items.yaml") as appearance:
        appearance["items_appearance"]["items"] = [
            {
                "item_type": "apple",
                "spawn_count": 1,
                "placement": {"mode": "fixed", "fixed_positions": [[1, 1]]},
                "max_total": None,
                "when": None,
                "schedule": None,
            }
        ]

    env, step = episode(pack, cached=cached)
    targets = torch.tensor([[1, 1], [1, 1]])
    walk_to_positions(env, step, targets)
    apple = env.item_manager.items_in_world(0)[0]
    money = env.vfs_registry.agent_state_columns["money"]
    before = env.vfs_registry.agent_state()[:, money].clone()
    step(action_pair(env, "GET", "WAIT"))
    assert env.item_manager.collections.get(0, "bag", 0, owner=None) is apple
    assert (env.vfs_registry.agent_state()[:, money] - before).tolist() == [2.0, 0.0]
    step(action_pair(env, "DROP_SLOT_0", "WAIT"))
    assert env.item_manager.collections.get(0, "bag", 0, owner=None) is None
    assert apple in env.item_manager.items_at(0, targets[0])
    step(action_pair(env, "WAIT", "WAIT"))
    assert (env.vfs_registry.agent_state()[:, money] - before).tolist() == [5.0, 0.0]


@pytest.mark.parametrize("base", [0.25, 0.0])
@pytest.mark.parametrize("formula", ["{base!r} * health", "{base!r}"], ids=["product", "constant"])
def test_authored_reward_base_survives_a_live_wait(pack: Path, base: float, formula: str) -> None:
    with edit(pack / "levels" / LEVEL / "drive.yaml") as doc:
        drive = doc["drive"]
        drive["shaping"] = []
        drive["extrinsic"] = [
            {
                "weight": "1.0",
                "eligibility": "continuing",
                "id": "alive",
                "kind": "step",
                "when": "true",
                "value": formula.format(base=base),
            }
        ]
        drive["extrinsic"] += terminal_pay_terms(pack / "levels" / LEVEL)
    env, step = episode(pack)
    result = step(action_pair(env, "WAIT", "WAIT"))
    assert not result.dones.any()
    assert env.vfs_registry.agent_state()[:, env.vfs_registry.agent_state_columns["health"]].tolist() == [1.0, 1.0]
    assert result.info["reward_components"]["extrinsic"].tolist() == [base, base]
    assert result.rewards.tolist() == [base, base]


@pytest.mark.parametrize("natural", [0.0, 0.125])
def test_authored_recovery_changes_meter_and_published_value(pack: Path, natural: float) -> None:
    set_meter_tick_rates(pack / "levels" / LEVEL, "health", passive=0.0, natural=natural)
    edit_meter_variable(pack, "health", initial_value=0.5)

    env, step = episode(pack)
    result = step(action_pair(env, "WAIT", "WAIT"))
    assert not result.dones.any()
    expected = [0.5 + natural] * len(WORLDS)
    schema = env.token_spec.get_type("variable_element")
    layout = env.token_spec.compact_layout().get_type("variable_element")
    slot = next(binding.slot_index for binding in schema.slot_bindings if binding.filler_ref == "health")
    rows = result.observations[:, layout.start : layout.end].reshape(len(WORLDS), layout.capacity, layout.compact_row_width)
    actual_meter = env.vfs_registry.agent_state()[:, env.vfs_registry.agent_state_columns["health"]].tolist()
    actual_token = rows[:, slot, layout.dynamic_features.index("value_0")].tolist()
    assert (actual_meter, actual_token) == (expected, expected)


@pytest.mark.parametrize("ceiling", [1.0, 100.0])
def test_reward_ranges_read_the_same_fraction_of_a_minmax_meter(pack: Path, ceiling: float) -> None:
    edit_meter_variable(
        pack,
        "money",
        bounds=[0.0, ceiling],
        initial_value=0.125 * ceiling,
        normalization={"kind": "minmax", "clip": True, "min": 0.0, "max": ceiling},
    )
    with edit(pack / "levels" / LEVEL / "drive.yaml") as doc:
        drive = doc["drive"]
        drive["shaping"] = []
        drive["extrinsic"] = [
            {
                "weight": "1.0",
                "eligibility": "continuing",
                "id": "alive",
                "kind": "step",
                "when": "true",
                "value": "1.0 * where(fraction(money) >= 0.25, 1.0, 0.5)",
            }
        ]
        drive["extrinsic"] += terminal_pay_terms(pack / "levels" / LEVEL)
    env, step = episode(pack)
    reading = step(action_pair(env, "WAIT", "WAIT"))
    assert (env.vfs_registry.agent_state()[:, env.vfs_registry.agent_state_columns["money"]] / ceiling).tolist() == [0.125, 0.125]
    assert reading.info["reward_components"]["extrinsic"].tolist() == [0.5, 0.5]


@pytest.mark.parametrize("peer_action", ["WAIT", "INTERACT"])
def test_completion_bonus_is_paid_on_the_completed_step_only(pack: Path, peer_action: str) -> None:
    with edit(pack / "levels" / LEVEL / "drive.yaml") as doc:
        doc["drive"]["shaping"] = [
            {
                "weight": "1.0",
                "eligibility": "continuing",
                "id": "charged",
                "kind": "step",
                "when": 'completed("energy_station")',
                "value": "0.5",
            }
        ]
    env, step = episode(pack)
    walk_to_affordances(env, step, ("energy_station", "energy_station"))
    completed = step(action_pair(env, "INTERACT", "WAIT"))
    assert completed.info["successful_interactions"] == {0: "energy_station"}
    assert completed.info["reward_components"]["shaping"].tolist() == [0.5, 0.0]
    idle = step(action_pair(env, "WAIT", peer_action))
    peer_completed = peer_action == "INTERACT"
    assert idle.info["successful_interactions"] == ({1: "energy_station"} if peer_completed else {})
    assert idle.info["reward_components"]["shaping"].tolist() == [0.0, 0.5 if peer_completed else 0.0]


@pytest.mark.parametrize("second_cell", [[1, 2], [1, 1]], ids=["distinct", "overlap"])
@pytest.mark.parametrize("reverse_order", [False, True])
def test_reported_interaction_accounts_for_the_money_received(pack: Path, second_cell: list[int], reverse_order: bool) -> None:
    payouts = {"energy_station": 2.0, "second_station": 4.0}
    with edit(pack / "groups.yaml") as doc:
        doc["groups"]["groups"].append(group("second_station", "affordance", []))
    with edit(pack / "levels" / LEVEL / "level.yaml") as doc:
        doc["level"]["enabled_affordances"] = list(payouts)
    with edit(pack / "levels" / LEVEL / "arena.yaml") as doc:
        doc["arena"]["placement"]["affordances"]["second_station"] = {"type": "fixed", "at": second_cell}
    with edit(pack / "levels" / LEVEL / "affordances.yaml") as doc:
        stations = doc["affordances"]["affordances"]
        second = deepcopy(stations[0])
        second["name"] = "second_station"
        stations.append(second)
        if reverse_order:
            stations.reverse()
        for station in stations:
            amount = payouts[station["name"]]
            station["interactions"]["on_start"] = [{"modify": "money", "value": f"money + {amount}"}]

    env, step = episode(pack)
    walk_to_affordances(env, step, ("energy_station", "energy_station"))
    money = env.vfs_registry.agent_state_columns["money"]
    before = env.vfs_registry.agent_state()[:, money].clone()
    reading = step(action_pair(env, "INTERACT", "WAIT"))
    event = reading.info["successful_interactions"]
    first = "second_station" if reverse_order and second_cell == [1, 1] else "energy_station"
    assert event == {0: first}
    assert (env.vfs_registry.agent_state()[:, money] - before).tolist() == [payouts[event[0]], 0.0]


@pytest.mark.parametrize("opens", [0, 2])
def test_item_appears_when_its_first_time_window_opens(pack: Path, opens: int) -> None:
    with edit(pack / "levels" / LEVEL / "items.yaml") as doc:
        doc["items_appearance"]["items"] = [
            {
                "item_type": "apple",
                "spawn_count": 1,
                "placement": {"mode": "fixed", "fixed_positions": [[1, 1]]},
                "max_total": None,
                "when": None,
                "schedule": {"type": "time_window", "start_tick": opens, "end_tick": 4},
            }
        ]
    env, step = episode(pack)
    for tick in range(4):
        assert env.global_tick == tick
        counts = [len(env.item_manager.items_in_world(world)) for world in range(len(WORLDS))]
        expected = int(tick >= opens)
        assert counts == [expected, expected], (tick, counts)
        step(action_pair(env, "WAIT", "WAIT"))


def test_deferred_window_preserves_each_rules_initial_count(pack: Path) -> None:
    with edit(pack / "levels" / LEVEL / "items.yaml") as doc:
        # One rule per item type: a second rule for the same type is refused at compile.
        doc["items_appearance"]["items"] = [
            {
                "item_type": item_type,
                "spawn_count": len(cells),
                "placement": {"mode": "fixed", "fixed_positions": cells},
                "max_total": None,
                "when": None,
                "schedule": {"type": "time_window", "start_tick": opens, "end_tick": opens},
            }
            for item_type, opens, cells in [("apple", 1, [[0, 0], [0, 1]]), ("medkit", 2, [[1, 1]])]
        ]
    env, step = episode(pack)
    for expected in [[(0, 0), (0, 1)], [(0, 0), (0, 1), (1, 1)]]:
        step(action_pair(env, "WAIT", "WAIT"))
        for world in range(len(WORLDS)):
            assert sorted(tuple(item.position) for item in env.item_manager.items_in_world(world)) == expected


@pytest.mark.parametrize("initial_requests", [1, 2])
def test_refused_initial_spawn_leaves_budget_for_a_later_apple(pack: Path, initial_requests: int) -> None:
    with edit(pack / "groups.yaml") as doc:
        for row in doc["groups"]["groups"]:
            if row["kind"] == "item":
                row["capacity"] = 4
    with edit(pack / "items.yaml") as catalog:
        catalog["items"]["max_items_in_world"] = 1
        apple = next(item for item in catalog["items"]["item_types"] if item["id"] == "apple")
        apple["duration"] = 2
    with edit(pack / "levels" / LEVEL / "items.yaml") as doc:
        doc["items_appearance"]["items"] = [
            {
                "item_type": "apple",
                "spawn_count": initial_requests,
                "max_total": 2,
                "placement": {"mode": "fixed", "fixed_positions": [[1, 1], [1, 2]]},
                "when": None,
                "schedule": {"type": "periodic", "period": 1},
            }
        ]
    env, step = episode(pack)
    (first,) = env.item_manager.items_in_world(0)
    seen = {first.instance_id}
    for _ in range(8):
        step(action_pair(env, "WAIT", "WAIT"))
        items = env.item_manager.items_in_world(0)
        assert len(items) <= 1
        seen.update(item.instance_id for item in items)
    assert len(seen) == 2


@pytest.mark.parametrize("boundary", ["clamp", "wrap"])
def test_published_edge_action_matches_grid_boundary(pack: Path, boundary: str) -> None:
    with edit(pack / "levels" / LEVEL / "arena.yaml") as doc:
        for axis in doc["arena"]["axes"]:
            axis["boundary"] = boundary
    env, step = episode(pack)
    targets = env.positions.clone()
    targets[0, 0] = 0
    walk_to_positions(env, step, targets)
    left = next(action.id for action in env.action_space.actions if action.type == "movement" and tuple(action.delta) == (-1, 0))
    assert env.get_action_masks()[0, left].item() == (boundary == "wrap")
    if boundary == "wrap":
        step(torch.tensor([left, env.action_ids["WAIT"]]))
        assert env.positions[0, 0].item() == 4
        assert torch.equal(env.positions[1], targets[1])


@pytest.mark.parametrize(("metric", "distance"), [("euclidean", sqrt(2)), ("manhattan", 2)])
def test_approach_reward_uses_the_authored_distance_metric(pack: Path, metric: str, distance: float) -> None:
    with edit(pack / "stratum.yaml") as doc:
        doc["stratum"]["substrate"]["grid"]["distance_metric"] = metric
    with edit(pack / "levels" / LEVEL / "drive.yaml") as doc:
        doc["drive"]["shaping"] = [
            {
                "weight": "1.0",
                "eligibility": "continuing",
                "id": "approach",
                "kind": "step",
                "when": "true",
                "value": 'clamp(1.0 * (1.0 - distance_to_affordance("energy_station") / 4.0), 0.0, 1.0)',
            }
        ]
    env, step = episode(pack)
    walk_to_positions(env, step, torch.tensor([[2, 2], [1, 1]]))
    reading = step(action_pair(env, "WAIT", "WAIT"))
    assert env.substrate.is_on_position(env.positions, env.affordance_layout["energy_station"]).tolist() == [False, True]
    assert reading.info["reward_components"]["shaping"].tolist() == pytest.approx([1.0 - distance / 4.0, 1.0])


def test_reordering_lanes_preserves_random_item_placement_by_world_id(pack: Path) -> None:
    universe = UniverseCompiler().compile(pack, use_cache=False)

    def reset_positions(lanes: tuple[str, ...], *, ambient_seed: int, training_seed: int):
        roster = WorldRosterDeclaration(tuple(sorted(lanes)))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(ambient_seed)
            env = VectorizedHamletEnv.from_universe(
                universe,
                num_agents=len(lanes),
                level_name=LEVEL,
                device="cpu",
                world_roster=roster,
                lane_world_ids=lanes,
                training_seed=training_seed,
            )
            start_manual_episode(env, training_seed=training_seed)
            return {
                world: sorted((item.item_type, tuple(item.position)) for item in env.item_manager.items_in_world(lane))
                for lane, world in enumerate(lanes)
            }

    initial = reset_positions(WORLDS, ambient_seed=42, training_seed=42)
    assert all(len(items) == 4 for items in initial.values())
    assert reset_positions(WORLDS, ambient_seed=42, training_seed=42) == initial
    assert reset_positions(tuple(reversed(WORLDS)), ambient_seed=42, training_seed=42) == initial
    assert reset_positions(WORLDS, ambient_seed=23, training_seed=42) == initial
    expanded = reset_positions(("spectator", *reversed(WORLDS)), ambient_seed=23, training_seed=42)
    assert {world: expanded[world] for world in WORLDS} == initial
    assert reset_positions(WORLDS, ambient_seed=42, training_seed=43) != initial


@pytest.mark.parametrize("cached", [False, True], ids=["direct", "artifact"])
def test_compiled_scripted_normal_and_poisson_rules_spawn_in_every_world(pack: Path, cached: bool) -> None:
    """#93/#94 through compile, the artifact and the environment: a scripted rule fires its
    later ticks, a normal rule spawns its level-start batch and keeps respawning, and a
    poisson rule on a grid placement does too."""
    with edit(pack / "items.yaml") as catalog:
        for item in catalog["items"]["item_types"]:
            item["cooldown"] = None
            item["duration"] = {"apple": None, "medkit": 3, "coin": 2}[item["id"]]
    # Odd cells: off the coin rule's spacing-2 lattice, so a coin never occupies a script cell.
    script = [{"tick": 0, "position": [1, 1]}, {"tick": 5, "position": [1, 3]}, {"tick": 10, "position": [3, 1]}]
    with edit(pack / "levels" / LEVEL / "items.yaml") as doc:
        doc["items_appearance"]["items"] = [
            {
                "item_type": "apple",
                "spawn_count": 0,
                "placement": {"mode": "scripted", "script": script},
                "max_total": None,
                "when": None,
                "schedule": None,
            },
            {
                "item_type": "medkit",
                "spawn_count": 1,
                "placement": {"mode": "random"},
                "max_total": None,
                "when": None,
                "schedule": {"type": "normal", "mean": 5.0, "std_dev": 1.0},
            },
            {
                "item_type": "coin",
                "spawn_count": 1,
                "placement": {"mode": "grid", "grid_spacing": 2},
                "max_total": None,
                "when": None,
                "schedule": {"type": "poisson", "rate": 2.0},
            },
        ]
    env, step = episode(pack, cached=cached)

    def counts() -> list[dict[str, int]]:
        return [dict(env.item_manager.worlds[world].rule_spawn_counts) for world in range(len(WORLDS))]

    history = [counts()]
    for _ in range(30):
        step(action_pair(env, "WAIT", "WAIT"))
        history.append(counts())
    assert env.global_tick == 30
    for world in range(len(WORLDS)):
        assert [history[tick][world]["rule_0_apple"] for tick in (0, 4, 5, 9, 10, 30)] == [1, 1, 2, 2, 3, 3]
        assert history[0][world]["rule_1_medkit"] == 1 and history[0][world]["rule_2_coin"] == 1
        # medkit cycles in 4..13 ticks (3 of life, then round(N(5, 1)) >= 1); coin in a few.
        assert history[-1][world]["rule_1_medkit"] >= 1 + 30 // 13, history[-1]
        assert history[-1][world]["rule_2_coin"] >= 5, history[-1]
