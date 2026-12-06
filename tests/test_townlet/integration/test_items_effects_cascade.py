"""An apple pickup triggers an effect and a downstream meter cascade in its world."""

import shutil

import pytest
import torch
import yaml

from tests.test_townlet.helpers.manual_episode import start_vector_action_episode, walk_to_positions
from townlet.universe.compiler import UniverseCompiler


@pytest.fixture(scope="module")
def universe(tmp_path_factory):
    pack = tmp_path_factory.mktemp("pickup-cascade") / "items"
    shutil.copytree("configs/test/items_smoke", pack, ignore=shutil.ignore_patterns(".compiled"))
    items = pack / "items.yaml"
    data = yaml.safe_load(items.read_text())
    apple = next(item for item in data["items"]["item_types"] if item["id"] == "apple")
    apple["interactions"]["on_pickup"] = [{"spawn_effect": "pickup_fatigue", "target": "self", "intensity": 1.0}]
    items.write_text(yaml.safe_dump(data))

    effects = pack / "effects.yaml"
    data = yaml.safe_load(effects.read_text())["effects"]
    data["effect_definitions"].append(
        dict(
            id="pickup_fatigue",
            scope="item",
            duration=5,
            reapply_policy="renew",
            observable=True,
            on_spawn=[],
            on_tick=[{"modify": "bar.energy", "value": "0.2"}],
            on_despawn=[],
            on_interrupt=[],
        )
    )
    effects.write_text(yaml.safe_dump({"effects": data}))

    environment = pack / "environment.yaml"
    data = yaml.safe_load(environment.read_text())
    data["environment"]["cascade_graph"] = [dict(source="energy", target="health", description="Low energy drains health")]
    environment.write_text(yaml.safe_dump(data))

    bars = pack / "levels/L0_smoke/bars.yaml"
    data = yaml.safe_load(bars.read_text())
    data["bars"]["cascades"] = [dict(source="energy", target="health", threshold=0.5, strength=0.1)]
    bars.write_text(yaml.safe_dump(data))
    return UniverseCompiler().compile(pack, primary_level="L0_smoke", use_cache=False)


def _pickup(universe):
    env, step = start_vector_action_episode(universe, level="L0_smoke", worlds=("picker", "control"))
    apple = next(item for item in env.item_manager.items_in_world(0) if item.item_type == "apple")
    targets = env.positions.clone()
    targets[0] = torch.tensor(apple.position)
    walk_to_positions(env, step, targets)
    health = env.meter_name_to_index["health"]
    before = env.meters[:, health].clone()
    step(torch.tensor([env.action_ids["GET"], env.action_ids["WAIT"]]))
    return env, step, apple, before


def test_item_pickup_spawns_effect(universe):
    env, _, apple, _ = _pickup(universe)
    assert apple.instance_id in env.item_manager.worlds[0].held
    assert [effect.effect_id for effect in env.effect_manager.effects_in_world(0)] == ["pickup_fatigue"]
    assert not env.effect_manager.effects_in_world(1)


def test_effect_modifies_bars_triggers_cascade(universe):
    env, step, _, before = _pickup(universe)
    step(torch.full((2,), env.action_ids["WAIT"]))
    energy = env.meters[:, env.meter_name_to_index["energy"]]
    health = env.meters[:, env.meter_name_to_index["health"]]
    assert energy[0] < 0.5 < energy[1]
    assert health[0] < before[0] and health[1] == before[1]


def test_full_chain_item_to_cascade(universe):
    env, step, apple, _ = _pickup(universe)
    assert apple.instance_id in env.item_manager.worlds[0].held
    health_idx = env.meter_name_to_index["health"]
    step(torch.full((2,), env.action_ids["WAIT"]))
    before = env.meters[:, health_idx].clone()
    result = step(torch.full((2,), env.action_ids["WAIT"]))
    assert result.observations.shape == (2, env.token_spec.total_dims)
    assert torch.isfinite(result.observations).all()
    assert env.meters[0, health_idx] < before[0]
    assert env.meters[1, health_idx] == before[1]


def test_pickup_cascade_publishes_each_worlds_current_health(universe):
    env, step, _, before = _pickup(universe)
    schema = env.token_spec.get_type("meter")
    layout = env.token_spec.compact_layout().get_type("meter")
    slot = next(binding.slot_index for binding in schema.slot_bindings if binding.filler_ref == "health")
    health_column = env.meter_name_to_index["health"]
    last = before
    for _ in range(2):
        result = step(torch.full((2,), env.action_ids["WAIT"]))
        current = env.meters[:, health_column].clone()
        assert current[0] < last[0] and current[1] == before[1]
        rows = result.observations[:, layout.start : layout.end].reshape(2, layout.capacity, layout.compact_row_width)
        # The pack declares minmax health on [0, 1], so its published value equals raw health.
        assert rows[:, slot, 0].tolist() == [1.0, 1.0]
        torch.testing.assert_close(rows[:, slot, layout.dynamic_features.index("value_0")], current, rtol=0, atol=0)
        last = current
