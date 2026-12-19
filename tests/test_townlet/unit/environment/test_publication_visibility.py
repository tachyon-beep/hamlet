"""Visibility belongs to one publication, even when its input tensors are reused."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import copy_config_pack
from tests.test_townlet.helpers.manual_episode import start_manual_episode
from tests.test_townlet.utils.builders import make_vectorized_env_from_pack
from townlet.environment import token_publishers as publishers
from townlet.environment.observation_encoder import TokenObservationEncoder
from townlet.environment.token_publishers import ItemSlotBatch, TokenPublishContext
from townlet.environment.vectorized_env import VectorizedHamletEnv


def _mixed_pack(tmp_path: Path) -> Path:
    """Expose station yield alongside the medkit's durability."""
    pack = copy_config_pack(Path("configs/test/items_smoke"), tmp_path)
    variables = pack / "groups.yaml"
    data = yaml.safe_load(variables.read_text())
    source = yaml.safe_load(Path("configs/test/affordance_yield/groups.yaml").read_text())
    station = next(g for g in data["groups"]["groups"] if g["name"] == "energy_station")
    declaration = next(m for g in source["groups"]["groups"] for m in g["members"] if m["id"] == "yield_amount")
    declaration["initial_value"] = 0.5
    station["members"].append(declaration)
    variables.write_text(yaml.safe_dump(data, sort_keys=False))
    return pack


@pytest.fixture
def env(tmp_path: Path) -> VectorizedHamletEnv:
    env = make_vectorized_env_from_pack(_mixed_pack(tmp_path), level_name="L0_smoke", num_agents=2)
    start_manual_episode(env)
    return env


def _encode_separately(env: VectorizedHamletEnv, ctx: TokenPublishContext) -> torch.Tensor:
    """Give each token type a separate publication, so no companion can reuse its owner's mask."""
    parts = []
    for schema in env.token_spec.types:
        if schema.capacity:
            spec = replace(env.token_spec, types=(schema,))
            group = env._observation_encoder._publishers[schema.type_name]
            encoder = TokenObservationEncoder(spec, group, env.device)
            parts.append(encoder.encode(env.num_agents, ctx))
    return torch.cat(parts, dim=1)


@pytest.mark.parametrize("vision", [None, 0.2], ids=["global", "partial"])
def test_each_mask_is_computed_once_and_refreshed_on_republication(env: VectorizedHamletEnv, vision: float | None) -> None:
    # One sparse column. Only world 0 carries the otherwise distant medkit.
    items = [env.item_manager.spawn_item(w, "medkit", (4, 4), current_tick=0) for w in range(2)]
    slot = items[0].vfs_index
    assert slot > 0 and items[1].vfs_index == env.items_per_world + slot
    batch = ItemSlotBatch(
        group_indices=None,
        slot_indices=torch.tensor([slot]),
        active=torch.tensor([[True], [True]]),
        positions=torch.tensor([[[4, 4]], [[4, 4]]]),
        vfs_rows=torch.tensor([[item.vfs_index] for item in items]),
        carried=torch.tensor([[True], [False]]),
        owner_slot=torch.tensor([[1], [-1]]),
    )
    ctx = replace(
        env._build_token_publish_context(),
        positions=torch.tensor([[4, 0], [1, 1]]),
        vision_range=vision,
        item_slots=batch,
    )
    with (
        patch.object(publishers, "item_slot_visibility", wraps=publishers.item_slot_visibility) as item,
        patch.object(publishers, "affordance_slot_visibility", wraps=publishers.affordance_slot_visibility) as station,
    ):
        expected = _encode_separately(env, ctx)
        assert (item.call_count, station.call_count) == (2, 2)  # Owner-only and state-only publications.
        item.reset_mock()
        station.reset_mock()
        first = env._observation_encoder.encode(2, ctx)
        assert torch.equal(first.view(torch.int32), expected.view(torch.int32))
        assert (item.call_count, station.call_count) == (1, 1)

        # New observation, same context. The station goes away, the carrier drops
        # its item and the other world loses its item altogether.
        ctx.affordance_deployed.zero_()
        batch.carried.zero_()
        batch.owner_slot.fill_(-1)
        batch.active[1, 0] = False
        second = env._observation_encoder.encode(2, ctx)
        assert (item.call_count, station.call_count) == (2, 2)

    assert not torch.equal(first, second)
    assert torch.equal(second.view(torch.int32), _encode_separately(env, ctx).view(torch.int32))
    rows = {
        env.token_spec.get_type(name).slot_bindings[index].filler_ref: (first[:, start:end], second[:, start:end])
        for name, index, start, end in env.token_spec.row_layout()
        if name == "variable_element"
    }
    durability, after_drop = rows[f"medkit.durability[{slot}]"]
    yield_amount, undeployed = rows["yield_amount[0]"]
    assert durability[:, 1].tolist() == [1.0, 1.0 if vision is None else 0.0]
    assert yield_amount[:, 1].tolist() == [0.5 if vision is None else 0.0, 0.5]
    assert after_drop[:, 1].tolist() == [1.0 if vision is None else 0.0, 0.0]
    assert not undeployed.any()


@pytest.mark.parametrize("empty", [False, True], ids=["missing", "empty"])
def test_no_live_columns_skip_item_visibility_for_both_publishers(env: VectorizedHamletEnv, empty: bool) -> None:
    batch = None
    if empty:
        batch = ItemSlotBatch(
            group_indices=None,
            slot_indices=torch.empty(0, dtype=torch.long),
            active=torch.empty((2, 0), dtype=torch.bool),
            positions=torch.empty((2, 0, 2), dtype=torch.long),
            vfs_rows=torch.empty((2, 0), dtype=torch.long),
            carried=torch.empty((2, 0), dtype=torch.bool),
            owner_slot=torch.empty((2, 0), dtype=torch.long),
        )
    ctx = replace(env._build_token_publish_context(), item_slots=batch, vision_range=0.2)
    with patch.object(publishers, "item_slot_visibility", wraps=publishers.item_slot_visibility) as item:
        observation = env._observation_encoder.encode(2, ctx)
        assert item.call_count == 0
    assert torch.equal(observation, _encode_separately(env, ctx))
