"""Observed item identity follows the live group through visibility, pooling and transfer."""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet._fixtures.brain_configs import flat_brain
from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from tests.test_townlet.helpers.group_declarations import agent_members, group, simple_behavior
from tests.test_townlet.helpers.manual_episode import create_world_environment, start_manual_episode
from tests.test_townlet.regressions.fixtures.replay_config import with_sequences
from townlet.agent.networks import QNetwork, TokenSetEncoder
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.dto.token_spec import identity_table_keys
from townlet.universe.errors import CompilationError

LEVEL = "L0_items"
DEVICES = ("cpu", pytest.param("cuda", marks=[pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]))


def selector_pack(root: Path, *, observed=("battery", "pearl"), slot="learned", traits=None, linear=False, recurrent=False, flat=False):
    pack = shutil.copytree("configs/test/item_profile_rows", root, ignore=shutil.ignore_patterns(".compiled"))
    path = pack / "groups.yaml"
    document = yaml.safe_load(path.read_text())
    groups = document["groups"]
    groups["groups"].extend(group(name, "item", [], capacity=4) for name in ("pearl", "stone", "twig"))
    names = []
    for g in groups["groups"]:
        if g["kind"] == "item":
            names.append(g["name"])
            g["identity"] = "observed" if g["name"] in observed else "interchangeable"
    agent_members(document).append(dict(type="collection", id="bag", capacity=2, holds=names))
    groups["traits"] = {} if traits is None else traits
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    path = pack / "items.yaml"
    items = yaml.safe_load(path.read_text())
    items["items"].update(max_items_in_world=6, arena_capacity=8, projection="bag", actions=[])
    # Behavior order deliberately differs from group order.
    items["items"]["item_types"] = [simple_behavior(name) for name in reversed(names)]
    path.write_text(yaml.safe_dump(items, sort_keys=False))
    path = pack / "brain.yaml"
    brain = yaml.safe_load(path.read_text())["brain"]
    brain["encoder"]["slot_identity"] = slot
    if linear:
        brain["encoder"]["row_encoder"] = {"mode": "linear"}
    if flat:
        brain = flat_brain(hidden=[8], activation="relu", dropout=0.0, layer_norm=False).model_dump(mode="json")
    if recurrent:
        brain["memory"] = dict(type="lstm", hidden_size=8, num_layers=1, dropout=0.0)
        level = pack / "levels" / LEVEL
        docs = read_level_documents(level)
        with_sequences(
            docs["learner"], length=2, sequence_mode="adaptive_prefix", retention_mode="transition_tail", objective="anchor_transition"
        )
        write_level_documents(level, docs)
    path.write_text(yaml.safe_dump({"brain": brain}, sort_keys=False))
    return pack


def compile_selector(root, **options):
    return UniverseCompiler().compile(selector_pack(root, **options), use_cache=False)


def _rows(spec, obs):
    layout = spec.compact_layout().get_type("item")
    return obs[:, layout.start : layout.end].view(obs.shape[0], layout.capacity, layout.compact_row_width)


@pytest.mark.parametrize("linear", [True, False])
def test_twin_check_includes_interchangeable_entry(tmp_path, linear):
    with pytest.raises(CompilationError, match="TOKEN-IDENTITY") as exc:
        compile_selector(tmp_path / "missing", observed=("battery",), slot="none", linear=linear)
    assert "battery" in str(exc.value) and "interchangeable" in str(exc.value) and "groups.yaml" in str(exc.value)
    level = compile_selector(tmp_path / "ok", observed=("battery",), slot="none", linear=linear, traits={"charged": ["battery"]}).get_level(
        LEVEL
    )
    assert level.token_spec.traits["item"].rows == ((0,), ())
    assert any(d.token_type == "item" and d.kind == "sums_only" for d in level.binding_degradations) == linear


def test_identity_requires_traits_to_separate_all_published_entries(tmp_path):
    with pytest.raises(CompilationError, match="TOKEN-IDENTITY"):
        compile_selector(tmp_path / "bad", slot="none", traits={"bright": ["battery", "pearl"]})
    level = compile_selector(tmp_path / "lstm", slot="none", recurrent=True).get_level(LEVEL)
    assert any(d.token_type == "item" and d.kind == "history_only" for d in level.binding_degradations)
    level = compile_selector(tmp_path / "linear", linear=True).get_level(LEVEL)
    assert any(d.token_type == "item" and d.kind == "sums_only" for d in level.binding_degradations)


def test_mixed_catalog_keys_and_cache_are_independent_of_slot_count(tmp_path):
    universe = compile_selector(tmp_path / "pack")
    stored = universe.to_dict()
    loaded = CompiledUniverse.from_dict(stored)
    level = loaded.get_level(LEVEL)
    assert level.group_table.catalog("item") == ("battery", "pearl", "*")
    assert level.token_spec.get_type("item").capacity == 8
    assert [(key.kind, key.name) for key in identity_table_keys(level.token_spec)["item"]] == [
        ("group", "battery"),
        ("group", "pearl"),
        ("group", "*"),
    ]
    assert any(k.owner_kind == "group" and k.owner == "battery" for k in level.identity_keys["variable_element"])
    assert all(k.kind == "group" for k in level.identity_keys["affordance"])
    stored["all_levels"][LEVEL]["group_table"]["groups"][1]["capacity"] += 1
    with pytest.raises(ValueError, match="group_table"):
        CompiledUniverse.from_dict(stored)


@pytest.mark.parametrize("device", DEVICES)
def test_held_and_hidden_selectors_follow_instance_in_sparse_worlds(tmp_path, device):
    universe = compile_selector(tmp_path / "pack")
    env = create_world_environment(universe, level=LEVEL, worlds=("one", "two", "three"), device=device)
    start_manual_episode(env)
    manager = env.item_manager
    env.positions.zero_()  # Held positions are the owners' positions.
    instances = [manager.spawn_item(i, name, (2, 2), 0) for i, name in enumerate(("pearl", "stone", "twig"))]
    assert all(item is not None for item in instances)
    spec = env.token_spec
    slot = instances[0].vfs_index
    lane = spec.compact_layout().get_type("item").dynamic_features.index("context_index")
    for held in (False, True):
        if held:
            for i, instance in enumerate(instances):
                assert manager.collections.add(i, "bag", instance, slot=None, owner=None)
                assert manager.attach_item(instance.instance_id, index=i, is_item=False) is instance
        ctx = replace(env._build_token_publish_context(), positions=torch.zeros_like(env.positions), vision_range=None)
        rows = _rows(spec, env._observation_encoder.encode(3, ctx))
        assert rows[:, slot, lane].tolist() == [1, 2, 2]
        assert torch.equal(rows[1, slot], rows[2, slot])
        assert not rows[:, slot + 1 :].any()
        masked = _rows(spec, env._observation_encoder.encode(3, replace(ctx, vision_range=0.0)))
        assert masked[:, slot, lane].tolist() == ([1, 2, 2] if held else [0, 0, 0])
        if not held:
            assert not masked[:, slot].any()
    manager.despawn_item(instances[0].instance_id, 0)
    other = manager.spawn_item(0, "twig", (2, 2), 0)
    assert other is not None and other.vfs_index == slot
    assert _rows(spec, env._get_observations())[0, slot, lane] == 2


def test_no_observed_group_means_no_selector_or_new_draws(tmp_path):
    anonymous = compile_selector(tmp_path / "anonymous", observed=()).get_level(LEVEL)
    mixed = compile_selector(tmp_path / "mixed").get_level(LEVEL)
    assert anonymous.token_type_schema_hash == mixed.token_type_schema_hash
    assert mixed.token_spec.total_dims == anonymous.token_spec.total_dims + 8
    assert "item" not in identity_table_keys(anonymous.token_spec)
    assert anonymous.layout_hash != mixed.layout_hash
    torch.manual_seed(703)
    old = TokenSetEncoder(anonymous.token_spec, anonymous.brain.encoder)
    expected = torch.get_rng_state()
    torch.manual_seed(703)
    encoder = TokenSetEncoder(mixed.token_spec, mixed.brain.encoder)
    assert torch.equal(torch.get_rng_state(), expected)
    for name, value in old.state_dict().items():
        assert torch.equal(value, encoder.state_dict()[name])
    assert encoder.slot_embeddings["item"].shape[0] == 3
    obs = torch.zeros((2, mixed.token_spec.total_dims))
    rows = _rows(mixed.token_spec, obs)
    rows[:, :2, 0] = 1
    rows[:, 0, 1] = 0.99
    rows[:, 1, 1] = -0.99
    rows[0, 1, -1] = rows[1, 0, -1] = 1
    pooled = encoder.pooled_embedding(obs)
    torch.testing.assert_close(pooled[0], pooled[1], rtol=0, atol=0)
    with torch.no_grad():
        encoder.slot_embeddings["item"].normal_()
    pooled = encoder.pooled_embedding(obs)
    assert not torch.allclose(pooled[0], pooled[1])
    permuted = obs.clone()
    _rows(mixed.token_spec, permuted).copy_(rows.flip(1))
    torch.testing.assert_close(encoder.pooled_embedding(permuted), pooled)


def test_flat_replaces_ordinal_with_presence_masked_one_hot(tmp_path):
    level = compile_selector(tmp_path / "pack", flat=True).get_level(LEVEL)
    spec = level.token_spec
    network = QNetwork(level.brain, obs_dim=spec.total_dims, action_dim=3, token_spec=spec)
    obs = torch.zeros(2, spec.total_dims)
    rows = _rows(spec, obs)
    rows[:, 0, 0] = 1
    rows[0, 0, -1] = 2
    rows[:, 1, -1] = 1
    captured = []
    layer = next(layer for layer in network.modules() if isinstance(layer, torch.nn.Linear))
    handle = layer.register_forward_pre_hook(lambda _, inputs: captured.append(inputs[0].detach()))
    try:
        network(obs)
    finally:
        handle.remove()
    assert captured[0].shape[1] == spec.total_dims + 2 * 8
    layout = spec.compact_layout().get_type("item")
    width = layout.compact_row_width + 2
    features = captured[0][:, layout.start : layout.start + 8 * width].view(2, 8, width)
    assert features[:, 0, -3:].tolist() == [[0, 0, 1], [1, 0, 0]]
    assert not features[:, 1:, -3:].any()
    rows[0, 0, -1] = 1.5
    with pytest.raises(ValueError, match="integral"):
        network(obs)
