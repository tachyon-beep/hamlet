"""Item member binding must agree with what a single frame can convey to the encoder."""

from __future__ import annotations

import shutil

import pytest
import torch
import yaml

from tests.test_townlet.helpers.execution_limits import STARTING_LIMITS
from tests.test_townlet.helpers.manual_episode import create_world_environment, start_manual_episode
from tests.test_townlet.unit.universe.test_aliased_item_types import DRAIN_HEALTH, LEVEL, _compile, _item_type, _pack
from townlet.agent.networks import TokenSetEncoder
from townlet.universe.behavior_check import check
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.dto.token_spec import PAYLOAD_SCHEMAS
from townlet.universe.errors import CompilationError

MLP = {"mode": "interaction_mlp", "hidden_width": 8}
LINEAR = {"mode": "linear"}
MEAN = {"type": "mean"}
ATTENTION = {"type": "attention", "num_heads": 1}


def _brain(pack, join, row, pool):
    path = pack / "brain.yaml"
    doc = yaml.safe_load(path.read_text())
    doc["brain"]["encoder"].update(item_join=join, row_encoder=row, aggregator=pool, slot_identity="none")
    path.write_text(yaml.safe_dump(doc, sort_keys=False))


def _same_members(tmp_path, memory, observed, roles):
    return _pack(
        tmp_path,
        memory,
        _item_type("alpha"),
        _item_type("beta", use=DRAIN_HEALTH),
        exposed={"alpha": 100.0, "beta": 100.0},
        traits={"power": ["alpha:charge", "beta:charge"]},
        observed=observed,
        group_traits=roles,
    )


def _swaps(universe, level_name, high):
    env = create_world_environment(universe, level=level_name, worlds=("trial",), device="cpu")
    start_manual_episode(env)
    items = sorted(env.item_manager.items_in_world(0), key=lambda item: item.vfs_index)
    frames = []
    for values in ((0.25, 0.75), (0.75, 0.25)):
        for item, value in zip(items, values, strict=True):
            env.vfs_registry.write_item(item.item_type, "charge", high * value, item.vfs_index, writer="engine")
        frames.append(env._get_observations().clone())
    return torch.cat(frames)


@pytest.mark.parametrize("join", ["coordinates", "members"])
@pytest.mark.parametrize("disclosure", ["visible", "hidden"])
def test_effect_join_survives_the_item_encoder_only_when_authorised(tmp_path, join, disclosure):
    pack = shutil.copytree("configs/test/item_profile_rows", tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    _brain(pack, join, LINEAR, MEAN)
    marker = dict(
        id="repair",
        scope="item",
        duration=4,
        observable=True,
        subject_disclosure=disclosure,
        reapply_policy="renew",
        on_spawn=[],
        on_tick=[],
        on_interrupt=[],
        on_despawn=[],
    )
    effects = dict(
        version="1.0",
        traits={},
        effect_definitions=[marker],
        max_active_effects={"global": 0, "agent": 0, "affordance": 0, "item": 1},
        execution_limits=STARTING_LIMITS,
    )
    (pack / "effects.yaml").write_text(yaml.safe_dump({"effects": effects}))
    universe = CompiledUniverse.from_dict(_compile(pack).to_dict())
    level = universe.get_level("L0_items")
    encoder = TokenSetEncoder(level.token_spec, level.brain.encoder)
    with torch.no_grad():
        for parameter in encoder.parameters():
            parameter.zero_()
        # Read only the effect join. Changing charge, wear or location cannot explain a difference here.
        encoder.encoders["effect"].weight[0, PAYLOAD_SCHEMAS["effect"].index("owner_slot")] = 1
        for worlds in (("first", "second"), ("second", "first")):
            env = create_world_environment(universe, level="L0_items", worlds=worlds, device="cpu")
            start_manual_episode(env)
            for lane, name in enumerate(worlds):
                items = env.item_manager.items_in_world(lane)
                for index, item in enumerate(items):
                    env.vfs_registry.write_item(item.item_type, "charge", (index + 1) / 4, item.vfs_index, writer="engine")
                owner = items[int(name == "second")]
                env.effect_manager.spawn_effect(
                    "repair", owner.vfs_index, 1.0, 0, world=lane, vfs_registry=env.vfs_registry, item_manager=env.item_manager
                )
            values = encoder(env._get_observations())[:, 0]
            assert (values > 0).tolist() == [name == "second" and disclosure == "visible" for name in worlds]


@pytest.mark.parametrize("memory", ["none", "none_recurrent"])
@pytest.mark.parametrize("row,pool", [(MLP, MEAN), (LINEAR, ATTENTION)])
@pytest.mark.parametrize("observed", [("alpha", "beta"), ("alpha",)])
def test_member_swaps_can_use_the_owners_role_without_memory(tmp_path, memory, row, pool, observed):
    pack = _same_members(tmp_path, memory, observed, {"storage": ["alpha"]})
    _brain(pack, "members", row, pool)
    universe = _compile(pack)
    loaded = CompiledUniverse.from_dict(universe.to_dict())
    level = loaded.get_level(LEVEL)
    assert level.binding_degradations == universe.get_level(LEVEL).binding_degradations == ()
    findings = check(loaded, level_name=LEVEL, ticks=1, seed=0)
    assert findings.history_only_twins == findings.aliased_item_types == ()

    # The same charge descriptor on both groups. Only the item's role can single out alpha.
    obs = _swaps(loaded, LEVEL, 100)
    encoder = TokenSetEncoder(level.token_spec, level.brain.encoder)
    with torch.no_grad():
        for parameter in encoder.parameters():
            parameter.zero_()
        item, member = encoder.encoders["item"], encoder.encoders["variable_element"]
        storage = encoder.trait_embeddings["item"]["trait_storage"]
        if row == MLP:
            member[0].bias[0] = 1
            storage[0] = 1
            item[0].bias[0] = -1
            item[2].weight[0, 0] = 1
        else:
            member.bias[0] = 1
            storage[1] = 1
            encoder.q_proj.bias[0] = 1
            encoder.k_proj.weight[0, 1] = 1
            encoder.v_proj.weight[0, 0] = encoder.out_proj.weight[0, 0] = 1
        before, after = encoder(obs)[:, 0]
        assert after > before


@pytest.mark.parametrize("join,row", [("coordinates", MLP), ("members", LINEAR)])
def test_parent_roles_cannot_separate_members_without_a_binding_join(tmp_path, join, row):
    pack = _same_members(tmp_path, "none", ("alpha", "beta"), {"storage": ["alpha"]})
    _brain(pack, join, row, MEAN)
    with pytest.raises(CompilationError, match="TOKEN-IDENTITY.*alpha:charge.*beta:charge"):
        _compile(pack)


@pytest.mark.parametrize("memory", ["none", "none_recurrent"])
def test_an_owner_role_does_not_separate_two_of_its_own_members(tmp_path, memory):
    pack = _same_members(tmp_path, memory, ("alpha", "beta"), {"storage": ["alpha"]})
    _brain(pack, "members", MLP, MEAN)
    path = pack / "groups.yaml"
    doc = yaml.safe_load(path.read_text())
    members = next(g["members"] for g in doc["groups"]["groups"] if g["name"] == "alpha")
    members.append(dict(members[-1], id="reserve"))
    doc["groups"]["member_traits"]["power"].append("alpha:reserve")
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    if memory == "none":
        with pytest.raises(CompilationError, match="TOKEN-IDENTITY.*alpha:charge.*alpha:reserve"):
            _compile(pack)
        return
    level = _compile(pack).get_level(LEVEL)
    assert [(d.kind, d.members) for d in level.binding_degradations] == [("history_only", ("alpha:charge", "alpha:reserve"))]


@pytest.mark.parametrize("observed,roles", [((), {}), (("alpha", "beta"), {"same": ["alpha", "beta"]})])
def test_equal_or_absent_owner_roles_preserve_member_twins_and_aliases(tmp_path, observed, roles):
    pack = _same_members(tmp_path, "none_recurrent", observed, roles)
    _brain(pack, "members", MLP, MEAN)
    findings = check(_compile(pack), level_name=LEVEL, ticks=1, seed=0)
    assert any(t.members == ("alpha:charge", "beta:charge") for t in findings.history_only_twins)
    assert [pair.types for pair in findings.aliased_item_types] == [("alpha", "beta")]


@pytest.mark.parametrize("join", ["coordinates", "members"])
def test_member_near_twins_use_the_same_rule_as_exact_twins(tmp_path, join):
    pack = _same_members(tmp_path, "none", ("alpha", "beta"), {"storage": ["alpha"]})
    _brain(pack, join, MLP, MEAN)
    path = pack / "groups.yaml"
    doc = yaml.safe_load(path.read_text())
    members = next(g["members"] for g in doc["groups"]["groups"] if g["name"] == "alpha")
    members[-1]["initial_value"] = 97.5
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    findings = check(_compile(pack), level_name=LEVEL, ticks=1, seed=0)
    pairs = [pair.members for pair in findings.near_twins]
    assert (("alpha:charge", "beta:charge") in pairs) == (join == "coordinates")


@pytest.mark.parametrize("join", ["coordinates", "members"])
def test_linear_mean_reports_weighted_members_without_promising_position_binding(tmp_path, join):
    pack = shutil.copytree("configs/test/item_profile_rows", tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    _brain(pack, join, LINEAR, MEAN)
    universe = _compile(pack)
    loaded = CompiledUniverse.from_dict(universe.to_dict())
    level = loaded.get_level("L0_items")
    obs = _swaps(loaded, "L0_items", 1)
    encoder = TokenSetEncoder(level.token_spec, level.brain.encoder)
    with torch.no_grad():
        for parameter in encoder.parameters():
            parameter.zero_()
        encoder.encoders["variable_element"].weight[0, PAYLOAD_SCHEMAS["variable_element"].index("owner_slot")] = 1
        expected = [0.875 / 8, 0.625 / 8] if join == "members" else [0.5 / 8, 0.5 / 8]
        torch.testing.assert_close(encoder(obs)[:, 0], torch.tensor(expected))
        # Positions enter additively, even though the member values can interact with owner_slot.
        encoder.encoders["item"].weight[0, PAYLOAD_SCHEMAS["item"].index("position_0")] = 1
        relocated = obs.clone()
        item = level.token_spec.compact_layout().get_type("item")
        rows = relocated[:, item.start : item.end].view(2, 2, item.compact_row_width)
        positions = rows[:, :, item.dynamic_features.index("position_0")]
        assert (positions[:, 0] != positions[:, 1]).all()
        positions.copy_(positions.flip(1))
        torch.testing.assert_close(encoder(obs), encoder(relocated))
    stamps = {d.token_type: d.line for d in level.binding_degradations if d.kind == "sums_only"}
    assert {"item", "variable_element"} <= stamps.keys()
    assert level.binding_degradations == universe.get_level("L0_items").binding_degradations
    findings = check(loaded, level_name="L0_items", ticks=1, seed=0)
    assert findings.sums_only is not None
    for message in (findings.sums_only.text, stamps["item"], stamps["variable_element"]):
        assert ("item_join: members" in message) == (join == "members")
    if join == "members":
        assert "position" in findings.sums_only.text
        assert "cannot tell which variable_element" not in stamps["variable_element"]


def test_a_member_join_with_nothing_exposed_keeps_the_unqualified_sum_warning(tmp_path):
    pack = _pack(tmp_path, "none", _item_type("alpha"), _item_type("beta"), exposed={}, traits={})
    _brain(pack, "members", LINEAR, MEAN)
    universe = _compile(pack)
    findings = check(universe, level_name=LEVEL, ticks=1, seed=0)
    assert findings.sums_only is not None
    assert "item_join: members" not in findings.sums_only.text
    assert all("item_join: members" not in d.line for d in universe.get_level(LEVEL).binding_degradations)
