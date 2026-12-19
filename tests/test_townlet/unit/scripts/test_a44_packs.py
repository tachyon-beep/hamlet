"""The #135 and A44 experiments author migrated packs and preserve caller-owned files."""

from __future__ import annotations

import pytest
import yaml

from scripts.item_identity_135.packlib import LEVEL, compile_pack, make_pack, token_set


def test_shared_fixture_owns_one_equal_roster_per_item_group(tmp_path):
    pack = make_pack("two", packs_dir=tmp_path, rule_grouping="per_type", expose="shared", encoder=token_set("learned"), health_initial=1.0)
    items = yaml.safe_load((pack / "items.yaml").read_text())["items"]
    assert "max_items_per_agent" not in items
    assert all("item_profile" not in item for item in items["item_types"])
    groups = yaml.safe_load((pack / "groups.yaml").read_text())["groups"]["groups"]
    members = {g["name"]: g["members"] for g in groups}
    assert members["alpha"] == members["beta"]
    assert [m["id"] for m in members["alpha"]] == ["condition", "charge"]
    assert all("scope" not in member and "item_profile" not in member for roster in members.values() for member in roster)
    bag = next(m for m in members["agent"] if m["id"] == "bag")
    assert bag == {"id": "bag", "type": "collection", "holds": ["alpha", "beta"], "capacity": 3}
    level = compile_pack(pack).get_level(LEVEL)
    assert level.brain.encoder.item_join == "coordinates"
    assert level.token_spec.get_type("item").capacity == 13


def test_no_bag_pack_has_no_collection_and_capacity_matches_world(tmp_path):
    pack = make_pack("one", packs_dir=tmp_path, rule_grouping="per_type", types=("alpha",), world_cap=8, agent_cap=0)
    groups = yaml.safe_load((pack / "groups.yaml").read_text())["groups"]["groups"]
    assert not any(m["type"] == "collection" for g in groups for m in g["members"])
    assert [g["capacity"] for g in groups if g["kind"] == "item"] == [8]
    assert compile_pack(pack).get_level(LEVEL).token_spec.get_type("item").capacity == 8


def test_pack_builder_never_removes_caller_files(tmp_path):
    occupied = tmp_path / "probe"
    occupied.mkdir()
    marker = occupied / "keep"
    marker.write_text("mine")
    with pytest.raises(FileExistsError):
        make_pack("probe", packs_dir=tmp_path, rule_grouping="per_type")
    assert marker.read_text() == "mine"


def test_census_reads_the_declared_item_groups_and_their_exposed_members(tmp_path):
    from scripts.a44_encoder_join.pack_census import declared

    pack = make_pack("input", packs_dir=tmp_path, rule_grouping="per_type", expose="one", agent_cap=2, identity="observed")
    facts = declared(pack)
    assert facts["item_groups"] == [("alpha", 12, "observed", ("condition", "charge")), ("beta", 12, "observed", ("condition",))]
    assert facts["exposed_item_members"] == ["alpha.charge"]


@pytest.mark.parametrize("slots", [0, 1, 3, 4])
def test_ablation_packs_preserve_action_order_and_distinct_usage_effects(tmp_path, slots):
    from scripts.item_identity_135.packlib import ALPHA_USE, BETA_USE

    pack = make_pack("controls", packs_dir=tmp_path, rule_grouping="per_type", agent_cap=slots)
    items = yaml.safe_load((pack / "items.yaml").read_text())["items"]
    assert items["arena_capacity"] == 10 + slots
    assert items["projection"] == ("bag" if slots else None)
    expected_names = ["GET"] if slots else []
    for slot in range(slots):
        expected_names.extend((f"USE_SLOT_{slot}", f"DROP_SLOT_{slot}"))
    assert [entry["name"] for entry in items["actions"]] == expected_names
    for item, effects in zip(items["item_types"], [ALPHA_USE, BETA_USE], strict=True):
        assert {"exclusive", "interactions"}.isdisjoint(item)
        assert item["programs"] == {
            "take": [{"insert": "item", "into": "bag", "slot": None}, {"attach": "item", "to": "target"}] if slots else [],
            "use": effects,
            "release": [{"discard": "item", "from": "bag"}, {"place": "item", "position": "target"}] if slots else [],
        }
    assert compile_pack(pack).get_level(LEVEL).token_spec.get_type("item").capacity == 10 + slots


def test_probe_use_moves_only_the_intended_meter_and_release_restores_position(tmp_path):
    from scripts.item_identity_135.packlib import START, act, start

    meters = {}
    for name in ("alpha", "beta"):
        pack = make_pack(name, packs_dir=tmp_path, rule_grouping="per_type", appearance=[(name, START)], health_initial=1.0)
        env, _, step = start(compile_pack(pack))
        get = env.action_ids["GET"]
        use = env.action_ids["USE_SLOT_0"]
        drop = env.action_ids["DROP_SLOT_0"]
        assert env.get_action_masks()[0, get]
        act(env, step, "GET")
        held = env.get_action_masks()[0]
        assert held[use] and held[drop] and not held[get]
        act(env, step, "USE_SLOT_0")
        meters[name] = {key: env.vfs_registry.get(key, reader="engine").item() for key in ("energy", "health")}
        act(env, step, "DROP_SLOT_0")
        released = env.get_action_masks()[0]
        assert released[get] and not released[use] and not released[drop]
    assert meters["alpha"]["energy"] - meters["beta"]["energy"] == pytest.approx(0.3)
    assert meters["alpha"]["health"] - meters["beta"]["health"] == pytest.approx(0.4)
