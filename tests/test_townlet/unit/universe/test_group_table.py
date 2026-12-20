"""The group table: one record per instanced thing of a level, derived from today's declarations.

The table is the one place the token derivations and the environment read how many agents a
world holds, how many rows the item arena has, which affordance slots exist, and which roster of
member variables an item group's instances carry. These tests pin what it holds for today's
packs, what it refuses, and that its readers agree with it.
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from tests.test_townlet.helpers.config_builder import copy_config_pack
from tests.test_townlet.helpers.group_declarations import group, group_document
from tests.test_townlet.helpers.group_tables import bare_table
from tests.test_townlet.helpers.manual_episode import create_world_environment
from tests.test_townlet.unit.universe.test_aliased_item_types import DRAIN_HEALTH, LEVEL, _compile, _item_type, _pack
from townlet.config.affordances_config import AffordanceParamConfig, AffordancesConfig
from townlet.config.groups_config import GroupsConfig
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.dto.group_table import Group, GroupRoster, GroupTable, derive_group_table
from townlet.universe.dto.token_spec import (
    affordance_slot_bindings,
    canonical_token_bindings,
    exposed_variable_declarations,
    group_affordances,
    variable_element_bindings,
)
from townlet.universe.errors import CompilationError
from townlet.vfs.collections import CollectionSpec
from townlet.vfs.schema import VariableScope

ITEMS_SMOKE = Path("configs/test/items_smoke")
AGENT = Group(name="agent", kind="agent", capacity=1, roster=None, identity="observed", members=())


def _affordances(*names: str) -> AffordancesConfig:
    return AffordancesConfig(
        version="1.0",
        traits={},
        affordances=[
            AffordanceParamConfig(
                name=name, interactions={}, interaction_type="instant", duration_ticks=None, available_when="true", requires="true"
            )
            for name in names
        ],
    )


def _summary(table: GroupTable) -> dict[str, Any]:
    return {
        "groups": [(group.name, group.kind, group.capacity, group.roster) for group in table.groups],
        "rosters": [(roster.name, [member.name for member in roster.members]) for roster in table.rosters],
        "arena_rows": table.arena_rows,
    }


class TestDerivation:
    def test_a_level_without_items_has_the_agent_and_one_group_per_affordance(self):
        declarations = GroupsConfig.model_validate(
            group_document([group("agent", "agent", []), group("SLEEP", "affordance", []), group("EAT", "affordance", [])])["groups"]
        )
        table = derive_group_table(
            declarations=declarations, affordances=_affordances("EAT", "SLEEP"), items_catalog=None, compiled_vfs_profiles=None
        )

        assert _summary(table) == {
            "groups": [("agent", "agent", 1, None), ("EAT", "affordance", 1, None), ("SLEEP", "affordance", 1, None)],
            "rosters": [],
            "arena_rows": 0,
        }
        assert table.agent == AGENT
        assert table.collections == () and table.projection is None
        assert (table.rows("agent"), table.rows("item"), table.rows("affordance")) == (1, 0, 2)

    def test_item_limits_and_pooled_binding_are_independent_of_behavior_order(self, tmp_path):
        pack = _pack(
            tmp_path,
            "flat",
            _item_type("alpha"),
            _item_type("beta", use=DRAIN_HEALTH),
            exposed={"alpha": 50.0, "beta": 100.0},
            traits={},
            observed=("beta",),
        )
        path = pack / "groups.yaml"
        doc = yaml.safe_load(path.read_text())
        entries = doc["groups"]["groups"]
        entries.reverse()
        next(g for g in entries if g["name"] == "alpha")["capacity"] = 2
        path.write_text(yaml.safe_dump(doc, sort_keys=False))
        universe = _compile(pack)
        table = universe.group_table(LEVEL)
        assert table.arena_rows == 13
        assert table.projection == "bag"
        assert table.collections == (CollectionSpec("agent", "agent", "bag", 3, ("alpha", "beta")),)
        assert table.catalog("item") == ("beta", "*")
        assert [(g.name, g.roster, g.capacity, g.binding, g.token_types) for g in table.of_kind("item")] == [
            ("beta", "beta", 13, "arena_row", ("item",)),
            ("alpha", "alpha", 2, "arena_row", ("item",)),
        ]
        assert table.agent.token_types == ("self", "agent")
        assert table.group("item", "beta").members == ("condition", "charge")
        assert [roster.name for roster in table.rosters] == ["beta", "alpha"]
        assert [d.id for d in exposed_variable_declarations(table, ())] == ["beta.charge", "alpha.charge"]
        expected = [f"{name}.charge[{slot}]" for name in ("beta", "alpha") for slot in range(13)]
        assert [b.filler_ref for b in variable_element_bindings(table, ())] == expected
        assert [
            b.filler_ref
            for b in universe.get_level(LEVEL).token_spec.get_type("variable_element").slot_bindings
            if b.scope is VariableScope.ITEM
        ] == expected

    def test_arena_size_is_independent_of_the_number_of_collection_owners(self):
        # The compiler refuses multi-agent packs until A45. Exercise the table directly.
        u = _compile(ITEMS_SMOKE)
        declarations = u.groups.model_copy(
            update={"groups": tuple(g.model_copy(update={"capacity": 4}) if g.kind == "agent" else g for g in u.groups.groups)}
        )
        table = derive_group_table(
            declarations=declarations,
            affordances=u.get_level(LEVEL).affordances,
            items_catalog=u.items_catalog,
            compiled_vfs_profiles=u.compiled_vfs_profiles,
        )
        assert table.agent.capacity == 4
        assert table.arena_rows == u.items_catalog.arena_capacity == 13

    def test_extra_collections_survive_round_trip_without_adding_item_rows_or_actions(self, tmp_path):
        pack = copy_config_pack(ITEMS_SMOKE, tmp_path)
        path = pack / "groups.yaml"
        doc = yaml.safe_load(path.read_text())
        groups = {group["name"]: group for group in doc["groups"]["groups"]}
        for owner, name in (("agent", "watchlist"), ("medkit", "contents"), ("energy_station", "queue")):
            groups[owner]["members"].append({"id": name, "type": "collection", "holds": ["coin"], "capacity": 17})
        path.write_text(yaml.safe_dump(doc, sort_keys=False))
        universe = _compile(pack)
        expected = (
            CollectionSpec("agent", "agent", "bag", 3, ("apple", "medkit", "coin")),
            CollectionSpec("agent", "agent", "watchlist", 17, ("coin",)),
            CollectionSpec("medkit", "item", "contents", 17, ("coin",)),
            CollectionSpec("energy_station", "affordance", "queue", 17, ("coin",)),
        )
        for artifact in (universe, CompiledUniverse.from_dict(universe.to_dict())):
            table = artifact.group_table(LEVEL)
            assert table.collections == expected
            assert table.projection == "bag"
            assert table.arena_rows == 13
            assert "contents" in table.group("item", "medkit").members
            assert "contents" not in {member.name for member in table.roster("medkit").members}
            catalog = artifact.get_level(LEVEL).interactions.items
            assert catalog.collections == table.collections and catalog.projection == table.projection
            assert tuple(action.name for action in catalog.actions) == (
                "GET",
                "USE_SLOT_0",
                "DROP_SLOT_0",
                "USE_SLOT_1",
                "DROP_SLOT_1",
                "USE_SLOT_2",
                "DROP_SLOT_2",
            )

    def test_the_shipped_items_pack(self):
        universe = _compile(ITEMS_SMOKE)
        table = universe.group_table("L0_smoke")

        assert [(group.name, group.kind, group.capacity, group.roster) for group in table.groups] == [
            ("agent", "agent", 1, None),
            ("apple", "item", 13, "apple"),
            ("medkit", "item", 13, "medkit"),
            ("coin", "item", 13, "coin"),
            ("energy_station", "affordance", 1, None),
        ]
        assert [roster.name for roster in table.rosters] == ["apple", "medkit", "coin"]
        assert table.arena_rows == 13
        # The stored token spec was built from the same table: its counts are the table's.
        spec = universe.get_level("L0_smoke").token_spec
        assert spec.census["item"] == table.rows("item") == 13
        assert spec.census["affordance"] == table.rows("affordance") == 1
        assert spec.census["agent"] == 0
        # `max_active_effects.item: 4` on each of the 13 arena rows.
        assert spec.census["effect"] == 4 * table.rows("item")

    def test_returned_members_cannot_modify_the_artifact_or_a_live_environment(self):
        universe = _compile(ITEMS_SMOKE)
        level = "L0_smoke"
        env = create_world_environment(universe, level=level, worlds=("w0",), device="cpu")
        before = universe.to_dict()
        member = universe.group_table(level).roster("medkit").members[0]
        assert member.name == "durability"
        with pytest.raises(dataclasses.FrozenInstanceError):
            member.initial_value = 17.0
        assert member.normalization is not None
        with pytest.raises(ValidationError, match="frozen"):
            member.normalization.max = 17.0
        assert universe.to_dict() == before
        live = env.vfs_registry.item_profiles["medkit"].variables[0]
        assert live.initial_value == 100.0
        assert live.normalization.max == 100.0

    def test_an_artifact_read_back_derives_the_same_table(self):
        universe = _compile(ITEMS_SMOKE)
        restored = CompiledUniverse.from_dict(universe.to_dict())

        assert _summary(restored.group_table("L0_smoke")) == _summary(universe.group_table("L0_smoke"))

    def test_the_table_is_per_world_and_the_batch_of_worlds_does_not_size_it(self):
        universe = _compile(ITEMS_SMOKE)
        arena = universe.group_table("L0_smoke").rows("item")

        for worlds in (("w0",), ("w0", "w1", "w2")):
            env = create_world_environment(universe, level="L0_smoke", worlds=worlds, device="cpu")
            assert env.items_per_world == arena
            # One arena block per world, so a row belongs to exactly one world.
            assert env.vfs_registry.item_vfs.shape[0] == len(worlds) * arena
            assert [env.vfs_registry.item_world(world * arena) for world in range(len(worlds))] == list(range(len(worlds)))
            assert [env.vfs_registry.item_world(world * arena + arena - 1) for world in range(len(worlds))] == list(range(len(worlds)))

    def test_the_item_subsystem_is_built_whenever_the_arena_has_rows(self):
        # No pack compiles to an item program without types, so one is built by hand: the
        # arena's rows alone are then what says the level has items.
        universe = _compile(ITEMS_SMOKE)
        level = universe.get_level("L0_smoke")
        typeless = dataclasses.replace(
            level.interactions.items, item_types=(), max_items_in_world=0, collections=(), projection=None, actions=()
        )
        altered = dataclasses.replace(
            universe,
            _all_levels={
                **universe.all_levels,
                "L0_smoke": dataclasses.replace(level, interactions=dataclasses.replace(level.interactions, items=typeless)),
            },
        )

        env = create_world_environment(altered, level="L0_smoke", worlds=("w0",), device="cpu")

        assert env.items_per_world == altered.group_table("L0_smoke").rows("item") == 13
        assert env.item_manager is not None


class TestDeclarationRefusals:
    @pytest.mark.parametrize(
        "defect,match",
        [
            ("missing_item", "Expected item groups"),
            ("duplicate_item", "Expected item groups"),
            ("missing_profile", "Compiled item rosters"),
            ("missing_affordance", "Affordance group vocabulary"),
            ("duplicate_affordance", "Affordance group vocabulary"),
            ("small_arena", "exceeds arena size"),
            ("collections", "catalog and group collection declarations disagree"),
        ],
    )
    def test_inconsistent_table_inputs(self, defect, match):
        u = _compile(ITEMS_SMOKE)
        aff = u.get_level(LEVEL).affordances
        catalog = u.items_catalog
        profiles = u.compiled_vfs_profiles
        if defect == "missing_item":
            catalog = None
        elif defect == "duplicate_item":
            catalog = catalog.model_copy(update={"item_types": [catalog.item_types[0]] * 3})
        elif defect == "missing_profile":
            profiles = None
        elif defect == "missing_affordance":
            aff = _affordances()
        elif defect == "duplicate_affordance":
            aff = aff.model_copy(update={"affordances": list(aff.affordances) * 2})
        elif defect == "small_arena":
            catalog = catalog.model_copy(update={"arena_capacity": 1, "max_items_in_world": 1})
        elif defect == "collections":
            catalog = catalog.model_copy(update={"collections": ()})
        with pytest.raises(ValueError, match=match):
            derive_group_table(declarations=u.groups, affordances=aff, items_catalog=catalog, compiled_vfs_profiles=profiles)


class TestRefusals:
    """A table that cannot be read consistently is refused where it is built.

    These are reached only by building a table directly: `derive_group_table` refuses the
    declarations that would lead here, in the author's terms.
    """

    def _refused(self, message: str, **fields: Any) -> None:
        table: dict[str, Any] = {"groups": (AGENT,), "rosters": (), "arena_rows": 0, "collections": (), "projection": None}
        table.update(fields)
        with pytest.raises(ValueError, match=re.escape(message)):
            GroupTable(**table)

    def test_a_negative_arena(self):
        self._refused("The group table's arena has -1 rows; an arena has 0 or more", arena_rows=-1)

    def test_two_rosters_of_one_name(self):
        self._refused(
            "The group table holds more than one roster named ['food']; a roster's name is unique",
            rosters=(GroupRoster("food", ()), GroupRoster("food", ())),
        )

    def test_an_unknown_kind(self):
        self._refused(
            "Group 'rock' has kind 'mineral'; a group's kind is one of ('agent', 'item', 'affordance')",
            groups=(AGENT, Group("rock", "mineral", 1, None, "observed", ())),  # type: ignore[arg-type]
        )

    def test_a_group_with_no_instance(self):
        self._refused(
            "The affordance group 'EAT' has capacity 0; a group holds at least one instance",
            groups=(AGENT, Group("EAT", "affordance", 0, None, "observed", ())),
        )

    def test_an_item_group_in_an_empty_arena(self):
        self._refused(
            "The item group 'apple' has no arena row to live in: the arena has 0 rows",
            groups=(AGENT, Group("apple", "item", 1, "food", "observed", ())),
            rosters=(GroupRoster("food", ()),),
        )

    def test_an_item_group_without_a_roster(self):
        self._refused(
            "The item group 'apple' names no roster; its instances need one to store their members",
            groups=(AGENT, Group("apple", "item", 2, None, "observed", ())),
            arena_rows=2,
        )

    def test_an_item_group_whose_roster_the_table_does_not_hold(self):
        self._refused(
            "The item group 'apple' names roster 'food', which the table does not hold (rosters: ['medical'])",
            groups=(AGENT, Group("apple", "item", 2, "food", "observed", ())),
            rosters=(GroupRoster("medical", ()),),
            arena_rows=2,
        )

    def test_a_roster_on_a_group_bound_to_a_static_slot(self):
        self._refused(
            "The affordance group 'EAT' names roster 'food'; only a group whose instances live in the arena carries a roster",
            groups=(AGENT, Group("EAT", "affordance", 1, "food", "observed", ())),
            rosters=(GroupRoster("food", ()),),
        )

    def test_two_groups_of_one_kind_and_name(self):
        self._refused(
            "The group table holds more than one group for ['EAT']. Group names are unique",
            groups=(AGENT, Group("EAT", "affordance", 1, None, "observed", ()), Group("EAT", "affordance", 1, None, "observed", ())),
        )

    def test_no_agent_group_and_two_agent_groups(self):
        self._refused("The group table holds 0 agent groups; a level has exactly one", groups=())
        self._refused(
            "The group table holds 2 agent groups; a level has exactly one",
            groups=(AGENT, Group("wolf", "agent", 1, None, "observed", ())),
        )

    def test_one_name_cannot_identify_two_groups_of_different_kinds(self):
        self._refused(
            "Group names are unique",
            groups=(AGENT, Group("bed", "item", 2, "bed", "observed", ()), Group("bed", "affordance", 1, None, "observed", ())),
            rosters=(GroupRoster("bed", ()),),
            arena_rows=2,
        )

    def test_a_lookup_of_a_missing_group_or_roster_names_it(self):
        table = bare_table(agents=1, arena_rows=0, rosters={}, affordances=("EAT",))
        with pytest.raises(KeyError, match="The group table holds no item group named 'apple'"):
            table.group("item", "apple")
        with pytest.raises(KeyError, match="The group table holds no roster named 'food'"):
            table.roster("food")


class TestRows:
    def test_static_kinds_sum_their_capacities_and_the_arena_kind_is_the_arena(self):
        table = GroupTable(
            groups=(
                Group("agent", "agent", 3, None, "observed", ()),
                Group("apple", "item", 5, "food", "observed", ()),
                Group("pear", "item", 5, "food", "observed", ()),
                Group("EAT", "affordance", 1, None, "observed", ()),
                Group("SLEEP", "affordance", 1, None, "observed", ()),
            ),
            rosters=(GroupRoster("food", ()),),
            arena_rows=5,
            collections=(),
            projection=None,
        )
        assert (table.rows("agent"), table.rows("item"), table.rows("affordance")) == (3, 5, 2)


class TestReaders:
    """What the token derivations do with a table they cannot bind."""

    def test_an_affordance_group_of_two_instances_has_no_slot(self):
        table = GroupTable(
            groups=(AGENT, Group("EAT", "affordance", 2, None, "observed", ())), rosters=(), arena_rows=0, collections=(), projection=None
        )
        with pytest.raises(
            ValueError, match="The affordance group 'EAT' has capacity 2; several instances of one affordance are not built"
        ):
            affordance_slot_bindings(table)

    def test_an_agent_group_of_two_has_no_rows_for_the_other_agent(self):
        table = bare_table(agents=2, arena_rows=0, rosters={}, affordances=())
        with pytest.raises(
            ValueError,
            match=re.escape(
                "The agent group 'agent' has capacity 2, which needs 1 `agent` token row(s) for the other agents of a world; "
                "those rows are not built"
            ),
        ):
            canonical_token_bindings(structure_regions=(), groups=table, compiled_effect_catalog=None, vfs_variables=())

    def test_affordance_parameters_follow_the_tables_order(self):
        declared = _affordances("EAT", "SLEEP")
        table = bare_table(agents=1, arena_rows=0, rosters={}, affordances=("SLEEP", "EAT"))
        assert [affordance.name for affordance in group_affordances(declared, table)] == ["SLEEP", "EAT"]
        assert [binding.filler_ref for binding in affordance_slot_bindings(table)] == ["SLEEP", "EAT"]

    def test_a_table_from_another_level_is_refused(self):
        table = bare_table(agents=1, arena_rows=0, rosters={}, affordances=("EAT",))
        with pytest.raises(
            ValueError, match=re.escape("The group table's affordance groups ['EAT'] are not the affordances declaration's")
        ):
            group_affordances(_affordances("EAT", "SLEEP"), table)


def test_normalization_lists_are_isolated_from_the_artifact_and_clones(tmp_path):
    from shutil import copytree, ignore_patterns

    pack = copytree(ITEMS_SMOKE, tmp_path / "pack", ignore=ignore_patterns(".compiled"))
    path = pack / "groups.yaml"
    doc = yaml.safe_load(path.read_text())
    medkit = next(g for g in doc["groups"]["groups"] if g["name"] == "medkit")
    medkit["members"][0]["normalization"].update(min=[0.0], max=[100.0])
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    u = _compile(pack)
    before = u.to_dict()
    clone = u.clone()
    for view in (u.group_table(LEVEL), u.get_level(LEVEL).group_table, clone.group_table(LEVEL)):
        view.roster("medkit").members[0].normalization.max[0] = 500.0
        assert u.to_dict() == before
        assert clone.group_table(LEVEL).roster("medkit").members[0].normalization.max == [100.0]
    assert CompiledUniverse.from_dict(u.to_dict()).to_dict() == before


def test_affordance_roles_are_sets_for_shared_column_validation(tmp_path):
    from shutil import copytree, ignore_patterns

    pack = copytree("configs/test/affordance_yield", tmp_path / "pack", ignore=ignore_patterns(".compiled"))
    original = _compile(pack)
    path = pack / "groups.yaml"
    doc = yaml.safe_load(path.read_text())
    member = next(g for g in doc["groups"]["groups"] if g["name"] == "DOCTOR")["members"][0]
    assert len(member["readable_by"]) == 2
    member["readable_by"].reverse()
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    updated = _compile(pack)
    assert updated.groups_hash == original.groups_hash
    assert updated.variables_hash == original.variables_hash
    assert updated.to_dict() == CompiledUniverse.from_dict(updated.to_dict()).to_dict()
    member["writable_by"] = []
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    with pytest.raises(CompilationError, match="same schema"):
        _compile(pack)
