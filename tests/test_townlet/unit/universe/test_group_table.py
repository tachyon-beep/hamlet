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
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from tests.test_townlet.helpers.group_tables import bare_table
from tests.test_townlet.helpers.manual_episode import create_world_environment
from tests.test_townlet.unit.universe.test_aliased_item_types import DRAIN_HEALTH, LEVEL, _compile, _item_type, _pack
from townlet.config.affordances_config import AffordanceParamConfig, AffordancesConfig
from townlet.config.items_config import ItemsCatalogConfig
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.dto import group_table
from townlet.universe.dto.group_table import Group, GroupRoster, GroupTable, derive_group_table
from townlet.universe.dto.token_spec import (
    affordance_slot_bindings,
    canonical_token_bindings,
    exposed_variable_declarations,
    group_affordances,
    variable_element_bindings,
)
from townlet.vfs.schema import NormalizationSpec, VariableScope

ITEMS_SMOKE = Path("configs/test/items_smoke")
AGENT = Group(name="agent", kind="agent", capacity=1, roster=None)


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


def _catalog(*item_types: dict[str, Any], ground: int, bag: int) -> ItemsCatalogConfig:
    return ItemsCatalogConfig.model_validate(
        {"version": "1.0", "item_types": list(item_types), "max_items_per_agent": bag, "max_items_in_world": ground}
    )


def _member(name: str) -> SimpleNamespace:
    """An exposed scalar item variable, as the compiled profile holds it."""
    return SimpleNamespace(
        name=name,
        semantic_type="custom",
        lifetime="episode",
        readable_by=["engine", "agent"],
        writable_by=["engine"],
        exposed_to=["agent"],
        type="float",
        bounds=None,
        initial_value=0.0,
        normalization=NormalizationSpec(kind="minmax", min=0.0, max=1.0, clip=True),
    )


def _profiles(**profiles: list[SimpleNamespace]) -> SimpleNamespace:
    return SimpleNamespace(item_profiles={name: SimpleNamespace(variables=tuple(members)) for name, members in profiles.items()})


def _summary(table: GroupTable) -> dict[str, Any]:
    return {
        "groups": [(group.name, group.kind, group.capacity, group.roster) for group in table.groups],
        "rosters": [(roster.name, [member.name for member in roster.members]) for roster in table.rosters],
        "arena_rows": table.arena_rows,
    }


class TestDerivation:
    def test_a_level_without_items_has_the_agent_and_one_group_per_affordance(self):
        table = derive_group_table(affordances=_affordances("EAT", "SLEEP"), items_catalog=None, compiled_vfs_profiles=None)

        assert _summary(table) == {
            "groups": [("agent", "agent", 1, None), ("EAT", "affordance", 1, None), ("SLEEP", "affordance", 1, None)],
            "rosters": [],
            "arena_rows": 0,
        }
        assert table.agent == AGENT
        assert (table.rows("agent"), table.rows("item"), table.rows("affordance")) == (1, 0, 2)

    def test_each_item_type_is_a_group_whose_roster_is_its_profile_and_whose_capacity_is_the_arena(self):
        table = derive_group_table(
            affordances=_affordances("EAT"),
            items_catalog=_catalog(_item_type("apple", "food"), _item_type("coin", "currency"), ground=10, bag=3),
            compiled_vfs_profiles=_profiles(food=[_member("freshness")], currency=[], unused=[_member("spare")]),
        )

        assert _summary(table) == {
            "groups": [
                ("agent", "agent", 1, None),
                ("apple", "item", 13, "food"),
                ("coin", "item", 13, "currency"),
                ("EAT", "affordance", 1, None),
            ],
            # Every declared profile is a roster, in declaration order, used by a type or not.
            "rosters": [("food", ["freshness"]), ("currency", []), ("unused", ["spare"])],
            # The ground cap plus one bag per agent.
            "arena_rows": 13,
        }

    def test_the_arena_has_one_bag_for_each_agent_of_the_group(self, monkeypatch):
        # No pack declares an agent count yet, so the count stands in a constant. Four agents
        # are four bags: 10 on the ground and 3 in each bag.
        monkeypatch.setattr(group_table, "IMPLICIT_AGENT_CAPACITY", 4)

        table = derive_group_table(
            affordances=_affordances(),
            items_catalog=_catalog(_item_type("apple", "food"), ground=10, bag=3),
            compiled_vfs_profiles=_profiles(food=[]),
        )

        assert table.agent.capacity == 4
        assert table.rows("item") == 10 + 3 * 4
        assert table.group("item", "apple").capacity == 22

    def test_member_rows_follow_the_order_the_profiles_are_declared_in(self):
        # Declared out of alphabetical order, so that neither a sort nor a reversal passes.
        table = derive_group_table(
            affordances=_affordances(),
            items_catalog=_catalog(_item_type("gem", "zeta"), _item_type("ore", "alpha"), ground=1, bag=1),
            compiled_vfs_profiles=_profiles(zeta=[_member("shine"), _member("cut")], middle=[_member("age")], alpha=[_member("purity")]),
        )

        assert [roster.name for roster in table.rosters] == ["zeta", "middle", "alpha"]
        assert [declaration.id for declaration in exposed_variable_declarations(table, ())] == [
            "zeta.shine",
            "zeta.cut",
            "middle.age",
            "alpha.purity",
        ]
        assert [binding.filler_ref for binding in variable_element_bindings(table, ())] == [
            "zeta.shine[0]",
            "zeta.shine[1]",
            "zeta.cut[0]",
            "zeta.cut[1]",
            "middle.age[0]",
            "middle.age[1]",
            "alpha.purity[0]",
            "alpha.purity[1]",
        ]

    def test_a_compiled_pack_publishes_member_rows_in_the_order_its_profiles_are_declared_in(self, tmp_path):
        pack = _pack(
            tmp_path,
            "flat",
            _item_type("gem", "zeta"),
            _item_type("ore", "alpha", on_use=DRAIN_HEALTH),
            exposed={"zeta": 100.0, "alpha": 50.0},
            traits={},
        )
        variables_file = pack / "variables.yaml"
        variables = yaml.safe_load(variables_file.read_text())
        variables["variables"]["item_profiles"] = ["zeta", "alpha"]
        variables_file.write_text(yaml.safe_dump(variables, sort_keys=False))
        universe = _compile(pack)

        assert [roster.name for roster in universe.group_table(LEVEL).rosters] == ["zeta", "alpha"]
        spec = universe.get_level(LEVEL).token_spec
        item_rows = [
            binding.filler_ref for binding in spec.get_type("variable_element").slot_bindings if binding.scope is VariableScope.ITEM
        ]
        assert item_rows == [f"zeta.charge[{slot}]" for slot in range(13)] + [f"alpha.charge[{slot}]" for slot in range(13)]

    def test_two_item_types_on_one_shared_profile_are_two_groups_and_one_roster(self):
        table = derive_group_table(
            affordances=_affordances(),
            items_catalog=_catalog(_item_type("alpha", "shared"), _item_type("beta", "shared"), ground=2, bag=1),
            compiled_vfs_profiles=_profiles(shared=[_member("charge")]),
        )

        assert [(group.name, group.roster) for group in table.of_kind("item")] == [("alpha", "shared"), ("beta", "shared")]
        assert [roster.name for roster in table.rosters] == ["shared"]
        assert table.roster("shared").members[0].name == "charge"
        # The arena is pooled: two groups do not make it twice as large.
        assert table.rows("item") == table.arena_rows == 3
        # The shared roster's member is declared once, and binds one row per arena row.
        assert [declaration.id for declaration in exposed_variable_declarations(table, ())] == ["shared.charge"]
        assert [binding.filler_ref for binding in variable_element_bindings(table, ())] == [
            "shared.charge[0]",
            "shared.charge[1]",
            "shared.charge[2]",
        ]

    def test_a_compiled_pack_with_two_types_on_one_profile_publishes_the_roster_once(self, tmp_path):
        pack = _pack(
            tmp_path,
            "flat",
            _item_type("alpha", "shared"),
            _item_type("beta", "shared", on_use=DRAIN_HEALTH),
            exposed={"shared": 100.0},
            traits={},
        )
        universe = _compile(pack)
        table = universe.group_table(LEVEL)

        assert [(group.name, group.capacity, group.roster) for group in table.of_kind("item")] == [
            ("alpha", 13, "shared"),
            ("beta", 13, "shared"),
        ]
        assert [(roster.name, sorted(member.name for member in roster.members)) for roster in table.rosters] == [
            ("shared", ["charge", "condition"])
        ]
        spec = universe.get_level(LEVEL).token_spec
        item_rows = [
            binding.filler_ref for binding in spec.get_type("variable_element").slot_bindings if binding.scope is VariableScope.ITEM
        ]
        assert item_rows == [f"shared.charge[{slot}]" for slot in range(13)]
        assert spec.census["item"] == 13

    def test_the_shipped_items_pack(self):
        universe = _compile(ITEMS_SMOKE)
        table = universe.group_table("L0_smoke")

        assert [(group.name, group.kind, group.capacity, group.roster) for group in table.groups] == [
            ("agent", "agent", 1, None),
            ("apple", "item", 13, "food"),
            ("medkit", "item", 13, "medical"),
            ("coin", "item", 13, "currency"),
            ("energy_station", "affordance", 1, None),
        ]
        assert [roster.name for roster in table.rosters] == ["food", "medical", "currency"]
        assert table.arena_rows == 13
        # The stored token spec was built from the same table: its counts are the table's.
        spec = universe.get_level("L0_smoke").token_spec
        assert spec.census["item"] == table.rows("item") == 13
        assert spec.census["affordance"] == table.rows("affordance") == 1
        assert spec.census["agent"] == 0
        # `max_active_effects.item: 4` on each of the 13 arena rows.
        assert spec.census["effect"] == 4 * table.rows("item")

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
        typeless = dataclasses.replace(level.interactions.items, item_types=())
        altered = dataclasses.replace(
            universe,
            all_levels={
                **universe.all_levels,
                "L0_smoke": dataclasses.replace(level, interactions=dataclasses.replace(level.interactions, items=typeless)),
            },
        )

        env = create_world_environment(altered, level="L0_smoke", worlds=("w0",), device="cpu")

        assert env.items_per_world == altered.group_table("L0_smoke").rows("item") == 13
        assert env.item_manager is not None


class TestDeclarationRefusals:
    """A declaration the table cannot be built from is refused in the author's terms.

    The pack loader refuses each of these states before a table is derived, so they are built
    here by changing a validated declaration in place.
    """

    def _derive(self, catalog: ItemsCatalogConfig, profiles: SimpleNamespace | None) -> GroupTable:
        return derive_group_table(affordances=_affordances(), items_catalog=catalog, compiled_vfs_profiles=profiles)

    @pytest.mark.parametrize(("ground", "bag"), [(-1, 3), (3, -1), (-2, -2)])
    def test_a_negative_item_capacity(self, ground: int, bag: int):
        catalog = _catalog(_item_type("apple", "food"), ground=1, bag=1).model_copy(
            update={"max_items_in_world": ground, "max_items_per_agent": bag}
        )
        message = f"item capacities must be >= 0: the items declaration has max_items_in_world={ground} and max_items_per_agent={bag}"
        with pytest.raises(ValueError, match=re.escape(message)):
            self._derive(catalog, _profiles(food=[]))

    def test_item_types_in_an_empty_arena(self):
        catalog = _catalog(_item_type("apple", "food"), ground=1, bag=1).model_copy(
            update={"max_items_in_world": 0, "max_items_per_agent": 0}
        )
        with pytest.raises(ValueError, match=re.escape("items declares 1 item type(s) but max_items_in_world + max_items_per_agent")):
            self._derive(catalog, _profiles(food=[]))

    def test_an_item_type_declared_twice(self):
        catalog = _catalog(_item_type("apple", "food"), ground=1, bag=1)
        twice = catalog.model_copy(update={"item_types": [*catalog.item_types, *catalog.item_types]})
        message = "The items declaration contains duplicate item type ids ['apple']; an item type's id is unique"
        with pytest.raises(ValueError, match=re.escape(message)):
            self._derive(twice, _profiles(food=[]))

    @pytest.mark.parametrize(
        ("profiles", "declared"),
        [(None, "[]"), (_profiles(), "[]"), (_profiles(medical=[], currency=[]), "['currency', 'medical']")],
        ids=["no profiles", "no item profiles", "other profiles"],
    )
    def test_an_item_type_whose_profile_is_not_declared(self, profiles: SimpleNamespace | None, declared: str):
        message = (
            "Item type 'apple' binds item_profile 'food', which the pack's variables declaration does not declare "
            f"(declared item profiles: {declared})."
        )
        with pytest.raises(ValueError, match=re.escape(message)):
            self._derive(_catalog(_item_type("apple", "food"), ground=1, bag=1), profiles)

    def test_an_affordance_declared_twice(self):
        message = "The affordances declaration contains duplicate names ['EAT']; affordance token identity must be unique"
        declared = _affordances("EAT", "SLEEP")
        twice = declared.model_copy(update={"affordances": [*declared.affordances, declared.affordances[0]]})
        with pytest.raises(ValueError, match=re.escape(message)):
            derive_group_table(affordances=twice, items_catalog=None, compiled_vfs_profiles=None)

    def test_a_world_whose_item_profiles_were_removed_is_refused_in_the_same_terms(self):
        universe = _compile(ITEMS_SMOKE)
        profiles = universe.compiled_vfs_profiles
        assert profiles is not None
        stripped = dataclasses.replace(universe, compiled_vfs_profiles=dataclasses.replace(profiles, item_profiles={}))

        with pytest.raises(ValueError, match=re.escape("Item type 'apple' binds item_profile 'food', which the pack's variables")):
            create_world_environment(stripped, level="L0_smoke", worlds=("w0",), device="cpu")


class TestRefusals:
    """A table that cannot be read consistently is refused where it is built.

    These are reached only by building a table directly: `derive_group_table` refuses the
    declarations that would lead here, in the author's terms.
    """

    def _refused(self, message: str, **fields: Any) -> None:
        table: dict[str, Any] = {"groups": (AGENT,), "rosters": (), "arena_rows": 0}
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
            groups=(AGENT, Group("rock", "mineral", 1, None)),  # type: ignore[arg-type]
        )

    def test_a_group_with_no_instance(self):
        self._refused(
            "The affordance group 'EAT' has capacity 0; a group holds at least one instance",
            groups=(AGENT, Group("EAT", "affordance", 0, None)),
        )

    def test_an_item_group_in_an_empty_arena(self):
        self._refused(
            "The item group 'apple' has no arena row to live in: the arena has 0 rows",
            groups=(AGENT, Group("apple", "item", 1, "food")),
            rosters=(GroupRoster("food", ()),),
        )

    def test_an_item_group_without_a_roster(self):
        self._refused(
            "The item group 'apple' names no roster; its instances need one to store their members",
            groups=(AGENT, Group("apple", "item", 2, None)),
            arena_rows=2,
        )

    def test_an_item_group_whose_roster_the_table_does_not_hold(self):
        self._refused(
            "The item group 'apple' names roster 'food', which the table does not hold (rosters: ['medical'])",
            groups=(AGENT, Group("apple", "item", 2, "food")),
            rosters=(GroupRoster("medical", ()),),
            arena_rows=2,
        )

    def test_a_roster_on_a_group_bound_to_a_static_slot(self):
        self._refused(
            "The affordance group 'EAT' names roster 'food'; only a group whose instances live in the arena carries a roster",
            groups=(AGENT, Group("EAT", "affordance", 1, "food")),
            rosters=(GroupRoster("food", ()),),
        )

    def test_two_groups_of_one_kind_and_name(self):
        self._refused(
            "The group table holds more than one group for affordance 'EAT'; a group's name is unique within its kind",
            groups=(AGENT, Group("EAT", "affordance", 1, None), Group("EAT", "affordance", 1, None)),
        )

    def test_no_agent_group_and_two_agent_groups(self):
        self._refused("The group table holds 0 agent groups; a level has exactly one", groups=())
        self._refused(
            "The group table holds 2 agent groups; a level has exactly one",
            groups=(AGENT, Group("wolf", "agent", 1, None)),
        )

    def test_one_name_may_be_used_by_groups_of_different_kinds(self):
        # Nothing today stops an item type and an affordance from sharing a name.
        table = GroupTable(
            groups=(AGENT, Group("bed", "item", 2, "furniture"), Group("bed", "affordance", 1, None)),
            rosters=(GroupRoster("furniture", ()),),
            arena_rows=2,
        )
        assert table.group("item", "bed").roster == "furniture"
        assert table.group("affordance", "bed").roster is None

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
                Group("agent", "agent", 3, None),
                Group("apple", "item", 5, "food"),
                Group("pear", "item", 5, "food"),
                Group("EAT", "affordance", 1, None),
                Group("SLEEP", "affordance", 1, None),
            ),
            rosters=(GroupRoster("food", ()),),
            arena_rows=5,
        )
        assert (table.rows("agent"), table.rows("item"), table.rows("affordance")) == (3, 5, 2)


class TestReaders:
    """What the token derivations do with a table they cannot bind."""

    def test_an_affordance_group_of_two_instances_has_no_slot(self):
        table = GroupTable(groups=(AGENT, Group("EAT", "affordance", 2, None)), rosters=(), arena_rows=0)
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
