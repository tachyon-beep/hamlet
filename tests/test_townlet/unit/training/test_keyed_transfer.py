"""Learned slot-table rows carry by identity key, trait vectors by name.

A slot table row stands for a declaration (a variable, an affordance, an effect catalog entry, a
blocked region), not for a slot index: transfer copies each target key's row from the source row of
the same key, whatever either side's slot order or capacity. A trait vector carries by its name.
"""

from __future__ import annotations

import inspect
import json
import re
import shutil
from functools import cache
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.group_declarations import agent_members
from tests.test_townlet.helpers.transfer_identities import transfer_identities
from tests.test_townlet.unit.environment.test_group_selectors import LEVEL as ITEMS_LEVEL
from tests.test_townlet.unit.environment.test_group_selectors import selector_pack
from townlet.agent.network_factory import NetworkFactory
from townlet.agent.networks import QNetwork
from townlet.demo.policy_transfer import _ReportEncoder
from townlet.training.checkpoint_utils import (
    TokenRosterReport,
    load_token_network_state_by_type,
    load_token_network_state_by_type_with_policy,
)
from townlet.training.transfer import TransferIdentity, TransferProvenance, TransferReport
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.dto.token_spec import TokenSpec, identity_table_keys

_IDENTITY_PREFIXES = ("encoder.slot_embeddings.", "encoder.trait_embeddings.")


@cache
def _compile(pack: Path, level: str) -> tuple[TokenSpec, object]:
    compiled = UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
    return compiled.get_level(level).token_spec, compiled.get_level(level).brain


def _net(pack: Path, level: str, *, seed: int, random_identities: bool) -> tuple[TokenSpec, QNetwork]:
    """The pack's own brain on its own spec. Identity tables and trait vectors start at zero; a
    source gets them random so that a carried row is told from a cold one."""
    spec, brain = _compile(pack, level)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = NetworkFactory.build(brain, obs_dim=spec.total_dims, action_dim=3, token_spec=spec)
    if random_identities:
        generator = torch.Generator().manual_seed(100 + seed)
        with torch.no_grad():
            for name, parameter in net.named_parameters():
                if name.startswith(_IDENTITY_PREFIXES):
                    parameter.normal_(generator=generator)
    return spec, net


def _row(spec: TokenSpec, net: QNetwork, type_name: str, label: str) -> torch.Tensor:
    labels = [key.label for key in identity_table_keys(spec)[type_name]]
    return net.state_dict()[f"encoder.slot_embeddings.{type_name}"][labels.index(label)]


def _trait(net: QNetwork, type_name: str, trait: str) -> torch.Tensor:
    return net.state_dict()[f"encoder.trait_embeddings.{type_name}.trait_{trait}"]


def _load(source: tuple[TokenSpec, QNetwork], target: tuple[TokenSpec, QNetwork], policy) -> TokenRosterReport:
    return load_token_network_state_by_type_with_policy(
        target[1], source[1].state_dict(), parameter_policy=policy, **transfer_identities(source[0], target[0])
    )


def _identity_state(net: QNetwork) -> dict[str, torch.Tensor]:
    return {name: value.clone() for name, value in net.state_dict().items() if name.startswith(_IDENTITY_PREFIXES)}


TRANSFER_A = Path("configs/test/token_transfer_a")
TRANSFER_C = Path("configs/test/token_transfer_c")
LEVEL = "L0_transfer"
ROLES_A = Path("configs/test/trait_roles_a")
ROLES_B = Path("configs/test/trait_roles_b")
ROLES_LEVEL = "L0_learned"


def _copy(tmp_path: Path, pack: Path, name: str) -> Path:
    copy = tmp_path / name
    shutil.copytree(pack, copy, ignore=shutil.ignore_patterns(".compiled"))
    return copy


def _edit_groups(pack: Path, edit) -> None:
    path = pack / "groups.yaml"
    payload = yaml.safe_load(path.read_text())
    edit(payload)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


# --------------------------------------------------------------------------- slot tables by key


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=[pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")])],
)
def test_equal_shaped_walls_transfer_only_where_all_cells_match(tmp_path: Path, device: str) -> None:
    def level(name, cells, seed):
        pack = _copy(tmp_path, TRANSFER_A, name)
        path = pack / "levels" / LEVEL / "arena.yaml"
        doc = yaml.safe_load(path.read_text())
        doc["arena"].update(blocked=cells, max_structure_regions=2)
        path.write_text(yaml.safe_dump(doc))
        spec, net = _net(pack, LEVEL, seed=seed, random_identities=True)
        return spec, net.to(device)

    # The region at (4,0) moves from the second slot to the first.
    source = level("before", [[0, 0], [0, 1], [4, 0], [4, 1]], 1)
    target = level("after", [[4, 4], [4, 3], [4, 1], [4, 0]], 2)
    dropped, common = identity_table_keys(source[0])["structure"]
    moved, new = identity_table_keys(target[0])["structure"]
    assert moved == common and len({dropped, common, new}) == 3
    kept = _row(*target, "structure", new.label).clone()
    with pytest.raises(ValueError, match="different `structure` identities"):
        _load(source, target, "strict_complete")
    report = _load(source, target, "partial")
    assert report.carried_keys["structure"] == (common.label,)
    assert report.cold_keys["structure"] == (new.label,)
    assert report.dropped_keys["structure"] == (dropped.label,)
    assert torch.equal(_row(*target, "structure", new.label), kept)
    assert torch.equal(_row(*target, "structure", common.label), _row(*source, "structure", common.label))


def test_rows_carry_by_key_across_a_reordered_declaration(tmp_path: Path) -> None:
    """The same declarations in another order: strict accepts, and every row lands on its key."""
    reordered = _copy(tmp_path, TRANSFER_C, "reordered")
    _edit_groups(reordered, lambda document: agent_members(document).reverse())
    source = _net(TRANSFER_C, LEVEL, seed=1, random_identities=True)
    target = _net(reordered, LEVEL, seed=2, random_identities=False)
    source_labels = [key.label for key in identity_table_keys(source[0])["variable_element"]]
    target_labels = [key.label for key in identity_table_keys(target[0])["variable_element"]]
    assert sorted(source_labels) == sorted(target_labels) and source_labels != target_labels

    report = _load(source, target, "strict_complete")

    assert report.is_clean
    assert report.carried_keys["variable_element"] == ("energy", "health")
    for label in source_labels:
        assert torch.equal(_row(*target, "variable_element", label), _row(*source, "variable_element", label)), label
    assert not torch.equal(
        target[1].state_dict()["encoder.slot_embeddings.variable_element"],
        source[1].state_dict()["encoder.slot_embeddings.variable_element"],
    )


def test_a_key_the_source_lacks_is_cold_in_a_table_written_whole() -> None:
    """token_transfer_c to token_transfer_a: a has threat_level and a blocked cell that c lacks."""
    source = _net(TRANSFER_C, LEVEL, seed=1, random_identities=True)
    target = _net(TRANSFER_A, LEVEL, seed=2, random_identities=True)
    # An occupied target: its own threat_level row is set, and the source has none to give.
    kept = _row(*target, "variable_element", "threat_level").clone()
    assert torch.count_nonzero(kept) > 0

    report = _load(source, target, "partial")

    assert report.carried_keys["variable_element"] == ("energy", "health")
    assert report.cold_keys["variable_element"] == ("threat_level",)
    assert report.dropped_keys["variable_element"] == ()
    for label in ("energy", "health"):
        assert torch.equal(_row(*target, "variable_element", label), _row(*source, "variable_element", label))
    assert torch.equal(_row(*target, "variable_element", "threat_level"), kept)
    assert "encoder.slot_embeddings.variable_element" in report.keyed_parameters
    assert "encoder.slot_embeddings.variable_element" not in report.loaded_parameters
    # c has no structure table: a's is a cold-started parameter, its own values kept.
    assert report.cold_keys["structure"] == ("region 0,4 [3aa8e5fe469e]",)
    assert "encoder.slot_embeddings.structure" in report.cold_started_parameters
    assert "variable_element" in report.partial_types and not report.is_clean


def test_a_key_the_target_lacks_is_dropped() -> None:
    source = _net(TRANSFER_A, LEVEL, seed=1, random_identities=True)
    target = _net(TRANSFER_C, LEVEL, seed=2, random_identities=False)

    report = _load(source, target, "partial")

    assert report.carried_keys["variable_element"] == ("energy", "health")
    assert report.cold_keys["variable_element"] == ()
    assert report.dropped_keys["variable_element"] == ("threat_level",)
    assert report.dropped_keys["structure"] == ("region 0,4 [3aa8e5fe469e]",)
    assert "encoder.slot_embeddings.structure" in report.dropped_parameters
    for label in ("energy", "health"):
        assert torch.equal(_row(*target, "variable_element", label), _row(*source, "variable_element", label))
    assert report.carried_keys["affordance"] == ("BED", "FOOD")


def _renamed_variable_pack(tmp_path: Path, name: str) -> Path:
    """token_transfer_c with `health` renamed `vigor` everywhere: the same count, one new id."""
    pack = _copy(tmp_path, TRANSFER_C, name)
    for path in pack.rglob("*.yaml"):
        path.write_text(re.sub(r"\bhealth\b", "vigor", path.read_text()))
    return pack


def test_a_renamed_variable_is_dropped_and_cold_not_carried(tmp_path: Path) -> None:
    """Same count, one id renamed: the row does not follow the slot. The source's `health` is
    dropped, the target's `vigor` is cold and keeps its own value, and strict names both."""
    source = _net(TRANSFER_C, LEVEL, seed=1, random_identities=True)
    target = _net(_renamed_variable_pack(tmp_path, "renamed"), LEVEL, seed=2, random_identities=True)
    assert target[0].get_type("variable_element").capacity == source[0].get_type("variable_element").capacity
    kept = _row(*target, "variable_element", "vigor").clone()
    assert torch.count_nonzero(kept) > 0 and not torch.equal(kept, _row(*source, "variable_element", "health"))

    report = _load(source, target, "partial")

    assert report.carried_keys["variable_element"] == ("energy",)
    assert report.dropped_keys["variable_element"] == ("health",)
    assert report.cold_keys["variable_element"] == ("vigor",)
    assert torch.equal(_row(*target, "variable_element", "vigor"), kept)
    assert torch.equal(_row(*target, "variable_element", "energy"), _row(*source, "variable_element", "energy"))

    target = _net(_renamed_variable_pack(tmp_path, "again"), LEVEL, seed=2, random_identities=True)
    with pytest.raises(
        ValueError,
        match=re.escape("different `variable_element` identities. Only in the source: ['health']. Only in the target: ['vigor']."),
    ):
        _load(source, target, "strict_complete")


@pytest.mark.parametrize("direction", ["a_to_c", "c_to_a"])
def test_strict_refuses_unequal_key_sets_and_writes_nothing(direction: str) -> None:
    packs = (TRANSFER_A, TRANSFER_C) if direction == "a_to_c" else (TRANSFER_C, TRANSFER_A)
    source = _net(packs[0], LEVEL, seed=1, random_identities=True)
    target = _net(packs[1], LEVEL, seed=2, random_identities=False)
    before = {name: value.clone() for name, value in target[1].state_dict().items()}
    with pytest.raises(
        ValueError, match=r"strict_complete.*different `variable_element` identities\..*threat_level.*carried by declaration id"
    ):
        _load(source, target, "strict_complete")
    assert all(torch.equal(value, before[name]) for name, value in target[1].state_dict().items())


def test_item_member_rows_carry_across_item_capacity(tmp_path: Path) -> None:
    """Every owner slot of one group's variable reads one row, so a capacity-4 target carries
    the capacity-2 source's row whole."""
    pack = Path("configs/test/item_profile_rows")
    wider = _copy(tmp_path, pack, "wider")
    items = wider / "items.yaml"
    items.write_text(
        items.read_text().replace("max_items_in_world: 2", "max_items_in_world: 4").replace("arena_capacity: 2", "arena_capacity: 4")
    )
    _edit_groups(wider, lambda doc: next(g for g in doc["groups"]["groups"] if g["kind"] == "item").update(capacity=4))
    source = _net(pack, "L0_items", seed=1, random_identities=True)
    target = _net(wider, "L0_items", seed=2, random_identities=False)
    assert target[0].get_type("variable_element").capacity > source[0].get_type("variable_element").capacity

    report = _load(source, target, "strict_complete")

    assert report.is_clean
    assert report.carried_keys["variable_element"] == ("battery:charge", "energy")
    assert torch.equal(_row(*target, "variable_element", "battery:charge"), _row(*source, "variable_element", "battery:charge"))


# --------------------------------------------------------------------------- traits by name


def _renamed_trait_pack(tmp_path: Path) -> Path:
    """trait_roles_b with lost_to_hazards renamed: the second trait's position is unchanged."""
    pack = _copy(tmp_path, ROLES_B, "renamed")

    def rename(document):
        traits = document["groups"]["member_traits"]
        traits["worn_by_hazards"] = traits.pop("lost_to_hazards")

    _edit_groups(pack, rename)
    return pack


def test_trait_transfer_between_roles_a_and_b() -> None:
    """fuel is carried; reserve_fuel and armor are new; hull is gone; every trait is carried."""
    source = _net(ROLES_A, ROLES_LEVEL, seed=1, random_identities=True)
    target = _net(ROLES_B, ROLES_LEVEL, seed=2, random_identities=False)

    report = _load(source, target, "partial")

    assert dict(report.carried_keys) == {
        "affordance": ("REFUEL", "REPAIR"),
        "effect": ("fatigued", "shielded"),
        "self": ("self",),
        "variable_element": ("fuel",),
    }
    assert {t: names for t, names in report.cold_keys.items() if names} == {"variable_element": ("armor", "reserve_fuel")}
    assert {t: names for t, names in report.dropped_keys.items() if names} == {"variable_element": ("hull",)}
    assert dict(report.carried_traits) == {
        "affordance": ("repairs",),
        "effect": ("protective",),
        "variable_element": ("burned_by_moving", "lost_to_hazards"),
    }
    assert not any(report.cold_traits.values()) and not any(report.dropped_traits.values())
    for type_name, trait in (("variable_element", "burned_by_moving"), ("variable_element", "lost_to_hazards"), ("effect", "protective")):
        assert torch.equal(_trait(target[1], type_name, trait), _trait(source[1], type_name, trait)), trait
    assert torch.equal(_row(*target, "variable_element", "fuel"), _row(*source, "variable_element", "fuel"))
    for label in ("reserve_fuel", "armor"):
        assert torch.count_nonzero(_row(*target, "variable_element", label)) == 0, label
    assert report.identity_line == (
        "Carried by id: REFUEL, REPAIR, fatigued, fuel, self, shielded. Cold: armor, reserve_fuel. Dropped: hull. "
        "Traits carried: burned_by_moving, lost_to_hazards, protective, repairs. Cold: none. Dropped: none. "
        "Carried identities assume the same declared parameters in both packs."
    )

    target = _net(ROLES_B, ROLES_LEVEL, seed=2, random_identities=False)
    with pytest.raises(
        ValueError,
        match=re.escape(
            "The source and target declare different `variable_element` identities. Only in the source: ['hull']. "
            "Only in the target: ['armor', 'reserve_fuel']. Traits only in the source: []. Only in the target: []. "
            "Learned identity is carried by declaration id and traits by name."
        ),
    ):
        _load(source, target, "strict_complete")


def test_traits_carry_by_name_not_position(tmp_path: Path) -> None:
    source = _net(ROLES_B, ROLES_LEVEL, seed=1, random_identities=True)
    target = _net(_renamed_trait_pack(tmp_path), ROLES_LEVEL, seed=2, random_identities=False)

    report = _load(source, target, "partial")

    assert report.carried_traits["variable_element"] == ("burned_by_moving",)
    assert report.cold_traits["variable_element"] == ("worn_by_hazards",)
    assert report.dropped_traits["variable_element"] == ("lost_to_hazards",)
    assert torch.equal(_trait(target[1], "variable_element", "burned_by_moving"), _trait(source[1], "variable_element", "burned_by_moving"))
    assert torch.count_nonzero(_trait(target[1], "variable_element", "worn_by_hazards")) == 0
    # Every slot key is shared, so the only inequality is the trait set, and strict refuses it.
    assert not any(report.cold_keys.values()) and not any(report.dropped_keys.values())
    target = _net(_renamed_trait_pack(tmp_path / "again"), ROLES_LEVEL, seed=2, random_identities=False)
    with pytest.raises(
        ValueError, match=re.escape("Traits only in the source: ['lost_to_hazards']. Only in the target: ['worn_by_hazards'].")
    ):
        _load(source, target, "strict_complete")


# --------------------------------------------------------------------------- the raw path


def test_the_raw_path_carries_traits_by_name_and_no_slot_table(tmp_path: Path) -> None:
    """A headerless state dict has no keys: no slot table (the effect table included) carries,
    each is reported dropped; trait vectors carry by their exact parameter name."""
    source = _net(ROLES_B, ROLES_LEVEL, seed=1, random_identities=True)
    target = _net(_renamed_trait_pack(tmp_path), ROLES_LEVEL, seed=2, random_identities=False)
    before = _identity_state(target[1])

    report = load_token_network_state_by_type(target[1], source[1].state_dict())

    tables = {name for name in before if name.startswith("encoder.slot_embeddings.")}
    assert "encoder.slot_embeddings.effect" in tables
    for name in tables:
        assert name in report.dropped_parameters and name in report.cold_started_parameters and name not in report.loaded_parameters
        assert torch.equal(target[1].state_dict()[name], before[name]), name
    assert torch.equal(_trait(target[1], "variable_element", "burned_by_moving"), _trait(source[1], "variable_element", "burned_by_moving"))
    assert torch.equal(_trait(target[1], "effect", "protective"), _trait(source[1], "effect", "protective"))
    assert torch.count_nonzero(_trait(target[1], "variable_element", "worn_by_hazards")) == 0
    assert report.dropped_traits["variable_element"] == ("lost_to_hazards",)
    assert "encoder.trait_embeddings.variable_element.trait_lost_to_hazards" in report.dropped_parameters


# --------------------------------------------------------------------------- the signature


def test_the_keyed_loader_requires_all_four_identities() -> None:
    parameters = inspect.signature(load_token_network_state_by_type_with_policy).parameters
    for name in ("source_keys", "target_keys", "source_traits", "target_traits"):
        assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
        assert parameters[name].default is inspect.Parameter.empty, name
    source = _net(TRANSFER_C, LEVEL, seed=1, random_identities=True)
    target = _net(TRANSFER_C, LEVEL, seed=2, random_identities=False)
    with pytest.raises(TypeError):
        load_token_network_state_by_type_with_policy(target[1], source[1].state_dict(), parameter_policy="partial")  # type: ignore[call-arg]


def test_compiled_traits_must_match_the_trait_vectors() -> None:
    """The keyword arguments describe the networks: a trait list that disagrees with the state refuses."""
    source = _net(ROLES_A, ROLES_LEVEL, seed=1, random_identities=True)
    target = _net(ROLES_A, ROLES_LEVEL, seed=2, random_identities=False)
    identities = transfer_identities(source[0], target[0])
    identities["source_traits"] = {}
    with pytest.raises(ValueError, match=r"source trait vectors .* disagree with its compiled traits"):
        load_token_network_state_by_type_with_policy(target[1], source[1].state_dict(), parameter_policy="partial", **identities)


def _published_report(donor: Path, receiver: Path, level: str, policy: str) -> dict:
    def identity(pack):
        return TransferIdentity.from_universe(UniverseCompiler().compile(pack, use_cache=False, write_cache=False), level)

    params = _load(_net(donor, level, seed=1, random_identities=True), _net(receiver, level, seed=2, random_identities=False), policy)
    provenance = TransferProvenance(donor, "donor", 1, 1, "execution", "parameters", donor / "metrics.db", "digest")
    report = TransferReport(provenance, identity(donor), identity(receiver), (), params, policy, "fresh_target", ())
    return json.loads(json.dumps(report, cls=_ReportEncoder))


def test_item_selectors_carry_by_key_on_reorder_and_resize(tmp_path: Path) -> None:
    donor = selector_pack(tmp_path / "before")
    receiver = selector_pack(tmp_path / "after")

    def reorder(doc):
        groups = doc["groups"]["groups"]
        next(group for group in groups if group["name"] == "battery")["capacity"] = 4
        groups.reverse()

    _edit_groups(receiver, reorder)
    source = _net(donor, ITEMS_LEVEL, seed=1, random_identities=True)
    target = _net(receiver, ITEMS_LEVEL, seed=2, random_identities=False)
    assert identity_table_keys(source[0])["item"] != identity_table_keys(target[0])["item"]
    report = _load(source, target, "strict_complete")
    assert report.is_clean
    assert report.carried_keys["item"] == ("*", "battery", "pearl")
    for label in report.carried_keys["item"]:
        assert torch.equal(_row(*target, "item", label), _row(*source, "item", label))
    published = _published_report(donor, receiver, ITEMS_LEVEL, "strict_complete")
    assert published["group_changes"] == published["trait_changes"] == []


@pytest.mark.parametrize("rename", [True, False])
def test_item_rename_or_identity_change_is_explicit_and_strict_refuses(tmp_path: Path, rename: bool) -> None:
    donor = selector_pack(tmp_path / "before")
    receiver = selector_pack(tmp_path / "after", observed=("battery", "pearl") if rename else ("battery",))
    if rename:
        for path in receiver.rglob("*.yaml"):
            path.write_text(re.sub(r"\bpearl\b", "shell", path.read_text()))
    source = _net(donor, ITEMS_LEVEL, seed=1, random_identities=True)
    target = _net(receiver, ITEMS_LEVEL, seed=2, random_identities=False)
    with pytest.raises(ValueError, match="different `item` identities"):
        _load(source, target, "strict_complete")
    report = _published_report(donor, receiver, ITEMS_LEVEL, "partial")
    assert report["parameters"]["dropped_keys"]["item"] == ["pearl"]
    assert report["parameters"]["cold_keys"]["item"] == (["shell"] if rename else [])
    assert report["group_changes"] == [
        {"kind": "item", "name": "pearl", "before": "observed", "after": None if rename else "interchangeable"},
        *([{"kind": "item", "name": "shell", "before": None, "after": "observed"}] if rename else []),
    ]


def test_item_membership_and_shared_entry_changes_survive_strict_transfer(tmp_path: Path) -> None:
    donor = selector_pack(tmp_path / "before", traits={"shiny": ["pearl"]})
    receiver = selector_pack(tmp_path / "after", traits={"shiny": ["battery"]})
    for path in receiver.rglob("*.yaml"):
        path.write_text(re.sub(r"\btwig\b", "stick", path.read_text()))
    report = _published_report(donor, receiver, ITEMS_LEVEL, "strict_complete")
    assert report["parameters"]["carried_traits"]["item"] == ["shiny"]
    assert report["trait_changes"] == [{"token_type": "item", "name": "shiny", "added": ["battery"], "removed": ["pearl"]}]
    assert report["group_changes"] == [
        {"kind": "item", "name": "stick", "before": None, "after": "interchangeable"},
        {"kind": "item", "name": "twig", "before": "interchangeable", "after": None},
    ]
    source = _net(donor, ITEMS_LEVEL, seed=1, random_identities=True)
    target = _net(receiver, ITEMS_LEVEL, seed=2, random_identities=False)
    raw = load_token_network_state_by_type(target[1], source[1].state_dict())
    assert "encoder.slot_embeddings.item" in raw.dropped_parameters
    assert torch.count_nonzero(_row(*target, "item", "pearl")) == 0
    assert torch.equal(_trait(target[1], "item", "shiny"), _trait(source[1], "item", "shiny"))


def test_effect_membership_changes_are_reported_even_with_no_parameter_change(tmp_path: Path) -> None:
    receiver = _copy(tmp_path, ROLES_A, "receiver")
    path = receiver / "effects.yaml"
    path.write_text(path.read_text().replace("protective: [shielded]", "protective: [fatigued]"))
    report = _published_report(ROLES_A, receiver, ROLES_LEVEL, "strict_complete")
    assert report["trait_changes"] == [{"token_type": "effect", "name": "protective", "added": ["fatigued"], "removed": ["shielded"]}]
