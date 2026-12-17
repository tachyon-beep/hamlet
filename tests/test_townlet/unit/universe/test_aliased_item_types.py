"""Item types that act differently and that a level's brain observes as the same.

An item type owns what acting on an item does: its pickup, use and drop commands, its custom
verbs, its duration, its cooldown and ``exclusive``. The ``item`` token carries no type, so a
type reaches the brain only through the variables its profile exposes. ``check`` reports each
pair of catalogued types that differ in what they do and that the brain cannot tell apart. It is
a report: the pack compiles unchanged, with no refusal, stamp or advisory.

Every fixture is a test-local copy of ``configs/test/items_smoke`` with two item types, ``alpha``
and ``beta``, and the brain under test:

- ``flat``: a ``flat_mlp`` encoder, which reads rows by position;
- ``none``: a binding set encoder under ``slot_identity: none``, which reads a variable's row by
  its declared parameters and traits;
- ``learned``: the same encoder under ``slot_identity: learned``, which also keys a variable's row
  by its declaration;
- ``none_recurrent``, ``learned_recurrent``: the same two with an LSTM. Only a recurrent brain
  compiles two profiles whose exposed variables are equal under ``none`` (stamped
  ``history_only``); a feedforward one refuses them as twins.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from townlet.universe.__main__ import main
from townlet.universe.behavior_check import check
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.compilers.observation import AliasedItemTypesReport

ITEMS_SMOKE = Path("configs/test/items_smoke")
LEVEL = "L0_smoke"
RECURRENT_LEARNER = Path("configs/benchmarks/l2_token_regression/learner_templates/token_recurrent.yaml")

RESTORE_ENERGY = [{"modify": "energy", "value": "energy + 0.3"}]
DRAIN_HEALTH = [{"modify": "health", "value": "health - 0.4"}]

_HEAD = {"type": "q", "hidden": [8], "activation": "relu", "layer_norm": True, "dropout": 0.0}
_LSTM = {"type": "lstm", "hidden_size": 8, "num_layers": 1, "dropout": 0.0}


def _token_set(slot_identity: str) -> dict[str, Any]:
    return {
        "type": "token_set",
        "token_embed_dim": 8,
        "slot_identity": slot_identity,
        "row_encoder": {"mode": "interaction_mlp", "hidden_width": 8},
        "aggregator": {"type": "mean"},
    }


_FLAT = {"type": "flat_mlp", "hidden": [8], "activation": "relu", "dropout": 0.0, "layer_norm": False}

#: Brain name -> (encoder, memory).
BRAINS: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
    "flat": (_FLAT, {"type": "none"}),
    "none": (_token_set("none"), {"type": "none"}),
    "learned": (_token_set("learned"), {"type": "none"}),
    "none_recurrent": (_token_set("none"), _LSTM),
    "learned_recurrent": (_token_set("learned"), _LSTM),
}
FEEDFORWARD = ("flat", "none", "learned")


def _item_type(type_id: str, profile: str, **fields: Any) -> dict[str, Any]:
    """An item type that restores energy on use; ``fields`` replace any authored field."""
    declared: dict[str, Any] = {
        "id": type_id,
        "name": type_id.capitalize(),
        "icon": "x",
        "description": f"type {type_id}",
        "exclusive": True,
        "item_profile": profile,
        "duration": None,
        "cooldown": None,
        "interactions": {
            "local_commands": [],
            "inventory_commands": [],
            "on_pickup": [],
            "on_use": RESTORE_ENERGY,
            "on_drop": [],
        },
    }
    interactions = {name: fields.pop(name) for name in tuple(fields) if name in declared["interactions"]}
    declared["interactions"].update(interactions)
    declared.update(fields)
    return declared


def _item_variable(name: str, profile: str, *, exposed: bool, high: float) -> dict[str, Any]:
    declared: dict[str, Any] = {
        "id": name,
        "expression": None,
        "readable_by": ["engine", "agent"],
        "writable_by": ["engine"],
        "scope": "item",
        "type": "scalar",
        "lifetime": "episode",
        "exposed_to": [],
        "item_profile": profile,
        "initial_value": 100.0,
        "bounds": None,
    }
    if exposed:
        declared.update(
            semantic_type="custom",
            exposed_to=["agent"],
            normalization={"kind": "minmax", "min": 0.0, "max": high, "clip": True},
        )
    return declared


def _pack(
    tmp_path: Path,
    brain: str,
    alpha: dict[str, Any],
    beta: dict[str, Any],
    *,
    exposed: dict[str, float],
    traits: dict[str, list[str]],
) -> Path:
    """Write the two-type pack. ``exposed`` maps a profile to the upper end of the normalization
    range of the one variable (``charge``) it exposes; a profile it leaves out exposes nothing."""
    pack = tmp_path / "pack"
    shutil.copytree(ITEMS_SMOKE, pack, ignore=shutil.ignore_patterns(".compiled"))
    catalog = {"items": {"version": "1.0", "item_types": [alpha, beta], "max_items_per_agent": 3, "max_items_in_world": 10}}
    (pack / "items.yaml").write_text(yaml.safe_dump(catalog, sort_keys=False))

    variables = yaml.safe_load((pack / "variables.yaml").read_text())
    declarations = [declared for declared in variables["variables"]["declarations"] if declared["scope"] != "item"]
    for declared in declarations:
        # As shipped, energy and health are twins, which a feedforward set brain under `none` refuses.
        if declared["id"] == "health":
            declared["initial_value"] = 0.25
    profiles = sorted({alpha["item_profile"], beta["item_profile"]})
    for profile in profiles:
        # The pack's item-scope effects read `item.condition` on every profile.
        declarations.append(_item_variable("condition", profile, exposed=False, high=100.0))
        if profile in exposed:
            declarations.append(_item_variable("charge", profile, exposed=True, high=exposed[profile]))
    variables["variables"].update(item_profiles=profiles, declarations=declarations, traits=traits)
    (pack / "variables.yaml").write_text(yaml.safe_dump(variables, sort_keys=False))

    level = pack / "levels" / LEVEL
    rules = [
        {
            "item_type": item_type["id"],
            "max_total": None,
            "when": None,
            "spawn_count": 1,
            "placement": {"mode": "random"},
            "schedule": None,
        }
        for item_type in (alpha, beta)
    ]
    (level / "items.yaml").write_text(yaml.safe_dump({"items_appearance": {"version": "1.0", "items": rules}}, sort_keys=False))

    encoder, memory = BRAINS[brain]
    document = {"brain": {"description": "aliased item types fixture", "encoder": encoder, "memory": memory, "head": _HEAD}}
    (pack / "brain.yaml").write_text(yaml.safe_dump(document, sort_keys=False))
    if memory["type"] == "lstm":
        recurrent = yaml.safe_load(RECURRENT_LEARNER.read_text())["learner"]
        learner = yaml.safe_load((level / "learner.yaml").read_text())
        learner["learner"].update(replay=recurrent["replay"], update=recurrent["update"])
        learner["learner"]["replay"].update(capacity=1000, batch_size=8, min_size=16)
        (level / "learner.yaml").write_text(yaml.safe_dump(learner, sort_keys=False))
    return pack


def _compile(pack: Path) -> CompiledUniverse:
    return UniverseCompiler().compile(pack, use_cache=False, write_cache=False)


def _reports(pack: Path) -> tuple[AliasedItemTypesReport, ...]:
    return check(_compile(pack), level_name=LEVEL, ticks=1, seed=0).aliased_item_types


@pytest.mark.parametrize("brain", FEEDFORWARD)
def test_two_types_on_one_profile_with_different_on_use_are_reported(tmp_path, brain):
    """Types that share a profile publish the same rows, whatever the profile exposes."""
    pack = _pack(
        tmp_path,
        brain,
        _item_type("alpha", "shared"),
        _item_type("beta", "shared", on_use=DRAIN_HEALTH),
        exposed={"shared": 100.0},
        traits={},
    )

    assert _reports(pack) == (
        AliasedItemTypesReport(("alpha", "beta"), ("on_use",), ("shared", "shared"), "shared_profile", brain != "flat"),
    )


@pytest.mark.parametrize("brain", FEEDFORWARD)
def test_two_types_on_profiles_that_expose_nothing_are_reported(tmp_path, brain):
    pack = _pack(tmp_path, brain, _item_type("alpha", "first"), _item_type("beta", "second", on_use=DRAIN_HEALTH), exposed={}, traits={})

    assert _reports(pack) == (
        AliasedItemTypesReport(("alpha", "beta"), ("on_use",), ("first", "second"), "nothing_exposed", brain != "flat"),
    )


@pytest.mark.parametrize("brain", FEEDFORWARD)
def test_types_that_differ_only_in_id_name_icon_and_description_are_not_reported(tmp_path, brain):
    """The same commands and timers under two labels: acting on either does the same thing."""
    pack = _pack(
        tmp_path,
        brain,
        _item_type("alpha", "shared", name="Red potion", icon="r", description="The red one"),
        _item_type("beta", "shared", name="Blue potion", icon="b", description="The blue one"),
        exposed={},
        traits={},
    )

    assert _reports(pack) == ()


def test_a_respelled_expression_is_not_a_difference(tmp_path):
    """What a type does is compared as checked expression trees, not as authored text."""
    respelled = [{"modify": "energy", "value": "energy+0.3"}]
    pack = _pack(tmp_path, "flat", _item_type("alpha", "shared"), _item_type("beta", "shared", on_use=respelled), exposed={}, traits={})

    assert _reports(pack) == ()


@pytest.mark.parametrize("brain", FEEDFORWARD)
def test_a_variable_one_profile_exposes_separates_the_types(tmp_path, brain):
    """A row only one type's items publish: by position (flat), by key (learned), by presence (none)."""
    pack = _pack(
        tmp_path,
        brain,
        _item_type("alpha", "first"),
        _item_type("beta", "second", on_use=DRAIN_HEALTH),
        exposed={"first": 100.0},
        traits={},
    )

    assert _reports(pack) == ()


def test_variables_with_different_descriptors_separate_the_profiles_under_none(tmp_path):
    pack = _pack(
        tmp_path,
        "none",
        _item_type("alpha", "first"),
        _item_type("beta", "second", on_use=DRAIN_HEALTH),
        exposed={"first": 100.0, "second": 200.0},
        traits={},
    )

    assert _reports(pack) == ()


@pytest.mark.parametrize("brain", ["flat", "learned", "learned_recurrent"])
def test_variables_with_equal_descriptors_separate_the_profiles_by_position_or_by_key(tmp_path, brain):
    """Equal in every declared parameter: flat_mlp reads each row at its own position, and a
    learned embedding is keyed by the declaration."""
    pack = _pack(
        tmp_path,
        brain,
        _item_type("alpha", "first"),
        _item_type("beta", "second", on_use=DRAIN_HEALTH),
        exposed={"first": 100.0, "second": 100.0},
        traits={},
    )

    assert _reports(pack) == ()


def test_variables_with_equal_descriptors_alias_the_profiles_under_none(tmp_path):
    """Under ``none`` the two profiles' rows are the same token. A recurrent brain compiles them,
    stamped ``history_only``; the item types behind them are reported."""
    pack = _pack(
        tmp_path,
        "none_recurrent",
        _item_type("alpha", "first"),
        _item_type("beta", "second", on_use=DRAIN_HEALTH),
        exposed={"first": 100.0, "second": 100.0},
        traits={},
    )

    assert [degradation.kind for degradation in _compile(pack).get_level(LEVEL).binding_degradations] == ["history_only"]
    assert _reports(pack) == (AliasedItemTypesReport(("alpha", "beta"), ("on_use",), ("first", "second"), "equal_rows", True),)


def test_a_trait_on_one_profiles_variable_separates_the_profiles_under_none(tmp_path):
    """A variable's token carries its traits, so equal descriptors with different traits are two tokens."""
    pack = _pack(
        tmp_path,
        "none_recurrent",
        _item_type("alpha", "first"),
        _item_type("beta", "second", on_use=DRAIN_HEALTH),
        exposed={"first": 100.0, "second": 100.0},
        traits={"restores": ["first:charge"]},
    )

    assert _reports(pack) == ()


@pytest.mark.parametrize(
    "field, value",
    [
        ("exclusive", False),
        ("duration", 20),
        ("cooldown", 5),
        ("on_pickup", RESTORE_ENERGY),
        ("on_drop", RESTORE_ENERGY),
        ("local_commands", [{"name": "SHAKE", "description": None, "effects": RESTORE_ENERGY}]),
        ("inventory_commands", [{"name": "SHAKE", "description": None, "effects": RESTORE_ENERGY}]),
    ],
)
def test_each_part_of_what_a_type_does_is_compared(tmp_path, field, value):
    """``exclusive``, the two timers, each hook and each custom verb: one difference is enough, and
    the report names it."""
    pack = _pack(tmp_path, "flat", _item_type("alpha", "shared"), _item_type("beta", "shared", **{field: value}), exposed={}, traits={})

    assert [report.differs for report in _reports(pack)] == [(field,)]


def test_the_report_text_for_a_flat_brain():
    report = AliasedItemTypesReport(("apple", "coin"), ("on_pickup", "on_use"), ("food", "currency"), "nothing_exposed", False)

    assert report.text == (
        "Aliased item types: apple, coin differ in what they do (on_pickup, on_use), and this brain's observation cannot "
        "tell them apart: an item token carries no type, and neither item profile (food, currency) exposes a variable. "
        "Custom-verb action names are per type, so the action mask may still separate them where either declares one. "
        "On flat_mlp, an exposed variable on a profile only one of them uses separates them by row position."
    )


def test_the_report_text_for_a_set_brain_says_an_exposed_variable_separates_by_presence_only():
    shared = AliasedItemTypesReport(("alpha", "beta"), ("duration", "on_use"), ("shared", "shared"), "shared_profile", True)
    equal = AliasedItemTypesReport(("alpha", "beta"), ("on_use",), ("first", "second"), "equal_rows", True)

    assert shared.text == (
        "Aliased item types: alpha, beta differ in what they do (duration, on_use), and this brain's observation cannot "
        "tell them apart: an item token carries no type, and both use item profile shared. "
        "Custom-verb action names are per type, so the action mask may still separate them where either declares one. "
        "On a set brain, an exposed variable separates them by row presence only: set brains did not learn to bind such a "
        "row to its item with today's slot coordinate (measured in docs/design/item-identity-review.md, sections 2.3 and "
        "2.4)."
    )
    assert "item profiles first, second expose variables equal in every declared parameter and trait" in equal.text


def test_check_prints_the_report_for_the_shipped_items_pack_and_compile_does_not(capsys):
    """``items_smoke`` ships three types on a flat brain. ``apple`` and ``coin`` use profiles that
    expose nothing; ``medkit``'s profile exposes ``durability``. The report changes neither the
    exit code of ``check`` nor anything ``compile`` or ``validate`` says."""
    expected = AliasedItemTypesReport(("apple", "coin"), ("on_pickup", "on_use"), ("food", "currency"), "nothing_exposed", False)

    assert main(["check", str(ITEMS_SMOKE), "--level", LEVEL, "--ticks", "2", "--seed", "0"]) == 0
    reported = [line for line in capsys.readouterr().out.splitlines() if line.startswith("Aliased item types")]
    assert reported == [expected.text]

    assert main(["validate", str(ITEMS_SMOKE)]) == 0
    assert main(["compile", str(ITEMS_SMOKE), "--no-cache"]) == 0
    captured = capsys.readouterr()
    assert "Aliased item types" not in captured.out + captured.err


def test_the_report_is_not_stored_on_the_compiled_level():
    """No advisory and no stamp: the compiled level of a reported pack carries neither."""
    level = _compile(ITEMS_SMOKE).get_level(LEVEL)

    assert level.token_advisories == ()
    assert level.binding_degradations == ()
