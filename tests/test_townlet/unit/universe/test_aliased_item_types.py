"""Item types that act differently and that a level's brain observes as the same.

An item type declares its named programs, duration and cooldown. An observed group supplies a selector. Interchangeable
groups can still differ through exposed member rows. ``check`` reports each
pair of catalogued types that differ in what they do and that the brain cannot tell apart. It is
a report. The compiler warns without adding observations or changing the model.

Every fixture is a test-local copy of ``configs/test/items_smoke`` with two item types, ``alpha``
and ``beta``, and the brain under test:

- ``flat``: a ``flat_mlp`` encoder, which reads rows by position;
- ``none``: a binding set encoder under ``slot_identity: none``, which reads a variable's row by
  its declared parameters and traits;
- ``learned``: the same encoder under ``slot_identity: learned``, which also keys a variable's row
  by its declaration;
- ``none_recurrent``, ``learned_recurrent``: the same two with an LSTM. Only a recurrent brain
  compiles two groups whose exposed variables are equal under ``none`` (stamped
  ``history_only``); a feedforward one refuses them as twins.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.test_townlet.helpers.group_declarations import agent_members, group
from townlet.universe.__main__ import main
from townlet.universe.authoring import compile_result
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
        "item_join": "coordinates",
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


def _item_type(type_id: str, *, use: list[dict] = RESTORE_ENERGY, **fields: Any) -> dict[str, Any]:
    """Keep the smoke pack's actions and change only the named programs under test."""
    programs = {
        "take": [{"insert": "item", "into": "bag", "slot": None}, {"attach": "item", "to": "target"}],
        "use": use,
        "release": [{"discard": "item", "from": "bag"}, {"place": "item", "position": "target"}],
    }
    programs.update(fields.pop("programs", {}))
    return {
        "id": type_id,
        "name": type_id.capitalize(),
        "icon": "x",
        "description": f"type {type_id}",
        "duration": None,
        "cooldown": None,
        "programs": programs,
        **fields,
    }


def _item_variable(name: str, *, exposed: bool, high: float) -> dict[str, Any]:
    declared: dict[str, Any] = {
        "id": name,
        "expression": None,
        "readable_by": ["engine", "agent"],
        "writable_by": ["engine"],
        "type": "scalar",
        "lifetime": "episode",
        "exposed_to": [],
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
    observed: tuple[str, ...] = (),
    group_traits: dict[str, list[str]] | None = None,
) -> Path:
    """Write the two-type pack. ``exposed`` maps a group to the upper end of the normalization
    range of the one variable (``charge``) it exposes; a group it leaves out exposes nothing."""
    pack = tmp_path / "pack"
    shutil.copytree(ITEMS_SMOKE, pack, ignore=shutil.ignore_patterns(".compiled"))
    catalog = yaml.safe_load((pack / "items.yaml").read_text())
    catalog["items"]["item_types"] = [alpha, beta]
    (pack / "items.yaml").write_text(yaml.safe_dump(catalog, sort_keys=False))

    path = pack / "groups.yaml"
    doc = yaml.safe_load(path.read_text())
    for declared in agent_members(doc):
        if declared["id"] == "health":
            declared["initial_value"] = 0.25
        if declared["type"] == "collection":
            declared["holds"] = ["alpha", "beta"]
    groups = doc["groups"]
    groups["groups"] = [g for g in groups["groups"] if g["kind"] != "item"]
    for name in ("alpha", "beta"):
        # The pack's item effects read item.condition on every group.
        members = [_item_variable("condition", exposed=False, high=100.0)]
        if name in exposed:
            members.append(_item_variable("charge", exposed=True, high=exposed[name]))
        mode = "observed" if name in observed else "interchangeable"
        groups["groups"].append(group(name, "item", members, capacity=13, identity=mode))
    groups["member_traits"] = traits
    groups["traits"] = {} if group_traits is None else group_traits
    path.write_text(yaml.safe_dump(doc, sort_keys=False))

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
    document = {
        "brain": {"reward": "reward", "description": "aliased item types fixture", "encoder": encoder, "memory": memory, "head": _HEAD}
    }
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


@pytest.mark.parametrize("brain", ("flat", "learned", "learned_recurrent", "none"))
@pytest.mark.parametrize("observed", [("alpha",), ("alpha", "beta")])
def test_selector_or_traits_separate_groups_even_without_members(tmp_path, brain, observed):
    traits = {"red": ["alpha"]} if brain == "none" else {}
    pack = _pack(
        tmp_path,
        brain,
        _item_type("alpha"),
        _item_type("beta", use=DRAIN_HEALTH),
        exposed={},
        traits={},
        observed=observed,
        group_traits=traits,
    )
    assert _reports(pack) == ()


def test_recurrent_none_reports_equal_group_signatures_even_if_observed(tmp_path):
    pack = _pack(
        tmp_path,
        "none_recurrent",
        _item_type("alpha"),
        _item_type("beta", use=DRAIN_HEALTH),
        exposed={},
        traits={},
        observed=("alpha", "beta"),
        group_traits={"red": ["alpha", "beta"]},
    )
    (report,) = _reports(pack)
    assert report.types == ("alpha", "beta")
    assert "both interchangeable" not in report.text


@pytest.mark.parametrize("brain", FEEDFORWARD)
def test_two_types_on_groups_that_expose_nothing_are_reported(tmp_path, brain):
    pack = _pack(tmp_path, brain, _item_type("alpha"), _item_type("beta", use=DRAIN_HEALTH), exposed={}, traits={})

    assert _reports(pack) == (AliasedItemTypesReport(("alpha", "beta"), ("programs",), "nothing_exposed", brain != "flat", True),)

    for mode in ("off", "read_write", "read"):
        result = compile_result(pack, cache=mode)
        assert result.universe is not None
        (notice,) = [d for d in result.diagnostics if d.code == "ITEM_TYPES_ALIASED"]
        assert notice.severity == "warning"
        assert all(text in notice.message for text in (LEVEL, "alpha", "beta", "programs"))
        assert notice.location.startswith(str(pack / "items.yaml") + ":")


@pytest.mark.parametrize("brain", FEEDFORWARD)
def test_types_that_differ_only_in_id_name_icon_and_description_are_not_reported(tmp_path, brain):
    """The same commands and timers under two labels: acting on either does the same thing."""
    pack = _pack(
        tmp_path,
        brain,
        _item_type("alpha", name="Red potion", icon="r", description="The red one"),
        _item_type("beta", name="Blue potion", icon="b", description="The blue one"),
        exposed={},
        traits={},
    )

    assert _reports(pack) == ()


def test_a_respelled_expression_is_not_a_difference(tmp_path):
    """What a type does is compared as checked expression trees, not as authored text."""
    respelled = [{"modify": "energy", "value": "energy+0.3"}]
    pack = _pack(tmp_path, "flat", _item_type("alpha"), _item_type("beta", use=respelled), exposed={}, traits={})

    assert _reports(pack) == ()


@pytest.mark.parametrize("brain", FEEDFORWARD)
def test_a_variable_one_group_exposes_separates_the_types(tmp_path, brain):
    """A row only one type's items publish: by position (flat), by key (learned), by presence (none)."""
    pack = _pack(
        tmp_path,
        brain,
        _item_type("alpha"),
        _item_type("beta", use=DRAIN_HEALTH),
        exposed={"alpha": 100.0},
        traits={},
    )

    assert _reports(pack) == ()


def test_variables_with_different_descriptors_separate_the_groups_under_none(tmp_path):
    pack = _pack(
        tmp_path,
        "none",
        _item_type("alpha"),
        _item_type("beta", use=DRAIN_HEALTH),
        exposed={"alpha": 100.0, "beta": 200.0},
        traits={},
    )

    assert _reports(pack) == ()


@pytest.mark.parametrize("brain", ["flat", "learned", "learned_recurrent"])
def test_variables_with_equal_descriptors_separate_the_groups_by_position_or_by_key(tmp_path, brain):
    """Equal in every declared parameter: flat_mlp reads each row at its own position, and a
    learned embedding is keyed by the declaration."""
    pack = _pack(
        tmp_path,
        brain,
        _item_type("alpha"),
        _item_type("beta", use=DRAIN_HEALTH),
        exposed={"alpha": 100.0, "beta": 100.0},
        traits={},
    )

    assert _reports(pack) == ()


def test_variables_with_equal_descriptors_alias_the_groups_under_none(tmp_path):
    """Under ``none`` the two groups' rows are the same token. A recurrent brain compiles them,
    stamped ``history_only``; the item types behind them are reported."""
    pack = _pack(
        tmp_path,
        "none_recurrent",
        _item_type("alpha"),
        _item_type("beta", use=DRAIN_HEALTH),
        exposed={"alpha": 100.0, "beta": 100.0},
        traits={},
    )

    assert [degradation.kind for degradation in _compile(pack).get_level(LEVEL).binding_degradations] == ["history_only"]
    assert _reports(pack) == (AliasedItemTypesReport(("alpha", "beta"), ("programs",), "equal_rows", True, True),)


def test_a_trait_on_one_groups_variable_separates_the_groups_under_none(tmp_path):
    """A variable's token carries its traits, so equal descriptors with different traits are two tokens."""
    pack = _pack(
        tmp_path,
        "none_recurrent",
        _item_type("alpha"),
        _item_type("beta", use=DRAIN_HEALTH),
        exposed={"alpha": 100.0, "beta": 100.0},
        traits={"restores": ["alpha:charge"]},
    )

    assert _reports(pack) == ()


@pytest.mark.parametrize(
    "field, value",
    [
        ("duration", 20),
        ("cooldown", 5),
        ("programs", {"take": [{"insert": "item", "into": "bag", "slot": None}]}),
        ("programs", {"release": RESTORE_ENERGY}),
        ("programs", {"shake": RESTORE_ENERGY}),
        ("programs", {"shake": []}),
    ],
)
def test_each_part_of_what_a_type_does_is_compared(tmp_path, field, value):
    """Compare both lifecycle timers, placement edits and arbitrary program names."""
    pack = _pack(tmp_path, "flat", _item_type("alpha"), _item_type("beta", **{field: value}), exposed={}, traits={})

    assert [report.differs for report in _reports(pack)] == [(field,)]


def test_report_explains_separation_and_action_mask():
    flat = AliasedItemTypesReport(("apple", "coin"), ("programs",), "nothing_exposed", False, True)
    equal = AliasedItemTypesReport(("alpha", "beta"), ("programs",), "equal_rows", True, True)
    assert "neither group exposes a member" in flat.text
    assert "action mask" in flat.text and "flat_mlp" in flat.text
    assert "both interchangeable" in flat.text and "row position" in flat.text
    assert "equal member signatures and traits" in equal.text
    assert "item_join" in equal.text and "identity: observed" in equal.text


def test_check_and_compilation_report_the_same_alias_for_the_shipped_items_pack(capsys):
    """``items_smoke`` ships three types on a flat brain. ``apple`` and ``coin`` use groups that
    expose nothing. The report remains advisory on all three paths."""
    expected = AliasedItemTypesReport(("apple", "coin"), ("programs",), "nothing_exposed", False, True)

    assert main(["check", str(ITEMS_SMOKE), "--level", LEVEL, "--ticks", "2", "--seed", "0"]) == 0
    reported = [line for line in capsys.readouterr().out.splitlines() if line.startswith("Aliased item types")]
    assert reported == [expected.text]

    assert main(["validate", str(ITEMS_SMOKE)]) == 0
    assert main(["compile", str(ITEMS_SMOKE), "--no-cache"]) == 0
    captured = capsys.readouterr()
    assert captured.out.count(expected.text) == 2
    assert captured.out.count("ITEM_TYPES_ALIASED") == 2


def test_the_report_is_not_stored_on_the_compiled_level():
    """An alias advisory is derived from compiled bindings. It needs no additional stamp."""
    level = _compile(ITEMS_SMOKE).get_level(LEVEL)

    assert level.token_advisories == ()
    assert level.binding_degradations == ()
