"""The public authoring queries agree with the declaration registry and compiler."""

import json
import shutil
from pathlib import Path

import pytest
import yaml

from tests.test_townlet.helpers.group_declarations import agent_members
from townlet.universe.authoring import expression_symbols, family_schema
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError
from townlet.universe.families import FAMILIES

ITEMS = Path("configs/test/items_smoke")
LEVEL = "L0_smoke"


def test_family_schemas_follow_the_registry_and_keep_references_local():
    for family in FAMILIES:
        record = family_schema(family.key)
        assert record["wrapper"] == family.key
        assert record["scope"] == family.scope.name.lower()
        assert record["required"] is family.required
        assert (record["catalog"] is None) == (family.merge is None)
        assert json.loads(json.dumps(record)) == record
        payload = record["payload"]
        pending = [payload]
        while pending:
            node = pending.pop()
            if isinstance(node, dict):
                if "$ref" in node:
                    prefix, definition = node["$ref"].rsplit("/", 1)
                    assert prefix == "#/$defs"
                    assert definition in payload["$defs"]
                pending.extend(node.values())
            elif isinstance(node, list):
                pending.extend(node)
        # A client may annotate a local schema without changing another response.
        payload.clear()
        assert family_schema(family.key)["payload"]


def test_schema_query_uses_the_current_registrations(monkeypatch):
    from dataclasses import replace

    from townlet.universe import families

    template = next(record for record in families.FAMILIES if record.key == "items")
    extension = replace(template, key="supplies")
    monkeypatch.setattr(families, "FAMILIES", (*families.FAMILIES, extension))
    assert family_schema("supplies") == dict(family_schema("items"), wrapper="supplies")


def test_payload_schemas_never_add_a_second_wrapper_or_offer_compiler_products():
    record = family_schema("experiment")
    assert record["scope"] == "pack" and record["catalog"] is None
    payload = record["payload"]
    root = payload["$defs"][payload["$ref"].split("/")[-1]]
    assert "experiment_name" in root["required"]
    assert "experiment" not in root["properties"]
    items = family_schema("items")
    assert items["catalog"]["lists"] == ["actions", "item_types"]
    assert "item_types" in items["payload"]["required"]
    assert "items" not in items["payload"]["properties"]
    assert "when_ast" not in json.dumps(family_schema("items_appearance")["payload"])
    assert family_schema("level")["scope"] == "level"
    assert family_schema("brain")["scope"] == "pack_replaceable_per_level"
    arena = family_schema("arena")
    assert arena["scope"] == "level_with_pack_default"
    # The authored map alternative lowers to grid axes before validation.
    layout = arena["payload"]
    alternatives = [layout["$defs"][ref["$ref"].split("/")[-1]] for ref in layout["anyOf"]]
    assert {field for option in alternatives for field in option["required"]} >= {"axes", "bounds", "map"}
    with pytest.raises(ValueError, match="unknown_family"):
        family_schema("unknown_family")


@pytest.mark.parametrize(
    ("context", "owner", "expected", "excluded"),
    [
        ("global_expression", None, {"tick": "float"}, {"energy", "item.condition", "agent_id"}),
        ("agent_expression", None, {"energy": "float", "has_food": "bool"}, {"agent_id", "item.condition"}),
        ("terminal", None, {"energy": "float"}, {"intensity", "item.condition", "agent_id"}),
        ("rule", None, {"agent_id": "int"}, {"intensity", "item.freshness"}),
        ("item_hook", "apple", {"item.freshness": "float", "item.condition": "float"}, {"item.durability", "intensity"}),
        ("item_hook", "medkit", {"item.durability": "float"}, {"item.freshness", "intensity"}),
        (
            "effect_hook",
            "wear_and_tear",
            {"item.condition": "float", "intensity": "float", "elapsed_ticks": "float", "duration_remaining": "float"},
            {"item.freshness", "item.durability"},
        ),
        (
            "effect_duration",
            "wear_and_tear",
            {"item.condition": "float", "intensity": "float"},
            {"item.freshness", "item.durability", "elapsed_ticks", "duration_remaining"},
        ),
    ],
)
def test_expression_symbols_are_reads_for_the_chosen_site(context, owner, expected, excluded):
    symbols = expression_symbols(ITEMS, level=LEVEL, context=context, owner=owner)
    assert expected.items() <= symbols.items()
    assert symbols.keys().isdisjoint(excluded)


@pytest.mark.parametrize(
    ("context", "owner", "target", "valid", "invalid"),
    [
        ("global_expression", None, "variables.yaml", "tick", "energy"),
        ("terminal", None, "levels/L0_smoke/terminals.yaml", "energy", "agent_id"),
        ("item_hook", "apple", "items.yaml", "item.freshness", "item.durability"),
        ("effect_duration", "wear_and_tear", "effects.yaml", "intensity", "duration_remaining"),
    ],
)
def test_symbol_completion_matches_actual_expression_acceptance(tmp_path, context, owner, target, valid, invalid):
    pack = tmp_path / "author"
    shutil.copytree(ITEMS, pack, ignore=shutil.ignore_patterns(".compiled"))
    file = pack / target
    for symbol in (valid, invalid):
        document = yaml.safe_load((ITEMS / target).read_text())
        if context == "global_expression":
            document["variables"]["declarations"].append(
                {
                    "id": "copy_tick",
                    "type": "scalar",
                    "lifetime": "episode",
                    "readable_by": ["engine"],
                    "writable_by": ["engine"],
                    "exposed_to": [],
                    "initial_value": 0.0,
                    "bounds": None,
                    "expression": symbol,
                }
            )
        elif context == "effect_duration":
            effect = next(effect for effect in document["effects"]["effect_definitions"] if effect["id"] == owner)
            effect["duration"] = symbol
        elif context == "terminal":
            document["terminals"]["conditions"][0]["when"] = f"{symbol} <= 0.0"
        else:
            document["items"]["item_types"][0]["programs"]["use"][0]["value"] = symbol
        file.write_text(yaml.safe_dump(document, sort_keys=False))
        # An invalid expression under edit should not prevent name lookup.
        symbols = expression_symbols(pack, level=LEVEL, context=context, owner=owner)
        if symbol == valid:
            assert symbols[symbol] == "float"
            UniverseCompiler().compile(pack, use_cache=False)
        else:
            assert symbol not in symbols
            with pytest.raises(CompilationError) as refusal:
                UniverseCompiler().compile(pack, use_cache=False)
            assert symbol in str(refusal.value)
    assert not (pack / ".compiled").exists()


@pytest.mark.parametrize(
    ("context", "owner"),
    [
        ("other", None),
        ("item_hook", None),
        ("item_hook", "absent"),
        ("effect_hook", None),
        ("effect_hook", "absent"),
        ("effect_duration", None),
        ("effect_duration", "absent"),
        ("terminal", "apple"),
    ],
)
def test_symbol_query_never_guesses_an_owner_or_level(context, owner):
    with pytest.raises(ValueError):
        expression_symbols(ITEMS, level=LEVEL, context=context, owner=owner)
    with pytest.raises(ValueError, match="missing"):
        expression_symbols(ITEMS, level="missing", context="terminal", owner=None)


def test_missing_item_group_reports_the_binding_location(tmp_path):
    pack = Path(shutil.copytree(ITEMS, tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled")))
    path = pack / "items.yaml"
    items = yaml.safe_load(path.read_text())
    behavior = {**items["items"]["item_types"][0], "id": "missing"}
    items["items"]["item_types"].append(behavior)
    path.write_text(yaml.safe_dump(items, sort_keys=False))
    with pytest.raises(CompilationError) as bad_binding:
        expression_symbols(pack, level=LEVEL, context="item_hook", owner="apple")
    with pytest.raises(CompilationError) as refusal:
        UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
    assert bad_binding.value.issues == refusal.value.issues
    assert bad_binding.value.issues[0].location.startswith(str(path) + ":")


def test_symbol_query_respects_consumer_timing_and_transitive_reads(tmp_path):
    pack = Path(shutil.copytree(ITEMS, tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled")))
    path = pack / "groups.yaml"
    data = yaml.safe_load(path.read_text())
    for name, source, lifetime in [
        ("trend", "delta(energy)", "tick"),
        ("derived", "trend * 2.0", "episode"),
        ("stored", "delta(health)", "episode"),
        ("pure", "energy + 1.0", "tick"),
    ]:
        agent_members(data).append(
            dict(
                id=name,
                type="scalar",
                lifetime=lifetime,
                readable_by=["engine"],
                writable_by=["engine"],
                exposed_to=[],
                initial_value=0.0,
                bounds=None,
                expression=source,
            )
        )
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
    for context, owner in [
        ("item_hook", "apple"),
        ("effect_hook", "wear_and_tear"),
        ("effect_duration", "wear_and_tear"),
        ("action_write", None),
        ("rule", None),
        ("action_command", None),
        ("spawn_predicate", None),
        ("affordance_command", None),
    ]:
        options = expression_symbols(pack, level=LEVEL, context=context, owner=owner)
        assert {"trend", "derived"}.isdisjoint(options), context
        assert {"pure", "stored"} <= options.keys(), context
    for context in ("terminal", "affordance_predicate", "action_predicate"):
        assert {"trend", "derived"} <= expression_symbols(pack, level=LEVEL, context=context, owner=None).keys()
    affordance = pack / "levels" / LEVEL / "affordances.yaml"
    original = affordance.read_text()
    for field in ("available_when", "requires"):
        changed = original.replace(f'{field}: "true"', f'{field}: "trend > 0.0"', 1)
        assert changed != original
        affordance.write_text(changed)
        UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
    affordance.write_text(original.replace("value: energy + 0.3", "value: trend", 1))
    with pytest.raises(CompilationError, match="tick-lifetime"):
        UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
    affordance.write_text(original)
    item = pack / "items.yaml"
    for operand in ("trend", "derived", "stored", "pure"):
        item.write_text((ITEMS / "items.yaml").read_text().replace("value: energy + 0.3", "value: " + operand))
        if operand in {"trend", "derived"}:
            with pytest.raises(CompilationError, match="tick-lifetime"):
                UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
        else:
            UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
