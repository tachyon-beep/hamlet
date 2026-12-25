"""The public authoring queries agree with the declaration registry and compiler."""

import json
import shutil
from pathlib import Path

import pytest
import yaml

from tests.test_townlet.helpers.group_declarations import agent_members
from tests.test_townlet.helpers.offer_pack import OFFER_LEVEL, offer_pack
from townlet.universe.authoring import compile_result, expression_symbols, family_schema
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError
from townlet.universe.families import FAMILIES

ITEMS = Path("configs/test/items_smoke")
LEVEL = "L0_smoke"


@pytest.mark.parametrize("invalid", [True, False, 1.0, "1"])
def test_run_and_episode_integers_refuse_implicit_conversion(tmp_path, invalid):
    pack = Path(shutil.copytree(ITEMS, tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled")))
    level = pack / "levels" / LEVEL
    fields = {
        "run": ("identity", ("seed", "worlds", "episodes")),
        "level": ("episode", ("time_limit",)),
    }
    expected = set()
    for family, (group, names) in fields.items():
        path = level / f"{family}.yaml"
        data = yaml.safe_load(path.read_text())
        schema = family_schema(family)["payload"]
        ref = schema["properties"][group]["$ref"].split("/")[-1]
        for name in names:
            assert schema["$defs"][ref]["properties"][name]["type"] == "integer"
            expected.add(f"levels/{LEVEL}/{family}:{group}.{name}")
            data[family][group][name] = invalid
        path.write_text(yaml.safe_dump(data))
    result = compile_result(pack, cache="off")
    assert result.universe is None
    assert len(result.diagnostics) == len(expected)
    assert {issue.field_path for issue in result.diagnostics} == expected
    assert all("integer" in issue.message and issue.location for issue in result.diagnostics)


def test_run_counts_must_fit_the_training_and_persistence_counters(tmp_path, monkeypatch):
    def refuse_expansion(count):
        pytest.fail(f"Expanded a roster of {count} worlds before rejecting the invalid counts")

    monkeypatch.setattr("townlet.config.run_config._training_roster", refuse_expansion)
    pack = shutil.copytree(ITEMS, tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    paths = ("run:identity.worlds", "run:identity.episodes", "level:episode.time_limit")
    for declaration in paths:
        family, nested = declaration.split(":")
        group, field = nested.split(".")
        path = pack / "levels" / LEVEL / f"{family}.yaml"
        data = yaml.safe_load(path.read_text())
        data[family][group][field] = 2**63
        path.write_text(yaml.safe_dump(data))
    result = compile_result(pack, cache="off")
    assert result.universe is None
    assert {issue.field_path for issue in result.diagnostics if issue.location} == {f"levels/{LEVEL}/{path}" for path in paths}


def test_same_line_errors_keep_distinct_source_columns_and_field_paths(tmp_path):
    pack = Path(shutil.copytree(ITEMS, tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled")))
    path = pack / "levels" / LEVEL / "run.yaml"
    line = "  identity: {seed: -1, worlds: -1, episodes: 10}"
    path.write_text("run:\n" + line + "\n  envelope:" + path.read_text().split("  envelope:")[1])
    result = compile_result(pack, cache="off")
    assert result.universe is None
    assert {(d.field_path, d.location, d.column) for d in result.diagnostics} == {
        (f"levels/{LEVEL}/run:identity.{key}", f"{path}:2", line.index(key) + 1) for key in ("seed", "worlds")
    }
    assert all("greater" in d.message for d in result.diagnostics)


def test_run_seed_boundary_is_the_same_in_source_and_launch(tmp_path):
    pack = Path(shutil.copytree(ITEMS, tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled")))
    path = pack / "levels" / LEVEL / "run.yaml"
    data = yaml.safe_load(path.read_text())
    data["run"]["identity"].update(seed=0, worlds=1, episodes=1)
    path.write_text(yaml.safe_dump(data))
    compiled = UniverseCompiler().compile(pack, use_cache=False)
    assert compiled.get_level(LEVEL).run.identity.seed == 0
    assert compiled.with_run_seed(LEVEL, 2**64 - 1).get_level(LEVEL).run.identity.seed == 2**64 - 1
    for seed in (False, True, -1, 2**64):
        with pytest.raises(ValueError, match="seed"):
            compiled.with_run_seed(LEVEL, seed)
    data["run"]["identity"]["seed"] = 2**64
    path.write_text(yaml.safe_dump(data))
    refused = compile_result(pack, cache="off")
    assert refused.universe is None
    assert refused.diagnostics[0].field_path == f"levels/{LEVEL}/run:identity.seed"


def test_inert_commands_point_to_each_unreachable_stage_in_the_authored_fragment(tmp_path):
    pack = offer_pack(tmp_path, spatial=False)
    target = pack / "levels" / OFFER_LEVEL / "affordances.yaml"
    catalog = yaml.safe_load(target.read_text())["affordances"]
    first, second = catalog["affordances"]
    for stage in ("on_completion", "per_tick"):
        second["interactions"][stage] = [{"modify": "money", "value": "10.0"}]
    broken = target.with_name("other.yaml")
    for index, (file, entry) in enumerate(((target, first), (broken, second))):
        fragment = {**catalog, "affordances": [entry], "fragment_order": {"affordances": index}}
        file.write_text(yaml.safe_dump({"affordances": fragment}, sort_keys=False))
    result = compile_result(pack, cache="off")
    assert result.universe is None
    assert {d.field_path for d in result.diagnostics} == {
        f"levels/{OFFER_LEVEL}/affordances:affordances[0].interactions.{stage}" for stage in ("per_tick", "on_completion")
    }
    for issue in result.diagnostics:
        line = next(i for i, text in enumerate(broken.read_text().splitlines(), 1) if text.strip() == issue.field_path.split(".")[-1] + ":")
        assert issue.location == f"{broken}:{line}" and "on_start" in issue.message


def test_a_later_action_is_valid_and_its_description_is_metadata(tmp_path):
    from townlet.universe.behavior_check import check

    pack = Path(shutil.copytree("configs/test/check_wait", tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled")))
    file = pack / "actions.yaml"
    data = yaml.safe_load(file.read_text())
    later = data["actions"]["custom_actions"][1]
    later["when"] = "tick >= 3.0"
    file.write_text(yaml.safe_dump(data))
    compiled = compile_result(pack, cache="off").universe
    assert compiled is not None
    assert "PAUSE" in check(compiled, level_name="L0_check", ticks=1, seed=7).never_legal
    assert "PAUSE" not in check(compiled, level_name="L0_check", ticks=5, seed=7).never_legal
    later["description"] = "Available after three ticks"
    file.write_text(yaml.safe_dump(data))
    edited = compile_result(pack, cache="off").universe
    assert edited.metadata.config_hash != compiled.metadata.config_hash
    assert edited.resume_hash_for_level("L0_check") == compiled.resume_hash_for_level("L0_check")
    assert edited.actions.actions.custom_actions[1].description == later["description"]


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


@pytest.mark.parametrize("slot,kind", [("encoder", "flat_mlp"), ("head", "q")])
def test_the_brain_schema_shows_a_stack_with_and_without_layers(slot, kind):
    payload = family_schema("brain")["payload"]
    pending, shapes = [payload["properties"][slot]], {}
    while pending:
        node = pending.pop()
        pending.extend(node.get("oneOf", ()))
        if "$ref" in node:
            shape = payload["$defs"][node["$ref"].split("/")[-1]]
            if shape["properties"]["type"]["const"] == kind:
                hidden = shape["properties"]["hidden"]
                shapes[hidden.get("minItems"), hidden.get("maxItems")] = set(shape["required"])
                assert set(shape["properties"]) == set(shape["required"]) and shape["additionalProperties"] is False
    assert shapes == {(1, None): {"type", "hidden", "activation", "dropout", "layer_norm"}, (None, 0): {"type", "hidden"}}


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
    assert root["required"] == ["version", "metadata"]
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
        ("global_expression", None, {"tick": "int"}, {"energy", "item.condition", "agent_id"}),
        ("agent_expression", None, {"energy": "float", "has_food": "bool"}, {"agent_id", "item.condition"}),
        ("terminal", None, {"energy": "float"}, {"intensity", "item.condition", "agent_id"}),
        ("rule", None, {"agent_id": "agent_ref"}, {"intensity", "item.freshness"}),
        ("item_hook", "apple", {"item.freshness": "float", "item.condition": "float"}, {"item.durability", "intensity"}),
        ("item_hook", "medkit", {"item.durability": "float"}, {"item.freshness", "intensity"}),
        (
            "effect_hook",
            "wear_and_tear",
            {"item.condition": "float", "intensity": "float", "elapsed_ticks": "int", "duration_remaining": "int"},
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
                    "type": "int",
                    "lifetime": "episode",
                    "readable_by": ["engine"],
                    "writable_by": ["engine"],
                    "exposed_to": [],
                    "initial_value": 0,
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
            assert symbols[symbol] == ("int" if context == "global_expression" else "float")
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
