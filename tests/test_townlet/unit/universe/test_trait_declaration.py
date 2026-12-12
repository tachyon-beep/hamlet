"""The `traits` mapping at the root of variables, effects and affordances.

Each family names its own roles, `traits: {role: [entity, ...]}`; `traits: {}` when it names none.
Every refusal is asserted in full, at the file and line of the offending entry.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from townlet.config.affordances_v2_config import AffordancesV2Config
from townlet.config.effects_config import EffectsConfig
from townlet.config.variables_config import VariablesConfig
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

REPO = Path(__file__).resolve().parents[4]
EFFECTS_PACK, EFFECTS_LEVEL = "configs/test/effect_twins", "L0_effects"
ITEMS_PACK, ITEMS_LEVEL = "configs/test/item_profile_rows", "L0_items"
FILES = {
    "variables": "variables.yaml",
    "effects": "effects.yaml",
    "affordances": f"levels/{EFFECTS_LEVEL}/affordances.yaml",
}


def _copy(tmp_path: Path, source: str) -> Path:
    pack = tmp_path / "pack"
    shutil.copytree(REPO / source, pack, ignore=shutil.ignore_patterns(".compiled"))
    return pack


def _set_traits(path: Path, text: str | None) -> int:
    """Replace the root's one-line `traits: {}` (None deletes it); return its line number."""
    lines = path.read_text().split("\n")
    (index,) = [i for i, line in enumerate(lines) if line.strip() == "traits: {}"]
    if text is None:
        del lines[index]
    else:
        indent = lines[index][: len(lines[index]) - len(lines[index].lstrip())]
        lines[index : index + 1] = [indent + line for line in text.split("\n")]
    path.write_text("\n".join(lines))
    return index + 1


def _compile(pack: Path, level: str):
    return UniverseCompiler().compile(pack, primary_level=level, use_cache=False)


def _issues(pack: Path, level: str) -> list[tuple[str | None, str, str | None]]:
    with pytest.raises(CompilationError) as exc:
        _compile(pack, level)
    return [(issue.code, issue.message, issue.location) for issue in exc.value.issues]


def _refusals(pack: Path, level: str, code: str) -> list[tuple[str, str | None]]:
    return [(message, location) for found, message, location in _issues(pack, level) if found == code]


@pytest.mark.parametrize("family", sorted(FILES))
def test_a_root_without_traits_is_refused_once_at_its_wrapper(tmp_path, family):
    pack = _copy(tmp_path, EFFECTS_PACK)
    path = pack / FILES[family]
    _set_traits(path, None)
    wrapper = path.read_text().split("\n").index(f"{family}:") + 1
    issues = _issues(pack, EFFECTS_LEVEL)
    assert [(code, message, location) for code, message, location in issues if "traits" in message] == [
        ("DECLARATION_MISSING", f"{family}.traits is required. Write traits: {{}} if this pack names none.", f"{path}:{wrapper}")
    ]


@pytest.mark.parametrize(
    "schema,payload",
    [
        (VariablesConfig, {"version": "1.0", "item_profiles": [], "declarations": []}),
        (EffectsConfig, {"version": "1.0", "effect_definitions": []}),
        (AffordancesV2Config, {"version": "1.0", "affordances": []}),
    ],
)
def test_the_root_field_has_no_default(schema, payload):
    with pytest.raises(ValidationError, match=r"traits\s+Field required"):
        schema.model_validate(payload)
    assert schema.model_validate({**payload, "traits": {}}).traits == {}


@pytest.mark.parametrize(
    "family,traits,expected",
    [
        (
            "variables",
            "{'vital ': [energy]}",
            "Trait 'vital ' in variables.traits is not an identifier ([A-Za-z_][A-Za-z0-9_]*).",
        ),
        (
            "variables",
            "{vital: []}",
            "Trait 'vital' in variables.traits lists no variables. List the variables that play it, or delete the trait.",
        ),
        ("variables", "{vital: [energy, energy]}", "Trait 'vital' in variables.traits lists 'energy' twice."),
        (
            "variables",
            "{vital: [enrgy]}",
            "Trait 'vital' in variables.traits names 'enrgy', which is not a declared variable. "
            "Declared variables: energy, steps_taken, day_phase.",
        ),
        (
            "variables",
            "{vital: [BED]}",
            "Trait 'vital' in variables.traits names 'BED', which is an affordance, not a variable. Name it under affordances.traits.",
        ),
        (
            "effects",
            "{soothing: [warmth, energy]}",
            "Trait 'soothing' in effects.traits names 'energy', which is a variable, not an effect. Name it under variables.traits.",
        ),
        (
            "effects",
            "{soothing: []}",
            "Trait 'soothing' in effects.traits lists no effects. List the effects that play it, or delete the trait.",
        ),
        (
            "affordances",
            "{restful: [BED, warmth]}",
            "Trait 'restful' in affordances.traits names 'warmth', which is an effect, not an affordance. Name it under effects.traits.",
        ),
        (
            "affordances",
            "{restful: [BED, FOOD, BED]}",
            "Trait 'restful' in affordances.traits lists 'BED' twice.",
        ),
        (
            "affordances",
            "{restful: [COUCH]}",
            "Trait 'restful' in affordances.traits names 'COUCH', which is not a declared affordance. Declared affordances: BED, FOOD.",
        ),
    ],
)
def test_a_malformed_trait_is_refused_at_its_line(tmp_path, family, traits, expected):
    pack = _copy(tmp_path, EFFECTS_PACK)
    path = pack / FILES[family]
    line = _set_traits(path, f"traits: {traits}")
    assert _refusals(pack, EFFECTS_LEVEL, "TRAIT-DECLARATION") == [(expected, f"{path}:{line}")]


def test_each_refused_entity_is_located_at_its_own_line(tmp_path):
    pack = _copy(tmp_path, EFFECTS_PACK)
    path = pack / FILES["variables"]
    line = _set_traits(path, "traits:\n  vital:\n  - energy\n  - enrgy\n  spent: [steps_taken, BED]")
    assert _refusals(pack, EFFECTS_LEVEL, "TRAIT-DECLARATION") == [
        (
            "Trait 'vital' in variables.traits names 'enrgy', which is not a declared variable. "
            "Declared variables: energy, steps_taken, day_phase.",
            f"{path}:{line + 3}",
        ),
        (
            "Trait 'spent' in variables.traits names 'BED', which is an affordance, not a variable. Name it under affordances.traits.",
            f"{path}:{line + 4}",
        ),
    ]


def test_a_role_written_twice_in_one_file_is_refused_by_the_loader(tmp_path):
    pack = _copy(tmp_path, EFFECTS_PACK)
    path = pack / FILES["variables"]
    line = _set_traits(path, "traits:\n  vital: [energy]\n  vital: [steps_taken]")
    issues = _issues(pack, EFFECTS_LEVEL)
    assert ("YAML_SYNTAX_ERROR", f"Duplicate declaration key 'vital' at lines {line + 1} and {line + 2}", f"{path}:1") in issues


def test_declared_traits_compile_on_every_family_including_hidden_entities(tmp_path):
    pack = _copy(tmp_path, EFFECTS_PACK)
    # steps_taken is never observed by a token here; an entity need not be exposed or observable.
    _set_traits(pack / FILES["variables"], "traits: {vital: [energy, day_phase], counted: [steps_taken, energy]}")
    _set_traits(pack / FILES["effects"], "traits: {soothing: [warmth, fullness]}")
    _set_traits(pack / FILES["affordances"], "traits: {restful: [BED]}")
    universe = _compile(pack, EFFECTS_LEVEL)
    assert universe.get_level(EFFECTS_LEVEL) is not None


def test_an_item_profile_variable_is_named_profile_colon_id(tmp_path):
    pack = _copy(tmp_path, ITEMS_PACK)
    path = pack / "variables.yaml"
    _set_traits(path, "traits:\n  stored:\n  - cell:charge\n  carried: [cell:charge, energy]")
    _compile(pack, ITEMS_LEVEL)

    path.write_text(path.read_text().replace("carried: [cell:charge, energy]", "carried: [cell.charge]"))
    (refusal,) = _refusals(pack, ITEMS_LEVEL, "TRAIT-DECLARATION")
    assert refusal[0] == "Trait 'carried' in variables.traits names 'cell.charge'; an item-profile variable is named 'cell:charge'."


def test_an_item_type_is_told_it_carries_no_traits(tmp_path):
    pack = _copy(tmp_path, ITEMS_PACK)
    _set_traits(pack / "variables.yaml", "traits: {stored: [battery]}")
    (refusal,) = _refusals(pack, ITEMS_LEVEL, "TRAIT-DECLARATION")
    assert refusal[0] == (
        "Trait 'stored' in variables.traits names 'battery', which is an item type, not a variable. Item types carry no traits."
    )


def _split_variables(pack: Path, first: str, second: str) -> tuple[Path, Path]:
    """Move day_phase into a second variables fragment with its own `traits`."""
    main = pack / "variables.yaml"
    text = main.read_text()
    start = text.index("  - id: day_phase")
    moved = text[start:]
    main.write_text(text[:start])
    _set_traits(main, first)
    other = pack / "z_variables.yaml"
    other.write_text(f"variables:\n  version: '1.0'\n  {second}\n  item_profiles: []\n  declarations:\n{moved}")
    return main, other


def test_fragments_merge_traits_by_role_and_resolve_across_fragments(tmp_path):
    pack = _copy(tmp_path, EFFECTS_PACK)
    _split_variables(pack, "traits: {vital: [energy, day_phase]}", "traits: {clock: [day_phase, steps_taken]}")
    _compile(pack, EFFECTS_LEVEL)


def test_a_role_declared_in_two_fragments_is_refused_naming_both(tmp_path):
    pack = _copy(tmp_path, EFFECTS_PACK)
    main, other = _split_variables(pack, "traits: {vital: [energy]}", "traits: {vital: [energy]}")
    first = main.read_text().split("\n").index("  traits: {vital: [energy]}") + 1
    second = other.read_text().split("\n").index("  traits: {vital: [energy]}") + 1
    assert _refusals(pack, EFFECTS_LEVEL, "DECLARATION_COLLISION") == [
        (
            f"Trait 'vital' is declared in two variables fragments; first declared at {main}:{first}. Declare each trait in one fragment.",
            f"{other}:{second}",
        )
    ]


def test_every_fragment_writes_traits(tmp_path):
    pack = _copy(tmp_path, EFFECTS_PACK)
    _main, other = _split_variables(pack, "traits: {vital: [energy]}", "traits: {}")
    _set_traits(other, None)
    issues = [(code, message, location) for code, message, location in _issues(pack, EFFECTS_LEVEL) if "traits" in message]
    assert issues == [("DECLARATION_MISSING", "variables.traits is required. Write traits: {} if this pack names none.", f"{other}:1")]


def test_list_order_moves_no_hash_and_membership_does(tmp_path):
    hashes = {}
    for label, traits in (
        ("a", "traits: {vital: [energy, day_phase]}"),
        ("b", "traits: {vital: [day_phase, energy]}"),
        ("c", "traits: {vital: [energy]}"),
    ):
        pack = _copy(tmp_path / label, EFFECTS_PACK)
        _set_traits(pack / FILES["variables"], traits)
        hashes[label] = _compile(pack, EFFECTS_LEVEL).family_hashes["variables_hash"]
    assert hashes["a"] == hashes["b"]
    assert hashes["a"] != hashes["c"]
