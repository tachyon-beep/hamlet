"""Every drive refusal is collected at the authored line of the term that causes it.

Each case edits one shipped drive declaration, compiles the pack, and checks the diagnostic's
code, that its location is ``drive.yaml:<line>`` with that line holding the offending field, and
that its message names the term path. The terminal-reference refusals (unknown, lethal, no
authored terminals, completeness, a false terminal gate, a bool value, duplicate ids within a
list) are in ``test_terminal_goal.py``.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from tests.test_townlet.helpers.group_declarations import append_members
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError, CompilationMessage

MODEL = Path("configs/test/model_config")
MODEL_LEVEL = "L0_test"
ASPATIAL = Path("configs/test/terminal_goal")
ASPATIAL_LEVEL = "L0_goal"
CURRICULUM = Path("configs/default_curriculum")


def _refusals(tmp_path: Path, pack: Path, drive: str, change: Callable[[dict], None]) -> tuple[Path, list[CompilationMessage]]:
    copy = shutil.copytree(pack, tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    path = copy / drive
    document = yaml.safe_load(path.read_text())
    change(document[path.stem])
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(copy, use_cache=False, write_cache=False)
    return path, list(caught.value.issues)


def _located_line(path: Path, issue: CompilationMessage) -> str:
    """The text of the authored line the issue is located at, which must be in ``path``."""
    assert issue.location is not None
    file, _, line = issue.location.rpartition(":")
    assert Path(file) == path, issue.location
    return path.read_text().splitlines()[int(line) - 1].strip()


def _one(issues: list[CompilationMessage], code: str, text: str) -> CompilationMessage:
    found = [issue for issue in issues if issue.code == code and text in issue.message]
    assert len(found) == 1, [(issue.code, issue.message) for issue in issues]
    return found[0]


def _shaping(index: int, **fields: str) -> Callable[[dict], None]:
    return lambda drive: drive["shaping"][index].update(fields)


_MODEL_DRIVE = f"levels/{MODEL_LEVEL}/drive.yaml"
_KEY = f"levels/{MODEL_LEVEL}/drive:"


@pytest.mark.parametrize(
    ("change", "code", "field", "message"),
    [
        # 1. a value that is not numeric and a gate that is not bool
        (_shaping(1, value="one_hot(1, 3)"), "DRIVE-TERM", "shaping[1].value", "is vecNf, not numeric"),
        (_shaping(1, when="1.0"), "DRIVE-TERM", "shaping[1].when", "is float, not bool"),
        # 2. a refused reference names the spelling to use
        (_shaping(1, value="bar.energy"), "DRIVE-TERM", "shaping[1].value", "write 'energy'"),
        (_shaping(1, value="global.deficit_energy"), "DRIVE-TERM", "shaping[1].value", "write 'deficit_energy'"),
        # 3. history, item state and affordance state are not readable from a term
        (
            _shaping(1, value="delta(energy)"),
            "DRIVE-TERM",
            "shaping[1].value",
            "Declare the result as an agent expression variable with lifetime: episode",
        ),
        (_shaping(1, value="item.freshness"), "DRIVE-TERM", "shaping[1].value", "'item.freshness' is not a reference"),
        # 8. a gate that folds to false can never pay
        (_shaping(1, when="1 > 2"), "DRIVE-TERM", "shaping[1].when", "always false, so it can never pay"),
        # 11. fraction() reads a variable's declared bounds, so its argument declares bounds
        (_shaping(1, value="fraction(deficit_energy)"), "EXPRESSION-FRACTION-UNBOUNDED", "shaping[1].value", "declares bounds: null"),
        # the intrinsic weight is a numeric term like any other
        (lambda d: d["intrinsic"].update(weight="energy > 0.2"), "DRIVE-TERM", "intrinsic.weight", "is bool, not numeric"),
        (lambda d: d["intrinsic"].update(weight="bar.nosuch"), "DRIVE-TERM", "intrinsic.weight", "'nosuch' names no variable"),
    ],
    ids=[
        "vector-value",
        "numeric-gate",
        "retired-meter-root",
        "scope-prefix",
        "history",
        "item",
        "false-gate",
        "fraction",
        "bool-weight",
        "weight-ref",
    ],
)
def test_term_refusal_is_located_at_its_field(tmp_path, change, code, field, message):
    family = "learner" if field.startswith("intrinsic.") else "drive"
    path, issues = _refusals(tmp_path, MODEL, f"levels/{MODEL_LEVEL}/{family}.yaml", change)
    issue = _one(issues, code, message)
    assert f"levels/{MODEL_LEVEL}/{family}:{field}" in issue.message
    assert _located_line(path, issue).startswith(f"{field.rpartition('.')[2]}:")


def test_affordance_scope_read_is_refused_at_its_term(tmp_path):
    copy = shutil.copytree(MODEL, tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    append_members(
        copy,
        [
            {
                "id": "queue",
                "scope": "affordance",
                "type": "scalar",
                "lifetime": "episode",
                "expression": None,
                "readable_by": ["engine", "agent"],
                "writable_by": ["engine"],
                "exposed_to": [],
                "bounds": None,
                "initial_value": 0.0,
            }
        ],
    )
    path, issues = _refusals(tmp_path / "edited", copy, _MODEL_DRIVE, _shaping(0, value="queue"))
    issue = _one(issues, "DRIVE-TERM", "'queue'")
    assert f"{_KEY}shaping[0].value" in issue.message
    assert _located_line(path, issue).startswith("value:")


def test_duplicate_id_across_lists_is_refused_at_the_second(tmp_path):
    path, issues = _refusals(tmp_path, MODEL, _MODEL_DRIVE, _shaping(1, id="alive"))
    issue = _one(issues, "DRIVE-TERM", "duplicate term id 'alive'")
    assert f"{_KEY}shaping[1].id" in issue.message and f"first declared at {_KEY}extrinsic[0]" in issue.message
    assert _located_line(path, issue) == "- id: alive"


def test_position_function_on_an_aspatial_level_is_refused(tmp_path):
    """9. An aspatial substrate has no positions to measure."""
    term = {
        "weight": "1.0",
        "eligibility": "continuing",
        "id": "near",
        "kind": "step",
        "when": "true",
        "value": 'distance_to_affordance("X")',
    }
    path, issues = _refusals(tmp_path, ASPATIAL, f"levels/{ASPATIAL_LEVEL}/drive.yaml", lambda d: d["shaping"].append(term))
    issue = _one(issues, "EXPRESSION-POSITION-ASPATIAL", "the substrate is aspatial")
    assert f"levels/{ASPATIAL_LEVEL}/drive:shaping[0].value" in issue.message
    assert _located_line(path, issue).startswith("value:")


@pytest.mark.parametrize(
    ("field", "text"),
    [("value", 'distance_to_affordance("SHOWER")'), ("value", 'gather(direction_to_affordance("SHOWER"), 0)')],
    ids=["distance", "direction"],
)
def test_undeployed_affordance_is_refused_where_it_is_measured(tmp_path, field, text):
    """10. L0_5 declares SHOWER (the pack's affordances) but deploys only SLEEP, EAT, WORK and DOCTOR:
    SHOWER has no position there to measure to."""
    level = "L0_5_dual_resource"
    term = {"weight": "1.0", "eligibility": "continuing", "id": "shower", "kind": "step", "when": "true", "value": "0.1", field: text}
    path, issues = _refusals(tmp_path, CURRICULUM, f"levels/{level}/drive.yaml", lambda d: d["shaping"].append(term))
    issue = _one(issues, "EXPRESSION-AFFORDANCE-UNDEPLOYED", "does not deploy 'SHOWER'")
    assert f"levels/{level}/drive:shaping[0].{field}" in issue.message
    assert _located_line(path, issue).startswith(f"{field}:")


@pytest.mark.parametrize("text", ['in_range("SHOWER", 1.0)', 'completed("SHOWER")', 'interacted("SHOWER")'])
def test_undeployed_affordance_predicate_compiles(tmp_path, text):
    """Nothing is in range of SHOWER at L0_5 and nobody interacts with it, so the predicate reads false there."""
    level = "L0_5_dual_resource"
    copy = shutil.copytree(CURRICULUM, tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    path = copy / f"levels/{level}/drive.yaml"
    document = yaml.safe_load(path.read_text())
    document["drive"]["shaping"].append(
        {"weight": "1.0", "eligibility": "continuing", "id": "shower", "kind": "step", "when": text, "value": "0.1"}
    )
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    UniverseCompiler().compile(copy, use_cache=False, write_cache=False)


def test_pack_scope_drive_is_checked_against_every_level_that_inherits_it(tmp_path):
    """L1, L2 and L3 deploy SHOWER; L0_5, made to inherit the pack drive here, does not."""
    copy = shutil.copytree(CURRICULUM, tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    (copy / "levels" / "L0_5_dual_resource" / "drive.yaml").unlink()
    term = {
        "weight": "1.0",
        "eligibility": "continuing",
        "id": "toward_shower",
        "kind": "step",
        "when": "true",
        "value": 'distance_to_affordance("SHOWER") * 0.01',
    }
    path, issues = _refusals(tmp_path / "edited", copy, "drive.yaml", lambda d: d["shaping"].append(term))
    refused = [issue for issue in issues if issue.code == "EXPRESSION-AFFORDANCE-UNDEPLOYED"]
    assert [issue.message.partition(":")[0] for issue in refused] == ["levels/L0_5_dual_resource/drive"]
    assert "drive:shaping[2].value" in refused[0].message
    assert _located_line(path, refused[0]) == 'value: distance_to_affordance("SHOWER") * 0.01'


# -- potential terms ---------------------------------------------------------------------
# Phi is evaluated over the entry state and over the successor, so it reads neither this step's
# draws nor its interactions (design amendment 3), and it has no gate.

_POTENTIAL = {"id": "toward_eat", "kind": "potential", "value": '-distance_to_affordance("EAT")'}


@pytest.mark.parametrize(
    ("value", "code", "message"),
    [
        ("uniform(0.0, 1.0)", "DRIVE-TERM", "calls 'uniform', which needs a random stream on the context, which a drive potential"),
        ("normal_dist(0.0, 1.0)", "DRIVE-TERM", "calls 'normal_dist', which needs a random stream on the context, which a drive potential"),
        (
            'where(completed("EAT"), 1.0, 0.0)',
            "DRIVE-TERM",
            "calls 'completed', which needs this step's interactions on the context, which a drive potential",
        ),
        (
            'where(interacted("SLEEP"), 1.0, 0.0)',
            "DRIVE-TERM",
            "calls 'interacted', which needs this step's interactions on the context, which a drive potential",
        ),
        ("energy > 0.5", "DRIVE-TERM", "is bool, not numeric"),
    ],
    ids=["uniform", "normal_dist", "completed", "interacted", "bool"],
)
def test_potential_value_refusal_is_located_at_its_value(tmp_path, value, code, message):
    term = {**_POTENTIAL, "value": value}
    path, issues = _refusals(tmp_path, MODEL, _MODEL_DRIVE, lambda d: d["shaping"].append(term))
    issue = _one(issues, code, message)
    assert f"{_KEY}shaping[2].value" in issue.message
    assert _located_line(path, issue).startswith("value:")


def test_potential_with_a_when_is_refused_at_its_gate(tmp_path):
    term = {**_POTENTIAL, "when": "true"}
    path, issues = _refusals(tmp_path, MODEL, _MODEL_DRIVE, lambda d: d["shaping"].append(term))
    issue = _one(issues, "LEVEL_LOAD_ERROR", "a potential term has no `when`")
    assert "(shaping[2].when)" in issue.message and "where(" in issue.message
    assert _located_line(path, issue).startswith("when:")


def test_forbidden_potential_gate_preserves_a_bad_value(tmp_path):
    term = {**_POTENTIAL, "when": None, "value": 0.5}
    path, issues = _refusals(tmp_path, MODEL, _MODEL_DRIVE, lambda d: d["shaping"].append(term))
    assert len(issues) == 2
    gate = _one(issues, "LEVEL_LOAD_ERROR", "(shaping[2].when)")
    value = _one(issues, "LEVEL_LOAD_ERROR", "(shaping[2].value)")
    assert _located_line(path, gate) == "when: null"
    assert _located_line(path, value) == "value: 0.5"


def test_terminal_tag_does_not_shadow_the_terminal_field(tmp_path):
    term = {"weight": "1.0", "id": "arrived", "kind": "terminal", "terminal": [], "when": "true", "value": 1.0}
    path, issues = _refusals(tmp_path, MODEL, _MODEL_DRIVE, lambda d: d["shaping"].append(term))
    assert len(issues) == 2
    reference = _one(issues, "LEVEL_LOAD_ERROR", "(shaping[2].terminal)")
    value = _one(issues, "LEVEL_LOAD_ERROR", "(shaping[2].value)")
    assert _located_line(path, reference) == "terminal: []"
    assert _located_line(path, value) == "value: 1.0"


def test_potential_in_extrinsic_is_refused_at_its_kind(tmp_path):
    """The extrinsic union has no potential member: a potential is shaping."""
    path, issues = _refusals(tmp_path, MODEL, _MODEL_DRIVE, lambda d: d["extrinsic"].insert(1, dict(_POTENTIAL)))
    issue = _one(
        issues, "LEVEL_LOAD_ERROR", "Input tag 'potential' found using 'kind' does not match any of the expected tags: 'step', 'terminal'"
    )
    assert "(extrinsic[1].kind)" in issue.message
    assert _located_line(path, issue) == "kind: potential"


def test_old_shape_drive_is_refused_at_its_origin(tmp_path):
    """A strategy-menu drive is not accommodated: every old field refuses where it is written."""

    def old_shape(drive: dict) -> None:
        drive["modifiers"] = {}
        drive["extrinsic"] = {"type": "multiplicative", "base": 1.0, "bars": ["energy"], "apply_modifiers": []}

    path, issues = _refusals(tmp_path, MODEL, _MODEL_DRIVE, old_shape)
    extrinsic = _one(issues, "LEVEL_LOAD_ERROR", "(extrinsic): Input should be a valid list")
    assert _located_line(path, extrinsic) == "extrinsic:"
    modifiers = _one(issues, "LEVEL_LOAD_ERROR", "(modifiers): Extra inputs are not permitted")
    assert _located_line(path, modifiers) == "modifiers: {}"


@pytest.mark.parametrize("text", ["energy", "uniform(0.0, 1.0)", "combined > 0.0", "tick", "event.early", 'interacted("SLEEP")'])
def test_delivery_accepts_only_numeric_expressions_over_realised_components(tmp_path, text):
    path, issues = _refusals(tmp_path, MODEL, _MODEL_DRIVE, lambda d: d.update(delivery=text))
    assert any("delivery" in issue.message and "delivery:" in _located_line(path, issue) for issue in issues)
