"""The transfer plan names every declared change that can alter what a policy meets."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from shutil import copyfile, copytree, ignore_patterns

import pytest
import yaml

from tests.test_townlet.helpers.group_declarations import agent_members
from tests.test_townlet.helpers.practice import LEVEL as COUNTERS_LEVEL
from tests.test_townlet.helpers.practice import LEVEL_FILES, copy_counters, edit
from tests.test_townlet.unit.universe.test_authored_functions import FUNCTIONS, SITES, written
from townlet.training.transfer import MeaningChange, TransferCompatibilityError, TransferIdentity, _changes, _heads, describe_changes
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.families import FAMILIES

PACK = Path("configs/test/token_transfer_a")
LEVEL = "L0_transfer"

FAINT = {
    "name": "faint",
    "parameters": {"asked": "vector", "decided": "vector", "travelled": "vector"},
    "returns": None,
    "writes": ["energy"],
    "body": [{"modify": "energy", "value": "energy - 0.1"}],
}


def _identity(pack: Path, level: str = LEVEL) -> TransferIdentity:
    return TransferIdentity.from_universe(UniverseCompiler().compile(pack, use_cache=False, write_cache=False), level)


def _copy(tmp_path: Path, name: str, *edits: tuple[str, Callable[[dict], object]]) -> Path:
    pack = copytree(PACK, tmp_path / name, ignore=ignore_patterns(".compiled"))
    for file, change in edits:
        path = pack / file
        document = yaml.safe_load(path.read_text())
        change(document)
        path.write_text(yaml.safe_dump(document, sort_keys=False))
    return pack


def _compared(before: TransferIdentity, after: TransferIdentity) -> tuple[set[str], dict[str, tuple[object, object]]]:
    """The names of the heads that no longer match, and each changed meaning."""
    refused = {head.target.action for head in _heads(before, after) if head.target is not None and head.disposition != "matched"}
    return refused, {entry.field: (entry.before, entry.after) for entry in _changes(before, after)}


@pytest.fixture(scope="module")
def original() -> TransferIdentity:
    return _identity(PACK)


def _functions(document: dict) -> list[dict]:
    return document["functions"]["functions"]


def _attach(document: dict, **fields: str) -> None:
    document["movement"]["attachments"][0].update(fields)


@pytest.mark.parametrize("body", ["2.0 * move", "0.0 * move", "-1.0 * move"], ids=["doubled", "frozen", "reversed"])
def test_a_changed_move_is_a_different_action(tmp_path, original, body) -> None:
    pack = _copy(tmp_path, "pack", ("functions.yaml", lambda d: _functions(d)[0].update(body=[{"return": body}])))
    refused, changes = _compared(original, _identity(pack))
    assert refused == {head.action for head in original.heads}
    assert changes.keys() == {f"movement.{action}.move" for action in refused}
    before, after = changes["movement.LEFT.move"]
    assert before == ("return = $0",) and after != before


def test_a_cost_after_a_move_is_part_of_the_action_that_pays_it(tmp_path, original) -> None:
    others = [head.action for head in original.heads if head.action != "LEFT"]

    def attach(document: dict) -> None:
        document["movement"]["attachments"] = [
            {"commands": ["LEFT"], "move": "standard_move", "after_move": "faint"},
            {"commands": others, "move": "standard_move", "after_move": None},
        ]

    pack = _copy(tmp_path, "pack", ("functions.yaml", lambda d: _functions(d).append(FAINT)), ("movement.yaml", attach))
    refused, changes = _compared(original, _identity(pack))
    assert refused == {"LEFT"}
    assert changes == {"movement.LEFT.after_move": (None, ("energy = energy - 0.1",))}


def test_a_function_called_by_an_attached_one_counts_and_its_names_and_order_do_not(tmp_path) -> None:
    def helper(name: str, scale: str) -> dict:
        body = [{"return": f"{scale} * v"}]
        return {"name": name, "parameters": {"v": "vector"}, "returns": "vector", "writes": [], "body": body}

    def moved(name: str, callee: str) -> dict:
        body = [{"return": f"{callee}(move)"}]
        return {"name": name, "parameters": {"move": "vector"}, "returns": "vector", "writes": [], "body": body}

    def pack(name: str, functions: list[dict], move: str) -> TransferIdentity:
        edits = (
            ("functions.yaml", lambda d: d["functions"].update(functions=functions)),
            ("movement.yaml", lambda d: _attach(d, move=move)),
        )
        return _identity(_copy(tmp_path, name, *edits))

    donor = pack("donor", [helper("half", "0.5"), moved("walk", "half")], "walk")
    renamed = pack("renamed", [moved("stroll", "slow"), helper("slow", "0.5")], "stroll")
    assert _compared(donor, renamed) == (set(), {})
    slower = pack("slower", [helper("half", "0.25"), moved("walk", "half")], "walk")
    refused, changes = _compared(donor, slower)
    assert refused == {head.action for head in donor.heads} and "movement.UP.move" in changes


def _counters(pack: Path) -> TransferIdentity:
    copyfile(PACK / "brain.yaml", pack / "brain.yaml")
    return _identity(pack, COUNTERS_LEVEL)


#: Where the plan shows each expression of the function-calling pack. The candidate rule only picks which weights a run keeps.
SHOWN = {
    "variable": "variables.far_is_open.expression",
    "availability": "affordances.affordances.0.available_when",
    "requirement": "affordances.affordances.1.available_when",
    "command": "affordances.affordances.0.interactions.on_start.0.value",
    "action": "commands.0.when",
    "rule": "rules.rules.0.writes.0.expression",
    "rule condition": "rules.rules.0.condition",
    "terminal": "terminals.terminals.conditions.0.when",
    "drive term": "drive.extrinsic.0.value",
    "drive gate that folds": "drive.extrinsic.1.when",
    "delivery": "drive.delivery",
    "curiosity weight": "learner.intrinsic.weight",
    "measure": "progress.goal_rate.source.expression",
    "selection": "progress.goal_rate.select",
    "practice step": "practice.transitions.0.when",
    "replay rule": "practice.replay.eligible",
    "candidate rule": None,
    "effect": "effects.effect_definitions.0.on_tick.0.value",
    "duration": "effects.effect_definitions.0.duration",
}


def test_a_changed_function_is_reported_at_every_expression_that_calls_it(tmp_path) -> None:
    donor = _counters(written(tmp_path / "donor", calls=True))
    by_hand = _counters(written(tmp_path / "hand", calls=False, functions=FUNCTIONS))
    assert _compared(donor, by_hand) == (set(), {}), "a call reads as the calculation it stands for"
    functions = (
        FUNCTIONS.replace("x + x", "x + x + x")
        .replace("open_counter == which", "open_counter + 0 == which")
        .replace('"true"', '"not false"')
    )
    _, changes = _compared(donor, _counters(written(tmp_path / "changed", calls=True, functions=functions)))
    assert SHOWN.keys() == SITES.keys()
    assert changes.keys() == {field for field in SHOWN.values() if field is not None}
    assert changes["rules.rules.0.condition"] == ("served + served > 0.0", "served + served + served > 0.0")


def test_a_function_that_only_hands_back_another_argument_is_reported(tmp_path) -> None:
    pick = """\
    - {name: pick, parameters: {a: scalar, b: scalar}, returns: scalar, writes: [], body: [{return: RESULT}]}
"""
    found = []
    for result in ("a", "b"):
        pack = copy_counters(tmp_path / result)
        (pack / "functions.yaml").write_text(FUNCTIONS + pick.replace("RESULT", result))
        edit(pack, "variables.yaml", '"where(open_counter == 1, 1.0, 0.0)"', "pick(0.25, 1.0 * open_counter)")
        found.append(_counters(pack))
    _, changes = _compared(*found)
    assert changes == {"variables.far_is_open.expression": ("0.25", "1.0 * open_counter")}


GLOBAL = {
    "id": "weather",
    "type": "scalar",
    "lifetime": "episode",
    "expression": None,
    "initial_value": 0.5,
    "bounds": None,
    "readable_by": ["engine"],
    "writable_by": ["engine"],
    "exposed_to": [],
}

#: One change in each family that can alter what a policy meets, and a field that must show it.
CHANGES: dict[str, tuple[str, Callable[[dict], object], str]] = {
    "stratum": (
        "stratum.yaml",
        lambda d: d["stratum"]["substrate"]["grid"].update(distance_metric="chebyshev"),
        "stratum.substrate.grid.distance_metric",
    ),
    "groups": ("groups.yaml", lambda d: agent_members(d)[0].update(initial_value=0.5), "observations.agent.energy.initial_value"),
    "actions": ("actions.yaml", lambda d: d["actions"]["custom_actions"][0].update(when="energy > 0.5"), "commands.0.when"),
    "brain": ("brain.yaml", lambda d: d["brain"]["head"].update(hidden=[64]), "brain.head.hidden"),
    "variables": ("variables.yaml", lambda d: d["variables"]["declarations"].append(GLOBAL), "variables.weather.initial_value"),
    "effects": (
        "effects.yaml",
        lambda d: d["effects"]["execution_limits"].update(max_work_per_world_tick=99),
        "effects.execution_limits.max_work_per_world_tick",
    ),
    "level": (f"levels/{LEVEL}/level.yaml", lambda d: d["level"]["episode"].update(time_limit=7), "timing.episode.time_limit"),
    "affordances": (
        f"levels/{LEVEL}/affordances.yaml",
        lambda d: d["affordances"]["affordances"][0].update(requires="energy > 0.5"),
        "affordances.affordances.0.requires",
    ),
    "rules": (
        f"levels/{LEVEL}/rules.yaml",
        lambda d: d["rules"]["rules"][2]["writes"][0].update(expression="(-0.02)"),
        "rules.rules.2.writes.0.expression",
    ),
    "terminals": (
        f"levels/{LEVEL}/terminals.yaml",
        lambda d: d["terminals"]["conditions"][0].update(when="energy <= 0.1"),
        "terminals.terminals.conditions.0.when",
    ),
    "drive": (f"levels/{LEVEL}/drive.yaml", lambda d: d["drive"]["extrinsic"][0].update(value="0.02"), "drive.extrinsic.0.value"),
    "arena": (
        f"levels/{LEVEL}/arena.yaml",
        lambda d: d["arena"]["placement"]["affordances"]["BED"].update(at=[1, 1]),
        "observations.arena.placement.affordances.BED.at",
    ),
    "learner": (f"levels/{LEVEL}/learner.yaml", lambda d: d["learner"]["algorithm"].update(gamma=0.5), "learner.algorithm.gamma"),
}

#: Families whose changes other tests here, or the item tests beside this file, find in the plan.
COVERED_ELSEWHERE = {"functions", "movement", "practice", "measures", "items", "items_appearance"}

#: What the plan leaves out, because no world a policy meets depends on it.
CANNOT_MATTER = {
    "experiment": "the pack's name and description",
    "action_labels": "names shown beside action numbers",
    "presentation": "how the viewer draws a run",
    "run": "how long, how wide and from which seed the recipient trains, and where it writes",
    "evaluation_worlds": "the names of the held-out worlds",
    "evaluation": "how a finished policy is scored, which every evaluation records itself",
    "candidate": "which of the recipient's own trained weights it keeps",
}


def test_every_family_is_in_the_plan_or_has_a_reason_not_to_be() -> None:
    assert {family.key for family in FAMILIES} == CHANGES.keys() | COVERED_ELSEWHERE | CANNOT_MATTER.keys()
    assert len(FAMILIES) == len(CHANGES) + len(COVERED_ELSEWHERE) + len(CANNOT_MATTER)


@pytest.mark.parametrize("family", CHANGES)
def test_a_change_in_each_family_is_named(tmp_path, original, family) -> None:
    file, change, field = CHANGES[family]
    _, changes = _compared(original, _identity(_copy(tmp_path, "pack", (file, change))))
    assert field in changes


def test_traits_and_the_practice_plan_are_named(tmp_path, original) -> None:
    pack = _copy(tmp_path, "pack", ("groups.yaml", lambda d: d["groups"].update(member_traits={"vital": ["agent:energy"]})))
    assert _compared(original, _identity(pack))[1]["traits.members.vital"] == (None, ("agent:energy",))
    before = _counters(copy_counters(tmp_path / "a"))
    pack = copy_counters(tmp_path / "b")
    edit(pack, f"{LEVEL_FILES}/practice.yaml", "{name: far, set: {open_counter: 1}}", "{name: far, set: {open_counter: 0}}")
    assert _compared(before, _counters(pack)) == (set(), {"practice.stages.1.set.open_counter": (1, 0)})


def test_wording_is_not_a_changed_meaning(tmp_path, original) -> None:
    pack = _copy(tmp_path, "pack", ("actions.yaml", lambda d: d["actions"]["custom_actions"][0].update(description="Stand still")))
    assert _compared(original, _identity(pack)) == (set(), {})


def test_the_summary_an_operator_reads() -> None:
    assert describe_changes((), full=None) == "No declared meaning changed between the donor and the recipient."
    changes = (
        MeaningChange("learner.algorithm.gamma", "changed", 0.99, 0.0),
        MeaningChange("practice.initial", "added", None, "near"),
        MeaningChange("rules.rules.0.condition", "removed", "energy > 0.5", None),
    )
    assert describe_changes(changes, full=None).splitlines() == [
        "3 declared meanings changed between the donor and the recipient:",
        "  learner.algorithm.gamma: 0.99 -> 0.0",
        '  practice.initial: added as "near"',
        '  rules.rules.0.condition: removed, was "energy > 0.5"',
    ]
    many = tuple(MeaningChange(f"field_{index}", "changed", "x" * 5000 + "a", "x" * 5000 + "b") for index in range(25))
    lines = describe_changes(many, full="metrics.db.transfer.json").splitlines()
    assert len(lines) == 22 and max(map(len, lines)) < 300
    assert "differ beyond this point" in lines[1]
    assert lines[-1] == "  and 5 more, all listed under meaning_changes in metrics.db.transfer.json"
    refusal = TransferCompatibilityError("heads differ", (), changes)
    assert str(refusal).startswith("heads differ\n3 declared meanings changed") and refusal.meaning_changes == changes
