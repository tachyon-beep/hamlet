"""Which draws two compared trials share, for every kind of draw a pack can compile to."""

from __future__ import annotations

import ast
from dataclasses import fields
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts.compare_runs import _inputs_match
from tests.test_townlet.helpers.command_pack import LEVEL, compile_pack, edit_yaml, effect, member, modify, spawn, write_command_pack
from tests.test_townlet.helpers.transactions import transaction_pack
from townlet.demo.policy_evaluation import evaluate_policy
from townlet.demo.runner import DemoRunner
from townlet.demo.trial_inputs import input_sites, pay_draws
from townlet.effects.schema import CommandNode, CommandType
from townlet.universe.compiled import CompiledUniverse
from townlet.vfs import namespace
from townlet.vfs.namespace import ReadContext
from townlet.world.expression.functions import REQUIRES_RANDOM

ROOT = Path(__file__).resolve().parents[3]
CHANCE = "uniform(0.0, 1.0)"


def write(target: str, expression: str, condition: str | None = None, **changes: Any) -> dict[str, Any]:
    fields = {"composition": "overwrite", "clamp": None, "phase": None, "priority": None, "telemetry_label": None}
    return {"variable_id": target, "expression": expression, "condition": condition, **fields, **changes}


def rule(name: str, *writes: dict[str, Any], condition: str | None = None) -> dict[str, Any]:
    return {"id": name, "priority": None, "phase": "tick", "condition": condition, "writes": list(writes)}


def tensor(name: str, **changes: Any) -> dict[str, Any]:
    row = member(name, type="tensor1d", shape=[2], initial_value_mode="random_uniform", initial_value_params={"low": 0.0, "high": 1.0})
    del row["initial_value"]
    return {**row, **changes}


def draw_pack(
    root: Path,
    *,
    members=(),
    globals_=(),
    rules=(),
    commands=(),
    writes=(),
    effects=(),
    station=None,
    hooks=(),
    program=(),
    items=(),
    placement=None,
    term=None,
) -> Path:
    """The smoke pack with one action NOTE, no respawns, fixed places, and the given draws added."""
    pack = write_command_pack(root, {"NOTE": list(commands)}, members=members, effects=effects)
    level = pack / "levels" / LEVEL
    edit_yaml(pack / "variables.yaml", lambda d: d["variables"]["declarations"].extend(globals_))
    edit_yaml(level / "rules.yaml", lambda d: d["rules"]["rules"].extend(rules))
    actions = [dict(row, phase="after_interactions", priority=0, telemetry_label="note") for row in writes]
    edit_yaml(pack / "actions.yaml", lambda d: d["actions"]["custom_actions"][-1].update(writes=actions))

    def affordance(document):
        row = document["affordances"]["affordances"][0]
        row.update(station or {})
        row["interactions"]["on_start"].extend(hooks)

    edit_yaml(level / "affordances.yaml", affordance)
    edit_yaml(pack / "items.yaml", lambda d: d["items"]["item_types"][0]["programs"]["use"].extend(program))

    def appearance(document):
        apple = document["items_appearance"]["items"][0]
        document["items_appearance"]["items"] = [
            {**apple, "schedule": None, "placement": {"mode": "fixed", "fixed_positions": [[0, 0]]}, "spawn_count": 1, **row}
            for row in (items or ({},))
        ]

    edit_yaml(level / "items.yaml", appearance)

    def arena(document):
        document["arena"]["spawn"] = {"type": "fixed", "at": [2, 2]}
        for key, value in (placement or {}).items():
            if key == "spawn":
                document["arena"]["spawn"] = value
            else:
                document["arena"]["placement"]["affordances"][key] = value

    edit_yaml(level / "arena.yaml", arena)
    if term is not None:
        edit_yaml(level / "drive.yaml", lambda d: d["drive"]["extrinsic"][0].update(term))
    return pack


ANYWHERE = {"type": "random", "zone": None}
RANDOM_ITEMS = {"placement": {"mode": "random"}, "spawn_count": 2}
WIND = member("wind")

#: Every kind of draw. An external one names its site, one that play decides names what the report says.
EXTERNAL: dict[str, tuple[str, dict[str, Any]]] = {
    "rule expression": ("rule:weather:0", {"members": [WIND], "rules": [rule("weather", write("wind", CHANCE))]}),
    "rule condition": (
        "rule:gate:0",
        {"members": [member("gate")], "rules": [rule("gate", write("gate", "1.0"), condition=f"{CHANCE} < 0.5")]},
    ),
    "rule write condition": (
        "rule:part:0",
        {"members": [member("part")], "rules": [rule("part", write("part", "1.0", f"{CHANCE} < 0.5"))]},
    ),
    "agent formula": ("var:weather", {"members": [member("weather", expression=f"where(tick % 4 == 0, {CHANCE}, lag(weather, 1))")]}),
    "global formula": ("var:season", {"globals_": [member("season", expression=CHANCE)]}),
    "initial value": ("initial:start", {"members": [tensor("start")]}),
    "initial value each tick": ("initial:noise", {"members": [tensor("noise", lifetime="tick")]}),
    "initial value kept": ("initial:trait", {"members": [tensor("trait", lifetime="persistent")]}),
    "availability": ("affordances:energy_station:available_when", {"station": {"available_when": f"{CHANCE} < 0.5"}}),
    "affordance placement": ("arena:placement", {"placement": {"energy_station": ANYWHERE}}),
    "agent start": ("arena:spawn", {"placement": {"spawn": {**ANYWHERE, "avoid_affordances": False}}}),
    "item start": ("items:apple:start", {"items": [RANDOM_ITEMS]}),
}
SAMPLE = {"sample": "uniform", "params": {"min": 0.0, "max": 1.0}, "store_in": "wind"}
PLAY: dict[str, tuple[str, dict[str, Any]]] = {
    "action write": ("action:NOTE:0 draws wind", {"members": [WIND], "writes": [write("wind", CHANCE)]}),
    "action write condition": ("action:NOTE:0 draws wind", {"members": [WIND], "writes": [write("wind", "1.0", f"{CHANCE} < 0.5")]}),
    "command operand": ("action NOTE draws in a modify command for wind", {"members": [WIND], "commands": [modify("wind", CHANCE)]}),
    "command in a switch": (
        "action NOTE draws in a modify command for wind",
        {
            "members": [WIND],
            "commands": [{"switch": "energy", "cases": [{"when": "1.0", "do": [modify("wind", CHANCE)]}], "default": []}],
        },
    ),
    "sample command": ("action NOTE draws in a sample command for wind", {"members": [WIND], "commands": [SAMPLE]}),
    "random place": (
        "effect gust draws in a spawn_item command for apple",
        {
            "effects": [effect("gust", on_tick=[{"spawn_item": "apple", "position": "random", "quantity": 1, "do": []}])],
            "commands": [spawn("gust")],
        },
    ),
    "affordance command": ("affordance energy_station draws in a modify", {"members": [WIND], "hooks": [modify("wind", CHANCE)]}),
    "requirement": ("affordances:energy_station:requires", {"station": {"requires": f"{CHANCE} < 0.5"}}),
    "availability from state": ("whether energy_station is open", {"station": {"available_when": f"{CHANCE} < energy"}}),
    "item program": ("item apple draws in a modify", {"members": [WIND], "program": [modify("wind", CHANCE)]}),
    "effect hook": (
        "effect gust draws in a modify",
        {"members": [WIND], "effects": [effect("gust", on_tick=[modify("wind", CHANCE)])], "commands": [spawn("gust")]},
    ),
    "effect duration": (
        "effect gust draws its duration",
        {"effects": [effect("gust", duration=f"where({CHANCE} < 0.5, 2, 3)")], "commands": [spawn("gust")]},
    ),
    "item replacement place": ("items:apple:replacement", {"items": [{**RANDOM_ITEMS, "schedule": {"type": "periodic", "period": 3}}]}),
    "item replacement chance": ("items:apple:replacement", {"items": [{"schedule": {"type": "poisson", "rate": 0.5}}]}),
    "item replacement delay": ("items:apple:replacement", {"items": [{"schedule": {"type": "normal", "mean": 4.0, "std_dev": 1.0}}]}),
    "item start later": (
        "items:apple:start",
        {"items": [{**RANDOM_ITEMS, "schedule": {"type": "time_window", "start_tick": 3, "end_tick": None}}]},
    ),
}
PAY = ("drive:alive:value", {"term": {"value": CHANCE}})


def read(universe: CompiledUniverse, name: str = LEVEL) -> tuple[dict[str, str], list[str]]:
    sites, unverified = input_sites(universe, universe.get_level(name))
    return {site.site: site.timing for site in sites}, unverified


@pytest.mark.parametrize("kind", EXTERNAL)
def test_a_draw_no_decision_reaches_is_an_input(tmp_path, kind):
    site, changes = EXTERNAL[kind]
    sites, unverified = read(compile_pack(draw_pack(tmp_path, **changes)))
    assert set(sites) == {site} and unverified == []


@pytest.mark.parametrize("kind", PLAY)
def test_a_draw_that_play_decides_is_named_and_never_an_input(tmp_path, kind):
    message, changes = PLAY[kind]
    sites, unverified = read(compile_pack(draw_pack(tmp_path, **changes)))
    assert not [site for site in sites if not site.startswith("items:")]
    assert any(message in line for line in unverified), unverified


def test_a_rule_draw_is_not_an_input_when_a_command_in_a_switch_writes_the_same_value(tmp_path):
    choice = {"switch": "energy", "cases": [{"when": "1.0", "do": [modify("wind", "0.0")]}], "default": []}
    pack = draw_pack(tmp_path, members=[WIND], rules=[rule("weather", write("wind", CHANCE))], commands=[choice])
    sites, unverified = read(compile_pack(pack))
    assert sites == {} and unverified == ["rule:weather:0 draws wind, which play can change (action NOTE writes wind)"]


def test_a_draw_that_only_prices_a_step_is_listed_apart(tmp_path):
    universe = compile_pack(draw_pack(tmp_path, **PAY[1]))
    assert read(universe) == ({}, []) and pay_draws(universe.get_level(LEVEL)) == [PAY[0]]


#: Where an expression may draw, and the kinds above that cover it.
CONTEXTS = {
    "a global variable expression": {"global formula"},
    "an agent variable expression": {"agent formula"},
    "a transition write or rule": {"action write", "action write condition"},
    "a source-bound action write": {"action write", "action write condition"},
    "a transition rule": {"rule expression", "rule condition", "rule write condition"},
    "a drive term": {"pay"},
    "an interaction pipeline": {"item program", "command operand", "command in a switch"},
    "an affordance's own pipeline (its commands, available_when and requires)": {
        "affordance command",
        "availability",
        "availability from state",
        "requirement",
    },
    "an effect pipeline": {"effect hook"},
    "an effect duration": {"effect duration"},
}
#: Each function of the running world that asks for a random number, and the kinds that reach it.
PRODUCERS = {
    "effects/executor.py CommandExecutor._execute_sample": {"sample command"},
    "effects/executor.py CommandExecutor._execute_switch": {"command in a switch"},
    "effects/executor.py CommandExecutor._bind_eval_context": {"command operand", "effect duration"},
    "environment/arena_placement.py _uniforms": {"affordance placement", "agent start"},
    "environment/arena_placement.py _order": {"affordance placement", "agent start"},
    "environment/arena_placement.py _draw_sparse": {"affordance placement", "agent start"},
    "items/manager.py ItemManager.find_spawn_location": {"random place"},
    "items/manager.py ItemManager._placement_positions": {"item start", "item start later", "item replacement place"},
    "items/manager.py ItemManager._normal_delay": {"item replacement delay"},
    "items/manager.py ItemManager._schedule_allows_spawn": {"item replacement chance"},
    "universe/compilers/legality.py Predicate.evaluate": {"availability", "requirement"},
    "universe/compilers/rewards.py RewardRuntime._evaluate": {"pay"},
    "vfs/evaluator.py VFSEvaluator.evaluate_global_profile": {"agent formula", "global formula"},
    "vfs/registry.py VariableRegistry._random_initial": {"initial value", "initial value each tick", "initial value kept"},
    "vfs/vtc.py VTCActionWriteProgram._compute_phase_effects": {"action write", "action write condition"},
    "vfs/vtc.py VTCTransitionRuleProgram._compute_phase_effects": {"rule expression", "rule condition", "rule write condition"},
}
#: The streams themselves, the formulas that draw from one they are given, the substrates' own position draw and the
#: check command's search.
MACHINERY = {
    "vfs/random_draws.py",
    "effects/streams.py",
    "world/distributions.py",
    "world/expression/functions.py",
    "universe/behavior_check.py",
}
#: These hold the policy's own chances, the learner's sampling and saved generator states.
OUTSIDE = {"demo", "exploration", "substrate", "training"}
SOURCES = {"rand", "randn", "randint", "randperm", "normal", "multinomial", "bernoulli", "stream", "stream_with_shared_prefix"}
SOURCES |= {"_random_stream", "counter_uniforms", "initialize_positions", "draw_ordered", "Random"}


def _producers() -> set[str]:
    found: set[str] = set()

    def visit(node: ast.AST, path: str, owner: tuple[str, ...]) -> None:
        for child in ast.iter_child_nodes(node):
            inside = owner
            if isinstance(child, ast.ClassDef | ast.FunctionDef):
                inside = (*owner, child.name)
            if isinstance(child, ast.Call):
                name = child.func.attr if isinstance(child.func, ast.Attribute) else getattr(child.func, "id", None)
                if name in SOURCES:
                    found.add(f"{path} {'.'.join(owner[:2] if owner[0][0].isupper() else owner[:1])}")
            visit(child, path, inside)

    package = ROOT / "src/townlet"
    for file in sorted(package.rglob("*.py")):
        path = file.relative_to(package).as_posix()
        if path not in MACHINERY and path.split("/")[0] not in OUTSIDE:
            visit(ast.parse(file.read_text()), path, ())
    return found


def test_every_kind_of_draw_the_compiler_can_produce_is_covered_above():
    """A new place an expression may draw, or a new caller of a random stream, fails here until a kind covers it."""
    contexts = {c.label for c in vars(namespace).values() if isinstance(c, ReadContext) and REQUIRES_RANDOM in c.carries}
    assert contexts == set(CONTEXTS)
    assert _producers() == set(PRODUCERS)
    assert set().union(*CONTEXTS.values(), *PRODUCERS.values()) == {*EXTERNAL, *PLAY, "pay"}


ONE = [modify("wind", "1.0")]
SOMEONE = f"where({CHANCE} < 0.5, friend, friend)"
FRIEND = member("friend", None, type="agent_ref")
#: For each command that can hold a draw, one that does. The other commands take only names.
COMMANDS: dict[CommandType, dict[str, Any]] = {
    CommandType.MODIFY: modify("wind", CHANCE),
    CommandType.LET: {"let": "luck", "value": CHANCE},
    CommandType.SAMPLE: SAMPLE,
    CommandType.SPAWN_EFFECT: {"spawn_effect": "gust", "target": SOMEONE, "intensity": 1.0},
    CommandType.INTERRUPT_EFFECT: {"interrupt_effect": "gust", "target": SOMEONE, "which": "all", "if_absent": "ignore"},
    CommandType.IF: {"if": f"{CHANCE} < 0.5", "then": ONE, "else": []},
    CommandType.FOR_EACH: {"for_each": SOMEONE, "do": ONE},
    CommandType.SWITCH: {"switch": CHANCE, "cases": [{"when": "0.5", "do": ONE}], "default": []},
    CommandType.PARALLEL: {"parallel": [modify("wind", CHANCE)]},
    CommandType.DELAY: {"delay": f"where({CHANCE} < 0.5, 1, 2)", "do": ONE},
    CommandType.SPAWN_ITEM: {"spawn_item": "apple", "position": "random", "quantity": 1, "do": []},
    CommandType.PLACE: {"place": "item", "position": "random"},
}
NAMES_ONLY = {CommandType.INSERT, CommandType.DISCARD, CommandType.ATTACH, CommandType.UNPLACE, CommandType.REMOVE_ITEM}


def test_every_command_and_operand_has_an_example():
    assert set(COMMANDS) | NAMES_ONLY == set(CommandType)
    # A new operand needs an example above. A place takes only a name, so its expression never compiles.
    operands = {field.name for field in fields(CommandNode) if field.name.endswith(("_ast", "_asts"))}
    drawn = {
        "value_ast",
        "target_ast",
        "sample_param_asts",
        "condition_ast",
        "collection_ast",
        "switch_ast",
        "case_asts",
        "delay_ticks_ast",
    }
    assert operands == drawn | {"position_ast"}


@pytest.mark.parametrize("kind", COMMANDS)
def test_a_draw_in_any_command_is_named(tmp_path, kind):
    pack = draw_pack(tmp_path, members=[WIND, FRIEND], effects=[effect("gust")], program=[COMMANDS[kind]])
    assert read(compile_pack(pack))[1] and all("item apple draws in a" in line for line in read(compile_pack(pack))[1])


@pytest.mark.parametrize(
    "nest",
    [
        lambda body: {"if": "true", "then": body, "else": []},
        lambda body: {"if": "true", "then": [], "else": body},
        lambda body: {"for_each": "all_agents", "do": body},
        lambda body: {"switch": "energy", "cases": [{"when": "1.0", "do": body}], "default": []},
        lambda body: {"switch": "energy", "cases": [{"when": f"{CHANCE}", "do": ONE}], "default": []},
        lambda body: {"switch": "energy", "cases": [{"when": "1.0", "do": []}], "default": body},
        lambda body: {"parallel": body},
        lambda body: {"delay": "1", "do": body},
        lambda body: {"sample": "uniform", "params": {"min": 0.0, "max": CHANCE}, "store_in": "wind"},
    ],
)
def test_a_draw_inside_another_command_is_named(tmp_path, nest):
    pack = draw_pack(tmp_path, members=[WIND], commands=[nest([modify("wind", CHANCE)])])
    _, unverified = read(compile_pack(pack))
    assert len(unverified) == 1 and "action NOTE draws in a" in unverified[0]


def _initial(pack: Path, root: Path) -> Path:
    with DemoRunner(pack, root / "run.db", root / "models", level_name=LEVEL, max_episodes=0) as runner:
        runner.run()
    return Path(runner.result.checkpoint["path"])


def test_two_policies_meet_every_external_input_alike_until_the_shorter_trial_ends(tmp_path):
    """Read every external kind in running worlds. WAIT lasts to the cap and the random policy runs out of energy first."""
    merged: dict[str, Any] = {}
    for _, changes in EXTERNAL.values():
        for key, value in changes.items():
            if isinstance(value, dict):
                merged[key] = {**merged.get(key, {}), **value}
            else:
                merged[key] = [*merged.get(key, ()), *value]
    pack = draw_pack(tmp_path, **merged)
    edit_yaml(pack / "levels" / LEVEL / "level.yaml", lambda d: d["level"]["episode"].update(time_limit=60))
    checkpoint = _initial(pack, tmp_path)
    wait, wander = (
        evaluate_policy(config=pack, level=LEVEL, checkpoint=checkpoint, episodes=2, overrides={}, baseline=name)
        for name in ("wait", "random")
    )
    sources = wait["comparison_contract"]["sources"]
    assert {source["site"] for source in sources} == {site for site, _ in EXTERNAL.values()}
    lengths = [(x["live_transitions"], y["live_transitions"]) for x, y in zip(wait["worlds"], wander["worlds"], strict=True)]
    assert any(x != y for x, y in lengths), lengths
    assert _inputs_match(wait, wander) == []
    # The worlds and episodes do differ from each other, so agreement above says something.
    first = [row["input_digests"][0]["digest"] for row in wait["worlds"]]
    assert len(set(first)) == len(first)


def rules_of(pack: Path, name: str) -> tuple[dict[str, str], list[str]]:
    return read(compile_pack(pack), name)


@pytest.mark.parametrize(
    ("expression", "extra", "external"),
    [
        ("clamp(amount + normal_dist(0.0, 5.0), 0.0, 100.0)", [], True),
        ("uniform(0.0, drift)", [("drift", "drift + 1.0")], True),
        ("uniform(0.0, 1.0 + mood)", [("mood", "fatigue")], False),
        ("uniform(0.0, 1.0 + mood)", [("mood", "level"), ("level", "mood + handled_amount")], True),
        ("where(alerted > 0.0, uniform(0.0, 1.0), amount)", [], False),
    ],
)
def test_a_draw_follows_every_value_it_is_worked_out_from(tmp_path, expression, extra, external):
    pack = transaction_pack(tmp_path / "pack")

    def change(document):
        members = document["groups"]["groups"][0]["members"]
        members.extend(member(name) for name, _ in extra)
        writes = document["rules"]["rules"][0]["writes"]
        writes[1]["expression"] = expression
        writes.extend(write(name, value) for name, value in extra)

    edit_yaml(pack / "world.yaml", change)
    sites, unverified = rules_of(pack, "L0")
    assert (set(sites) == {"rule:next_transaction:1"} and not unverified) is external
    assert bool(unverified) is not external


@pytest.mark.parametrize("stops", [[], ["tired"]])
def test_state_kept_between_episodes_is_shared_only_when_play_cannot_end_one(tmp_path, stops):
    pack = transaction_pack(tmp_path / "pack")

    def change(document):
        document["groups"]["groups"][0]["members"].append(member("walk", lifetime="persistent"))
        document["rules"]["rules"][0]["writes"].append(write("walk", "walk + uniform(0.0, 1.0)"))
        document["terminals"] = {"stops": stops, "conditions": [{"id": "tired", "when": "fatigue >= 1.0"}]}

    edit_yaml(pack / "world.yaml", change)
    sites, unverified = rules_of(pack, "L0")
    assert ("rule:next_transaction:2" in sites) is not bool(stops)
    assert [line for line in unverified if "walk carries over" in line] == (unverified if stops else [])


def test_an_effect_no_command_starts_draws_nothing_here(tmp_path):
    pack = draw_pack(tmp_path, effects=[effect("gust", duration=f"where({CHANCE} < 0.5, 2, 3)")])
    assert read(compile_pack(pack)) == ({}, [])


def test_the_published_weather_recipe_is_an_input(tmp_path):
    text = (ROOT / "docs/config-schemas/variables.md").read_text()
    block = next(part for part in text.split("```yaml\n") if "id: weather" in part).split("```")[0]
    (weather,) = yaml.safe_load(block)
    pack = transaction_pack(tmp_path / "pack")

    def change(document):
        document["stratum"]["temporal_support"] = "enabled"
        document["variables"]["declarations"].append(weather)

    edit_yaml(pack / "world.yaml", change)
    sites, unverified = rules_of(pack, "L0")
    assert sites["var:weather"] == "decision" and unverified == []
