"""A custom action runs a command list, and a spawn cycle that cannot stop refuses.

A custom action's ``commands`` run in the movement engine step, in each world where the action
acted (chosen, live and legal on entry), and commit as one unit there. Which command kinds a
site runs is decided by one admission table that every site reads. An effect spawn cycle whose
every member re-runs ``on_spawn`` when re-applied refuses at compile; one that a condition
keeps open fails at run time naming its cycle.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
import yaml

from tests.test_townlet.helpers.group_declarations import agent_members
from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from townlet.effects.schema import OBJECT_WRITES, CommandType
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError

CONFIGS = Path(__file__).resolve().parents[4] / "configs"
ITEMS = CONFIGS / "test" / "items_smoke"
LEVEL = "L0_smoke"
APPLES = 2.0


def _yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text())


def _dump(path: Path, payload: Any) -> None:
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def _effect(effect_id: str, policy: str, on_spawn: list[dict]) -> dict:
    return {
        "id": effect_id,
        "scope": "agent",
        "duration": 5,
        "reapply_policy": policy,
        "observable": False,
        "subject_disclosure": None,
        "on_spawn": on_spawn,
        "on_tick": [],
        "on_despawn": [],
        "on_interrupt": [],
    }


def _spawn(effect_id: str) -> dict:
    return {"spawn_effect": effect_id, "target": "self", "intensity": 1.0}


def _pack(
    tmp_path: Path,
    commands: list[dict],
    *,
    effects: tuple[dict, ...] = (),
    temporal: bool = False,
    affordance_commands: list[dict] | None = None,
) -> Path:
    """items_smoke with an agent variable ``apples`` (2.0), the agent effect ``sated``, any
    further ``effects``, and the custom action ``EAT`` (legal while ``apples > 0``) running
    ``commands``."""
    pack = tmp_path / "pack"
    shutil.copytree(ITEMS, pack, ignore=shutil.ignore_patterns(".compiled"))
    variables = _yaml(pack / "groups.yaml")
    agent_members(variables).append(
        {
            "id": "apples",
            "type": "scalar",
            "lifetime": "episode",
            "expression": None,
            "readable_by": ["engine"],
            "writable_by": ["engine"],
            "exposed_to": [],
            "bounds": None,
            "initial_value": APPLES,
        }
    )
    _dump(pack / "groups.yaml", variables)
    declared = _yaml(pack / "effects.yaml")
    declared["effects"]["effect_definitions"].extend([_effect("sated", "renew", []), *effects])
    declared["effects"]["max_active_effects"]["agent"] = 4
    _dump(pack / "effects.yaml", declared)
    actions = _yaml(pack / "actions.yaml")
    actions["actions"]["custom_actions"].append(
        {"name": "EAT", "when": "apples > 0", "description": "Eat an apple", "writes": [], "source_affordance": None, "commands": commands}
    )
    _dump(pack / "actions.yaml", actions)
    level_path = pack / "levels" / LEVEL / "level.yaml"
    level_doc = _yaml(level_path)
    level_doc["level"]["enabled_actions"] = {"custom": ["WAIT", "EAT"]}
    _dump(level_path, level_doc)
    if temporal:
        stratum = _yaml(pack / "stratum.yaml")
        stratum["stratum"]["temporal_support"] = "enabled"
        _dump(pack / "stratum.yaml", stratum)
    if affordance_commands is not None:
        affordances_path = pack / "levels" / LEVEL / "affordances.yaml"
        affordances = _yaml(affordances_path)
        affordances["affordances"]["affordances"][0]["interactions"]["on_start"] = affordance_commands
        _dump(affordances_path, affordances)
    return pack


def _compile(pack: Path) -> CompiledUniverse:
    return UniverseCompiler().compile(pack, use_cache=False)


def _run(universe: CompiledUniverse, plan: list[list[str]]):
    """Step ``plan`` (one action name per world per tick); the env after the last step."""
    worlds = len(plan[0])
    env, step = start_vector_action_episode(universe, level=LEVEL, worlds=tuple(f"eat-{i}" for i in range(worlds)))
    for names in plan:
        step(torch.tensor([env.action_ids[name] for name in names], dtype=torch.long))
    return env


def _apples(env) -> list[float]:
    return env.vfs_registry.get("apples", reader="engine").tolist()


EAT_AN_APPLE = [{"modify": "apples", "value": "apples - 1"}, {"spawn_effect": "sated", "target": "target", "intensity": 1.0}]


def test_a_custom_actions_list_runs_in_each_world_where_it_acted(tmp_path: Path) -> None:
    """``when: apples > 0``, ``apples - 1`` and a spawn on the actor, in a three-world batch:
    worlds 0 and 2 eat their two apples, after which EAT is illegal there; world 1 waits and
    keeps its apples and no effect."""
    universe = _compile(_pack(tmp_path, EAT_AN_APPLE))
    env = _run(universe, [["EAT", "WAIT", "EAT"]] * 2)
    assert _apples(env) == [0.0, APPLES, 0.0]
    eat = env.action_ids["EAT"]
    assert env._build_action_masks()[:, eat].tolist() == [False, True, False]
    carriers = [[effect.effect_id for effect in env.effect_manager.agent_effects.get(world, [])] for world in range(3)]
    assert carriers == [["sated"], [], ["sated"]]


def test_world0s_custom_action_list_commits_no_other_world(tmp_path: Path) -> None:
    universe = _compile(_pack(tmp_path, [*EAT_AN_APPLE, {"modify": "energy", "value": "energy + 0.6"}]))

    def run(world0: list[str]) -> list[dict[str, torch.Tensor]]:
        env, step = start_vector_action_episode(universe, level=LEVEL, worlds=("d-0", "d-1", "d-2"))
        trace = []
        for name in world0:
            actions = torch.tensor([env.action_ids[name], env.action_ids["WAIT"], env.action_ids["WAIT"]], dtype=torch.long)
            result = step(actions)
            trace.append(
                {
                    "obs": result.observations[1:].clone(),
                    "rewards": result.rewards[1:].clone(),
                    "agent": env.vfs_registry.agent_state()[1:].clone(),
                    "apples": env.vfs_registry.get("apples", reader="engine")[1:].clone(),
                }
            )
        return trace

    quiet, loud = run(["WAIT"] * 3), run(["EAT", "EAT", "WAIT"])
    for tick, (a, b) in enumerate(zip(quiet, loud, strict=True)):
        for key in a:
            assert torch.equal(a[key], b[key]), (tick, key)


#: One command of each kind, as a custom action authors it; each reads or writes ``apples``.
EVERY_KIND: dict[CommandType, list[dict]] = {
    CommandType.MODIFY: [{"modify": "apples", "value": "apples - 1"}],
    CommandType.LET: [{"let": "left", "value": "apples - 1"}, {"modify": "apples", "value": "left"}],
    CommandType.SPAWN_EFFECT: [{"spawn_effect": "sated", "target": "target", "intensity": 1.0}],
    CommandType.INTERRUPT_EFFECT: [
        {"spawn_effect": "sated", "target": "target", "intensity": 1.0},
        {"interrupt_effect": "sated", "target": "target", "which": "all", "if_absent": "error"},
    ],
    CommandType.SPAWN_ITEM: [{"spawn_item": "apple", "position": "target", "quantity": 1, "do": []}],
    CommandType.INSERT: [{"insert": "item", "into": "bag", "slot": None}],
    CommandType.DISCARD: [{"insert": "item", "into": "bag", "slot": None}, {"discard": "item", "from": "bag"}],
    CommandType.PLACE: [{"unplace": "item"}, {"for_each": "all_agents", "do": [{"place": "item", "position": "target"}]}],
    CommandType.ATTACH: [{"for_each": "all_agents", "do": [{"attach": "item", "to": "target"}]}],
    CommandType.UNPLACE: [{"unplace": "item"}],
    CommandType.REMOVE_ITEM: [{"remove_item": "item"}],
    CommandType.SAMPLE: [{"sample": "uniform", "params": {"min": 0.0, "max": 1.0}, "store_in": "apples"}],
    CommandType.IF: [{"if": "apples > 1", "then": [{"modify": "apples", "value": "apples - 1"}], "else": []}],
    CommandType.FOR_EACH: [{"for_each": "all_agents", "do": [{"modify": "apples", "value": "apples - 1"}]}],
    CommandType.SWITCH: [
        {"switch": "apples", "cases": [{"when": "2.0", "do": [{"modify": "apples", "value": "apples - 1"}]}], "default": []}
    ],
    CommandType.PARALLEL: [{"parallel": [{"modify": "apples", "value": "apples - 1"}]}],
    CommandType.DELAY: [{"delay": "1", "do": [{"modify": "apples", "value": "apples - 1"}]}],
}


def test_every_command_kind_is_decided_for_custom_actions() -> None:
    from townlet.effects.sites import ADMISSION, CommandSite

    assert set(EVERY_KIND) == set(CommandType)
    assert {kind for site, kind in ADMISSION if site is CommandSite.CUSTOM_ACTION} == set(CommandType)


@pytest.mark.parametrize("kind", list(EVERY_KIND), ids=lambda kind: kind.value)
def test_every_command_kind_compiles_and_runs_in_a_custom_action(tmp_path: Path, kind: CommandType) -> None:
    """Each kind the table admits at a custom action compiles there and runs in a batch where
    worlds 0 and 2 act; world 1, which waits, is untouched."""
    commands = EVERY_KIND[kind]
    if kind in OBJECT_WRITES:
        # An empty member loop would never run the command under test.
        body = [{"modify": "apples", "value": "apples - 1"}, *commands]
        commands = [{"spawn_item": "apple", "position": "target", "quantity": 1, "do": body}]
    universe = _compile(_pack(tmp_path, commands, temporal=kind is CommandType.DELAY))
    env = _run(universe, [["EAT", "WAIT", "EAT"], ["WAIT", "WAIT", "WAIT"]])
    assert _apples(env)[1] == APPLES
    if kind in OBJECT_WRITES:
        assert _apples(env) == [APPLES - 1, APPLES, APPLES - 1]


SITES = ("custom_action", "effect", "affordance", "item")


def _site_pack(tmp_path: Path, site: str) -> tuple[Path, str]:
    """A pack with a ``modify`` command authored at ``site``, and the file it is authored in."""
    command = {"modify": "apples", "value": "apples - 1"}
    if site == "custom_action":
        return _pack(tmp_path, [command]), "actions.yaml"
    if site == "effect":
        return _pack(tmp_path, [], effects=(_effect("hungry", "renew", [command]),)), "effects.yaml"
    if site == "affordance":
        return _pack(tmp_path, [], affordance_commands=[command]), "affordances.yaml"
    pack = _pack(tmp_path, [])
    items = _yaml(pack / "items.yaml")
    items["items"]["item_types"][0]["programs"]["use"] = [command]
    _dump(pack / "items.yaml", items)
    return pack, "items.yaml"


@pytest.mark.parametrize("site", SITES)
def test_every_site_reads_the_admission_table(tmp_path: Path, site: str) -> None:
    """Withdraw ``modify`` from one site in the table: a ``modify`` there refuses at its line."""
    from townlet.effects.sites import ADMISSION, CommandSite

    pack, authored_in = _site_pack(tmp_path, site)
    table = dict(ADMISSION)
    command_site = CommandSite[site.upper()]
    table[(command_site, CommandType.MODIFY)] = False
    with patch("townlet.effects.sites.ADMISSION", table), pytest.raises(CompilationError) as refused:
        _compile(pack)
    issues = [issue for issue in refused.value.issues if "does not admit `modify`" in issue.message]
    assert issues
    for issue in issues:
        assert command_site.value in issue.message
        assert f"{authored_in}:" in str(issue.location)


def test_a_custom_actions_list_compiles_into_a_reloaded_artifact(tmp_path: Path) -> None:
    pack = _pack(tmp_path, EAT_AN_APPLE)
    compiled = UniverseCompiler().compile(pack, use_cache=True)
    reloaded = UniverseCompiler().compile(pack, use_cache=True)
    assert compiled.get_level(LEVEL).interactions.custom_actions == reloaded.get_level(LEVEL).interactions.custom_actions
    assert len(reloaded.get_level(LEVEL).interactions.custom_actions["EAT"]) == 2
    env = _run(reloaded, [["EAT", "WAIT"]])
    assert _apples(env) == [APPLES - 1, APPLES]


def test_an_unknown_write_target_is_reported_at_the_writes_line(tmp_path: Path) -> None:
    pack = _pack(tmp_path, [])
    actions = _yaml(pack / "actions.yaml")
    (eat,) = [action for action in actions["actions"]["custom_actions"] if action["name"] == "EAT"]
    eat["writes"] = [
        {
            "variable_id": "pears",
            "expression": "1.0",
            "condition": None,
            "composition": "overwrite",
            "phase": "after_interactions",
            "priority": 0,
            "clamp": None,
            "telemetry_label": "pears",
        }
    ]
    _dump(pack / "actions.yaml", actions)
    lines = (pack / "actions.yaml").read_text().splitlines()
    write_line = next(number for number, line in enumerate(lines, start=1) if "variable_id: pears" in line)
    with pytest.raises(CompilationError) as refused:
        _compile(pack)
    (issue,) = [issue for issue in refused.value.issues if "pears" in issue.message]
    assert str(issue.location).endswith(f"actions.yaml:{write_line}")


# --- the spawn-cycle floor ---------------------------------------------------------------------

REFUSED_CYCLES = {
    "stack self-cycle": ((_effect("echo", "stack", [_spawn("echo")]),), "`echo` -> `echo`"),
    "replace pair": (
        (_effect("ping", "replace", [_spawn("pong")]), _effect("pong", "replace", [_spawn("ping")])),
        "`ping` -> `pong` -> `ping`",
    ),
    "stack and replace through a parallel branch": (
        (_effect("ping", "stack", [{"parallel": [_spawn("pong")]}]), _effect("pong", "replace", [_spawn("ping")])),
        "`ping` -> `pong` -> `ping`",
    ),
}


@pytest.mark.parametrize("name", list(REFUSED_CYCLES))
def test_a_catalog_only_cycle_that_cannot_stop_refuses_naming_its_members(tmp_path: Path, name: str) -> None:
    effects, members = REFUSED_CYCLES[name]
    with pytest.raises(CompilationError) as refused:
        _compile(_pack(tmp_path, [], effects=effects))
    (issue,) = [issue for issue in refused.value.issues if issue.code == ErrorCode.EFFECT_SPAWN_CYCLE]
    assert members in issue.message
    for way_out in ("`delay`", "merge or renew", "condition"):
        assert way_out in issue.message
    assert "effects.yaml:" in str(issue.location)


OPEN_CYCLES = {
    "merge": (_effect("echo", "merge", [_spawn("echo")]),),
    "renew": (_effect("ping", "renew", [_spawn("pong")]), _effect("pong", "stack", [_spawn("ping")])),
}


@pytest.mark.parametrize("policy", list(OPEN_CYCLES))
def test_a_merge_or_renew_cycle_compiles_and_stops(tmp_path: Path, policy: str) -> None:
    effects = OPEN_CYCLES[policy]
    first = effects[0]["id"]
    universe = _compile(_pack(tmp_path, [{"spawn_effect": first, "target": "target", "intensity": 1.0}], effects=effects))
    env = _run(universe, [["EAT", "WAIT"]])
    assert {effect.effect_id for effect in env.effect_manager.agent_effects[0]} == {effect["id"] for effect in effects}
    assert env.effect_manager.agent_effects.get(1, []) == []


def test_a_delayed_or_conditional_cycle_compiles(tmp_path: Path) -> None:
    delayed = _effect("later", "replace", [{"delay": "1", "do": [_spawn("later")]}])
    conditional = _effect("maybe", "stack", [{"if": "apples > 5", "then": [_spawn("maybe")], "else": []}])
    _compile(_pack(tmp_path, [], effects=(delayed, conditional), temporal=True))


def test_a_conditional_cycle_that_reaches_the_depth_limit_fails_naming_its_cycle(tmp_path: Path) -> None:
    """A replace self-cycle under a condition that holds: the step raises, naming the world, the
    cycle and the depth, and no world goes on as if the cascade had been cut short."""
    loop = _effect("loop", "replace", [{"if": "apples >= 0", "then": [_spawn("loop")], "else": []}])
    universe = _compile(_pack(tmp_path, [{"spawn_effect": "loop", "target": "target", "intensity": 1.0}], effects=(loop,)))
    env, step = start_vector_action_episode(universe, level=LEVEL, worlds=("c-0", "c-1"))
    with pytest.raises(RuntimeError) as failed:
        step(torch.tensor([env.action_ids["WAIT"], env.action_ids["EAT"]], dtype=torch.long))
    message = str(failed.value)
    assert "world 1" in message
    assert "at depth 10 reached `execution_limits.max_cascade_depth` 10 declared at " in message
    assert "effects.yaml:" in message
    assert "The cycle `loop` -> `loop`" in message


def test_check_restores_a_delayed_command_bound_to_the_live_effect(tmp_path: Path) -> None:
    from townlet.config.world_roster import WorldRosterDeclaration
    from townlet.environment.viewer_world import ViewerWorld
    from townlet.universe.behavior_check import _apply, _restore_branch, _world_state, check

    timer = _effect("timer", "renew", [{"delay": "2", "do": [{"modify": "apples", "value": "1.0 * elapsed_ticks"}]}])
    universe = _compile(_pack(tmp_path, [{**_spawn("timer"), "target": "target"}], effects=(timer,), temporal=True))

    def viewer():
        world = ViewerWorld.from_universe(
            universe,
            level_name=LEVEL,
            num_agents=1,
            device="cpu",
            world_roster=WorldRosterDeclaration(("check",)),
            training_seed=7,
            lane_world_ids=("check",),
        )
        world.begin_viewer_episode()
        return world

    source, branch = viewer(), viewer()
    _apply(source, source.action_ids["EAT"], 100)
    _restore_branch(source, branch)
    pending = next(iter(branch.delayed_commands.scheduler.pending.values()))[0]
    live = branch.effect_manager.agent_effects[0][0]
    assert pending.context_overrides["effect"] is live
    assert live is not source.effect_manager.agent_effects[0][0]
    for _ in range(2):
        _apply(branch, branch.action_ids["WAIT"], 100)
        assert live.elapsed_ticks == source.effect_manager.agent_effects[0][0].elapsed_ticks + 1
        _apply(source, source.action_ids["WAIT"], 100)
        assert _world_state(source) == _world_state(branch)
    assert not branch.delayed_commands.scheduler.pending
    assert check(universe, level_name=LEVEL, ticks=4, seed=7).sampled_ticks == 4
