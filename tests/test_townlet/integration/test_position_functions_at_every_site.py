"""Every site that admits a position function serves it its own world's positions, layout and substrate.

One scenario on a scratch copy of ``test/items_smoke`` with four worlds, each with its own
affordance layout and agent positions, run once for each position function. The function's
value at the beacon is read at every site that serves positions: an affordance command, an
effect spawned by one (``on_spawn`` and ``on_tick``), ``available_when``, item commands
(``take``, ``use``, a custom verb), an effect spawned by an item command, an agent
expression variable, a drive term and a drive potential. In every world the distance is
non-zero and differs from every other world's, and only some worlds act, so a site that read
another world's layout or positions (world 0's, say) would give a different value in at least
one world. The expected values come from the grid geometry written out here, not from the
engine. The last test holds this list to every read context that declares positions.

Positions are the ones after this step's movement. An agent's commands run on a step whose
action is the interaction or item action, so that agent did not move this step; an effect's
``on_tick``, an expression variable and the drive run on steps where it did, and read the
moved position.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from tests.test_townlet.helpers.group_declarations import append_members, group
from tests.test_townlet.helpers.manual_episode import start_named_action_episode
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.environment.viewer_world import ViewerWorld
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError
from townlet.vfs import namespace
from townlet.world.expression.functions import REQUIRES_POSITIONS

PACK = Path(__file__).resolve().parents[3] / "configs" / "test" / "items_smoke"
LEVEL = "L0_smoke"
DISTANCE = 'distance_to_affordance("beacon")'
# Each position function, as a scalar a probe variable and a drive term can hold.
FUNCTIONS = {
    "distance_to_affordance": DISTANCE,
    "in_range": 'where(in_range("beacon", 3.5), 1.0, 0.0)',
    "direction_to_affordance": 'gather(direction_to_affordance("beacon"), 0) * 10.0 + gather(direction_to_affordance("beacon"), 1)',
}
UNSET = -1.0
PROBES = (
    "probe_requires",
    "probe_command",
    "probe_command_spawn",
    "probe_tick",
    "probe_pickup",
    "probe_use",
    "probe_verb",
    "probe_item_spawn",
)

# Per world: the station the agent stands on and the beacon it measures to (a 5x5 manhattan
# grid). The station-to-beacon distances are 1, 2, 4 and 3; measured from world 0's beacon
# instead, worlds 1, 2 and 3 read 1, 3 and 5.
STATION = ((0, 0), (1, 1), (2, 2), (4, 0))
BEACON = ((0, 1), (3, 1), (4, 4), (1, 0))
APPLE = (3, 3)


def _manhattan(agent: tuple[int, int], beacon: tuple[int, int]) -> int:
    return abs(beacon[0] - agent[0]) + abs(beacon[1] - agent[1])


def _value(function: str, agent: tuple[int, int], beacon: tuple[int, int]) -> float:
    """``FUNCTIONS[function]`` on a 5x5 clamped manhattan grid, worked by hand."""
    distance = _manhattan(agent, beacon)
    if function == "distance_to_affordance":
        return float(distance)
    if function == "in_range":
        return 1.0 if distance <= 3.5 else 0.0
    # The displacement over its manhattan length (the scenario never reads it at the beacon),
    # rounded through float32 in the expression's order.
    dx, dy, length = (torch.tensor(float(v), dtype=torch.float32) for v in (beacon[0] - agent[0], beacon[1] - agent[1], distance))
    return ((dx / length) * 10.0 + dy / length).item()


def _edit(path: Path, change: Any) -> None:
    payload = yaml.safe_load(path.read_text())
    change(payload)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def _probe(name: str, expression: str | None = None) -> dict[str, Any]:
    declaration: dict[str, Any] = {
        "id": name,
        "scope": "agent",
        "type": "scalar",
        "lifetime": "episode",
        "expression": None,
        "readable_by": ["engine", "agent"],
        "writable_by": ["engine"],
        "exposed_to": [],
        "bounds": None,
        "initial_value": UNSET,
    }
    if expression is not None:
        declaration["expression"] = expression
    return declaration


def _write(variable: str, value: str) -> dict[str, str]:
    return {"modify": variable, "value": value}


def _effect(effect_id: str, on_spawn: list[dict[str, Any]], on_tick: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "id": effect_id,
        "scope": "agent",
        "duration": 10,
        "reapply_policy": "renew",
        "observable": False,
        "subject_disclosure": None,
        "on_spawn": on_spawn,
        "on_tick": on_tick,
        "on_despawn": [],
        "on_interrupt": [],
    }


def _pack(root: Path, function: str) -> Path:
    value = FUNCTIONS[function]
    pack = root / "items_smoke"
    shutil.copytree(PACK, pack, ignore=shutil.ignore_patterns(".compiled"))
    level = pack / "levels" / LEVEL

    _edit(pack / "groups.yaml", lambda p: p["groups"]["groups"].append(group("beacon", "affordance", [])))
    append_members(pack, [_probe(n) for n in PROBES] + [_probe("probe_expression", value)])

    def effects(p: dict[str, Any]) -> None:
        p["effects"]["effect_definitions"] += [
            _effect("from_station", [_write("probe_command_spawn", value)], [_write("probe_tick", value)]),
            _effect("from_item", [_write("probe_item_spawn", value)], []),
        ]
        p["effects"]["max_active_effects"]["agent"] = 2

    _edit(pack / "effects.yaml", effects)

    def items(p: dict[str, Any]) -> None:
        (apple,) = (item for item in p["items"]["item_types"] if item["id"] == "apple")
        apple["programs"]["take"] += [_write("probe_pickup", value)]
        apple["programs"]["use"] = [_write("probe_use", value), {"spawn_effect": "from_item", "target": "target", "intensity": 1.0}]
        apple["programs"]["probe"] = [_write("probe_verb", value)]
        p["items"]["actions"].append(
            dict(name="PROBE", description=None, source=dict(type="collection", path="bag", slot=None), where="true", run="probe")
        )

    _edit(pack / "items.yaml", items)

    def affordances(p: dict[str, Any]) -> None:
        (station,) = p["affordances"]["affordances"]
        # Closed only in world 2. Read from world 0's beacon, world 2 would be open for distance
        # and direction, world 3 closed for in_range.
        station["available_when"] = f"abs({value} - {_value(function, STATION[2], BEACON[2])}) > 0.25"
        station["interactions"]["on_start"] = [
            _write("probe_command", value),
            {"spawn_effect": "from_station", "target": "target", "intensity": 1.0},
            {"spawn_item": "medkit", "position": "target", "quantity": 1, "do": []},
        ]
        # At the beacon the function is read towards the station. ``requires`` fails only in
        # world 2; read from world 0's station, world 1 would fail too.
        toward_station = value.replace('"beacon"', '"energy_station"')
        beacon = {
            **station,
            "name": "beacon",
            "available_when": "true",
            "requires": f"abs({toward_station} - {_value(function, BEACON[2], STATION[2])}) > 0.25",
        }
        beacon["interactions"] = {"on_start": [_write("probe_requires", toward_station)], "per_tick": [], "on_completion": []}
        p["affordances"]["affordances"].append(beacon)

    _edit(level / "affordances.yaml", affordances)

    def arena(p: dict[str, Any]) -> None:
        p["arena"]["placement"]["affordances"]["beacon"] = {"type": "fixed", "at": [4, 4]}
        p["arena"]["spawn"] = {"type": "fixed", "at": [0, 0]}

    _edit(level / "arena.yaml", arena)

    def appearance(p: dict[str, Any]) -> None:
        for item in p["items_appearance"]["items"]:
            item["spawn_count"] = 1 if item["item_type"] == "apple" else 0
            if item["item_type"] == "apple":
                item["placement"] = {"mode": "fixed", "fixed_positions": [list(APPLE)]}

    _edit(level / "items.yaml", appearance)
    _edit(level / "level.yaml", lambda p: p["level"]["enabled_affordances"].append("beacon"))
    _edit(
        level / "drive.yaml",
        # The pack's terminal terms stay: each authored terminal (the meters' lethal ones) is paid.
        lambda p: p["drive"].update(
            extrinsic=[
                {"weight": "1.0", "eligibility": "continuing", "id": "distance", "kind": "step", "when": "true", "value": value},
                *(term for term in p["drive"]["extrinsic"] if term["kind"] == "terminal"),
            ],
            shaping=[{"id": "potential", "kind": "potential", "value": value}],
        ),
    )
    return pack


class Scenario:
    """The scratch environment, stepped through the sites in order; each reading is kept."""

    def __init__(self, pack: Path, function: str) -> None:
        self.function = function
        universe = UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
        ids = tuple(f"w{i}" for i in range(4))
        self.env = ViewerWorld.from_universe(
            universe,
            level_name=LEVEL,
            num_agents=4,
            device="cpu",
            world_roster=WorldRosterDeclaration(ids),
            training_seed=1,
            lane_world_ids=ids,
        )
        self.env.begin_viewer_episode()
        env = self.env
        slots = env.affordance_slots
        env.affordance_positions[:, slots["energy_station"]] = torch.tensor(STATION, dtype=env.affordance_positions.dtype)
        env.affordance_positions[:, slots["beacon"]] = torch.tensor(BEACON, dtype=env.affordance_positions.dtype)
        env.positions[:] = torch.tensor(STATION, dtype=env.positions.dtype)
        names = [action.name for action in env.action_space.actions]
        self.action = {name: names.index(name) for name in ("WAIT", "INTERACT", "GET", "USE_SLOT_0", "PROBE")}
        self.readings: dict[str, list[float] | list[bool]] = {}

    def move(self, delta: tuple[int, int]) -> int:
        deltas = self.env._movement_deltas.tolist()
        return deltas.index(list(delta))

    def step(self, actions: dict[int, int]) -> torch.Tensor:
        """One step; returns the rewards."""
        batch = torch.full((4,), self.action["WAIT"])
        for world, action in actions.items():
            batch[world] = action
        return self.env.step_viewer_episode(batch)[1]

    def components(self) -> tuple[list[float], list[float]]:
        """This step's drive ledger: the step term (extrinsic) and the potential term (shaping)."""
        ledger = self.env._last_reward_components
        return ledger["extrinsic"].tolist(), ledger["shaping"].tolist()

    def medkits(self) -> list[list[tuple[int, ...]]]:
        manager = self.env.item_manager
        return [[tuple(item.position) for item in manager.items_in_world(w) if item.item_type == "medkit"] for w in range(4)]

    def read(self, name: str) -> list[float]:
        return self.env.vfs_registry.get(name, reader="engine").tolist()

    def _geometry(self) -> list[tuple[tuple[int, int], tuple[int, int]]]:
        env = self.env
        beacons = env.affordance_positions[:, env.affordance_slots["beacon"]].tolist()
        return [(tuple(agent), tuple(beacon)) for agent, beacon in zip(env.positions.tolist(), beacons, strict=True)]

    def distances(self) -> list[float]:
        return [float(_manhattan(agent, beacon)) for agent, beacon in self._geometry()]

    def expected(self) -> list[float]:
        return [_value(self.function, agent, beacon) for agent, beacon in self._geometry()]

    def run(self) -> dict[str, Any]:
        env, act, out = self.env, self.action, self.readings
        out["function"] = self.function
        out["available_when"] = env.get_action_masks()[:, act["INTERACT"]].tolist()
        out["start_expected"] = self.expected()

        # Step 1: worlds 1 and 3 interact at their station; 0 and 2 wait. Nobody moves.
        self.step({1: act["INTERACT"], 3: act["INTERACT"]})
        out["step1_distances"], out["step1_expected"] = self.distances(), self.expected()
        out["probe_command"] = self.read("probe_command")
        out["probe_command_spawn"] = self.read("probe_command_spawn")
        out["probe_expression"] = self.read("probe_expression")
        out["drive"], out["potential"] = self.components()
        out["medkits"] = self.medkits()

        # Step 2: worlds 1 and 3 move; their effects tick at the moved position.
        before = self.distances()
        self.step({1: self.move((1, 0)), 3: self.move((-1, 0))})
        out["step2_before"], out["step2_distances"], out["step2_expected"] = before, self.distances(), self.expected()
        out["probe_tick"] = self.read("probe_tick")
        out["step2_expression"] = self.read("probe_expression")
        out["step2_drive"], out["step2_potential"] = self.components()

        # Steps 3-6: worlds 2 and 3 pick an apple up, world 3 moves, both run a verb and use it.
        env.positions[2:] = torch.tensor([APPLE, APPLE], dtype=env.positions.dtype)
        self.step({2: act["GET"], 3: act["GET"]})
        out["step3_distances"], out["step3_expected"] = self.distances(), self.expected()
        out["probe_pickup"] = self.read("probe_pickup")
        self.step({3: self.move((0, -1))})
        self.step({2: act["PROBE"], 3: act["PROBE"]})
        self.step({2: act["USE_SLOT_0"], 3: act["USE_SLOT_0"]})
        out["step6_distances"], out["step6_expected"] = self.distances(), self.expected()
        out["probe_verb"] = self.read("probe_verb")
        out["probe_use"] = self.read("probe_use")
        out["probe_item_spawn"] = self.read("probe_item_spawn")

        # Step 7: every agent stands on its beacon; worlds 1, 2 and 3 interact there, and the
        # beacon's ``requires`` admits only worlds 1 and 3.
        env.positions[:] = torch.tensor(BEACON, dtype=env.positions.dtype)
        self.step({1: act["INTERACT"], 2: act["INTERACT"], 3: act["INTERACT"]})
        out["probe_requires"] = self.read("probe_requires")
        return out


@pytest.fixture(scope="module", params=sorted(FUNCTIONS))
def readings(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return Scenario(_pack(tmp_path_factory.mktemp("position_sites"), request.param), request.param).run()


def _acting(values: list[float], worlds: set[int]) -> list[float]:
    return [v if w in worlds else UNSET for w, v in enumerate(values)]


def test_the_scenario_discriminates_worlds(readings: dict[str, Any]) -> None:
    """Every reading below is a non-zero distance, different in every world it is read in."""
    for key, worlds in (
        ("step1_distances", range(4)),
        ("step2_distances", (1, 3)),
        ("step3_distances", (2, 3)),
        ("step6_distances", (2, 3)),
    ):
        values = [readings[key][w] for w in worlds]
        assert all(v > 0 for v in values) and len(set(values)) == len(values), (key, readings[key])
    assert readings["step1_distances"] == [1.0, 2.0, 4.0, 3.0]
    # The moving worlds' distances change with the move.
    assert [readings["step2_before"][w] != readings["step2_distances"][w] for w in (1, 3)] == [True, True]


def test_available_when(readings: dict[str, Any]) -> None:
    start = readings["start_expected"]
    assert readings["available_when"] == [abs(v - start[2]) > 0.25 for v in start] == [True, True, False, True]


def test_requires(readings: dict[str, Any]) -> None:
    """World 2 interacts at its beacon but fails ``requires``, so its command never runs."""
    toward_station = [_value(readings["function"], BEACON[w], STATION[w]) for w in range(4)]
    assert readings["probe_requires"] == _acting(toward_station, {1, 3})


def test_affordance_command(readings: dict[str, Any]) -> None:
    assert readings["probe_command"] == _acting(readings["step1_expected"], {1, 3})


def test_effect_spawned_by_an_affordance_command(readings: dict[str, Any]) -> None:
    assert readings["probe_command_spawn"] == _acting(readings["step1_expected"], {1, 3})


def test_effect_on_tick_reads_the_position_after_this_steps_movement(readings: dict[str, Any]) -> None:
    assert readings["probe_tick"] == _acting(readings["step2_expected"], {1, 3})


def test_item_commands(readings: dict[str, Any]) -> None:
    assert readings["probe_pickup"] == _acting(readings["step3_expected"], {2, 3})
    assert readings["probe_verb"] == _acting(readings["step6_expected"], {2, 3})
    assert readings["probe_use"] == _acting(readings["step6_expected"], {2, 3})


def test_effect_spawned_by_an_item_command(readings: dict[str, Any]) -> None:
    assert readings["probe_item_spawn"] == _acting(readings["step6_expected"], {2, 3})


def test_agent_expression_variable(readings: dict[str, Any]) -> None:
    assert readings["probe_expression"] == readings["step1_expected"]
    assert readings["step2_expression"] == readings["step2_expected"]


def test_drive_term(readings: dict[str, Any]) -> None:
    assert readings["drive"] == readings["step1_expected"]
    assert readings["step2_drive"] == readings["step2_expected"]


def _potential(before: list[float], after: list[float]) -> list[float]:
    """``gamma * phi(s') - phi(s)`` in float32, gamma being the level learner's 0.99."""
    phi, successor = (torch.tensor(values, dtype=torch.float32) for values in (before, after))
    return (0.99 * successor - phi).double().tolist()


def test_drive_potential(readings: dict[str, Any]) -> None:
    """phi(s) is read at the step's entry and phi(s') after its movement."""
    assert readings["potential"] == _potential(readings["start_expected"], readings["step1_expected"])
    assert readings["step2_potential"] == _potential(readings["step1_expected"], readings["step2_expected"])


def test_spawn_item_at_target_from_an_affordance_command(readings: dict[str, Any]) -> None:
    """``position: target`` in an affordance command is the interacting agent: its own world's
    agent, at its position after this step's movement (it stands on the affordance)."""
    assert readings["medkits"] == [[], [STATION[1]], [], [STATION[3]]]


def test_a_global_expression_refuses_a_position_function(tmp_path: Path) -> None:
    """A position function returns one value per agent. The compiler directs the author
    to the agent group's members."""
    pack = _pack(tmp_path, "distance_to_affordance")
    append_members(pack, [{**_probe("global_probe", DISTANCE), "scope": "global"}])
    with pytest.raises(CompilationError, match="Move 'global_probe' to the agent group's members"):
        UniverseCompiler().compile(pack, use_cache=False, write_cache=False)


@pytest.mark.parametrize("function", sorted(FUNCTIONS))
def test_movement_functions_read_the_start_and_then_the_new_place(tmp_path: Path, function: str) -> None:
    """Both read through a pure helper, whose body reads positions too."""
    pack = _pack(tmp_path, function)
    append_members(pack, [_probe("probe_move"), _probe("probe_after_move")])
    body = {"parameters": {}, "returns": "scalar", "writes": [], "body": [{"return": FUNCTIONS[function]}]}
    decide = {"parameters": {"move": "vector"}, "returns": "vector", "writes": ["probe_move"]}
    decide["body"] = [{"modify": "probe_move", "value": "here()"}, {"return": "move"}]
    react = {"parameters": dict.fromkeys(("asked", "decided", "travelled"), "vector"), "returns": None, "writes": ["probe_after_move"]}
    react["body"] = [{"modify": "probe_after_move", "value": "here()"}]
    functions = [{"name": name, **fields} for name, fields in (("here", body), ("decide", decide), ("react", react))]
    _edit(pack / "functions.yaml", lambda p: p["functions"].update(functions=functions))
    _edit(pack / "movement.yaml", lambda p: p["movement"]["attachments"][0].update(move="decide", after_move="react"))
    scenario = Scenario(pack, function)
    start = scenario.expected()
    scenario.step({1: scenario.move((0, 1)), 3: scenario.move((0, 1))})
    landed = scenario.expected()
    assert start[3] != landed[3]
    assert scenario.read("probe_move") == start
    assert scenario.read("probe_after_move") == landed


# Every read context that carries positions, by label, and the tests above that evaluate a
# position function in it.
SERVED = {
    "a global variable expression": ("test_a_global_expression_refuses_a_position_function",),
    "an agent variable expression": ("test_agent_expression_variable",),
    "a drive term": ("test_drive_term",),
    "a drive potential": ("test_drive_potential",),
    "an interaction pipeline": ("test_item_commands",),
    "an affordance's own pipeline (its commands, available_when and requires)": (
        "test_affordance_command",
        "test_available_when",
        "test_requires",
    ),
    "a function body": ("test_movement_functions_read_the_start_and_then_the_new_place",),
    "a move function": ("test_movement_functions_read_the_start_and_then_the_new_place",),
    "an after-move function": ("test_movement_functions_read_the_start_and_then_the_new_place",),
    "an effect duration": ("test_shared_position_fallbacks_follow_the_executing_level_after_cache_load",),
    "an effect pipeline": (
        "test_effect_spawned_by_an_affordance_command",
        "test_effect_on_tick_reads_the_position_after_this_steps_movement",
        "test_effect_spawned_by_an_item_command",
    ),
}


def test_every_context_that_carries_positions_is_evaluated_here() -> None:
    """A context that declares positions must be served them: a new one fails here until a
    test above evaluates a position function in it."""
    declared = {
        context.label
        for context in vars(namespace).values()
        if isinstance(context, namespace.ReadContext) and REQUIRES_POSITIONS in context.carries
    }
    assert declared == set(SERVED)
    for tests in SERVED.values():
        assert all(callable(globals().get(name)) for name in tests), tests


WITH_STATION = "L1_station"
STATION_DISTANCE = 'distance_to_affordance("energy_station", -7)'
STATION_HEADING = 'direction_to_affordance("energy_station", idle_heading)'


def _two_levels(root: Path) -> Path:
    """Only the second level deploys the station and uses the pack's original, strict drive."""
    pack = shutil.copytree(PACK, root / "two_levels", ignore=shutil.ignore_patterns(".compiled"))
    early = pack / "levels" / LEVEL
    _edit(early / "arena.yaml", lambda d: d["arena"].update(spawn={"type": "fixed", "at": [0, 0]}))

    def appearance(d: dict) -> None:
        for item in d["items_appearance"]["items"]:
            item["spawn_count"] = 1 if item["item_type"] == "apple" else 0
            if item["item_type"] == "apple":
                item["placement"] = {"mode": "fixed", "fixed_positions": [[0, 0]]}

    _edit(early / "items.yaml", appearance)
    late = shutil.copytree(early, early.parent / WITH_STATION)
    _edit(late / "run.yaml", lambda d: d["run"]["envelope"].update(output_subdir=WITH_STATION))
    _edit(early / "level.yaml", lambda d: d["level"].update(enabled_affordances=[]))
    _edit(early / "arena.yaml", lambda d: d["arena"]["placement"].update(affordances={}))
    _edit(early / "drive.yaml", lambda d: d["drive"].update(shaping=[]))
    declarations = [
        {**_probe("idle_heading"), "type": "vec2i", "initial_value": [-3, 4]},
        _probe("range_now", STATION_DISTANCE),
        _probe("heading_now", f"gather({STATION_HEADING}, 0)"),
        _probe("near_now", 'where(in_range("energy_station", 10), 1.0, 0.0)'),
        _probe("via_action"),
        _probe("via_effect"),
        _probe("via_item"),
    ]
    append_members(pack, declarations)
    return pack


def test_shared_position_fallbacks_follow_the_executing_level_after_cache_load(tmp_path: Path) -> None:
    pack = _two_levels(tmp_path)

    def effects(d: dict) -> None:
        look = _effect("look", [_write("via_effect", f"gather({STATION_HEADING}, 1)")], [])
        look["duration"] = f"abs({STATION_DISTANCE}) + 1"
        d["effects"]["effect_definitions"].append(look)
        d["effects"]["max_active_effects"]["agent"] = 1

    _edit(pack / "effects.yaml", effects)
    commands = [_write("via_action", STATION_DISTANCE), {"spawn_effect": "look", "target": "target", "intensity": 1.0}]
    _edit(pack / "actions.yaml", lambda d: d["actions"]["custom_actions"][0].update(commands=commands))
    _edit(pack / "items.yaml", lambda d: d["items"]["item_types"][0]["programs"]["take"].extend([_write("via_item", STATION_DISTANCE)]))
    compiled = UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
    artifact = tmp_path / "spatial.msgpack"
    compiled.save_to_cache(artifact)
    for universe in (compiled, CompiledUniverse.load_from_cache(artifact)):
        # From (0, 0) to (1, 1) on a Manhattan grid, distance 2 and direction (0.5, 0.5).
        for level, distance, dx, dy, near in ((LEVEL, -7.0, -3.0, 4.0, 0.0), (WITH_STATION, 2.0, 0.5, 0.5, 1.0)):
            env, step = start_named_action_episode(universe, level=level, worlds=("a", "b", "c"))

            def read(name: str) -> list[float]:
                return env.vfs_registry.get(name, reader="engine").tolist()

            assert read("range_now") == [distance] * 3
            assert read("heading_now") == [dx] * 3
            assert read("near_now") == [near] * 3
            step("WAIT")
            assert read("via_action") == [distance] * 3
            assert read("via_effect") == [dy] * 3
            assert env.effect_manager is not None
            for world in range(3):
                (look,) = env.effect_manager.effects_in_world(world)
                assert look.duration_total == abs(distance) + 1
            step("GET")
            assert read("via_item") == [distance] * 3


def test_disabled_shared_commands_still_need_a_fallback_and_a_declared_name(tmp_path: Path) -> None:
    pack = _two_levels(tmp_path)
    # Only the later level enables CHECK and spawns apples.
    early, late = (pack / "levels" / name for name in (LEVEL, WITH_STATION))
    _edit(late / "level.yaml", lambda d: d["level"]["enabled_actions"]["custom"].append("CHECK"))
    _edit(early / "items.yaml", lambda d: d["items_appearance"]["items"][0].update(spawn_count=0, placement={"mode": "random"}))
    strict = 'where(in_range("energy_station", 10), distance_to_affordance("energy_station"), 0.0)'
    unknown = 'gather(direction_to_affordance("typo", idle_heading), 0)'

    def check_action(d: dict) -> None:
        actions = d["actions"]["custom_actions"]
        actions.append({**actions[0], "name": "CHECK", "commands": [_write("via_action", strict)]})

    _edit(pack / "actions.yaml", check_action)
    _edit(pack / "items.yaml", lambda d: d["items"]["item_types"][0]["programs"]["take"].extend([_write("via_item", strict)]))
    append_members(pack, [_probe("bad_heading", unknown)])
    with pytest.raises(CompilationError) as exc:
        UniverseCompiler().compile(pack, use_cache=False, write_cache=False)

    expected = {
        "actions.yaml": ("EXPRESSION-AFFORDANCE-UNDEPLOYED", "value", strict),
        "items.yaml": ("EXPRESSION-AFFORDANCE-UNDEPLOYED", "value", strict),
        "groups.yaml": ("EXPRESSION-AFFORDANCE-UNKNOWN", "expression", unknown),
    }
    for issue in exc.value.issues:
        assert issue.location is not None
        path, line = issue.location.rsplit(":", 1)
        code, field, value = expected.pop(Path(path).name)
        assert issue.code == code and value in issue.message
        # A long expression may wrap onto the next YAML line. Check the start of the authored field.
        source = Path(path).read_text().splitlines()[int(line) - 1].strip()
        assert source.startswith(f"{field}: ") and f"{field}: {value}".startswith(source)
        if code == "EXPRESSION-AFFORDANCE-UNDEPLOYED":
            assert LEVEL in issue.message and WITH_STATION not in issue.message and "fallback" in issue.message
    assert not expected
