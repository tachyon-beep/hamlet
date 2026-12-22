"""A command pipeline draws from its world's stream whether or not the pack defines an effect.

The per-world command stream belongs to the environment. A pack that defines no effect
can still ``sample`` and call ``uniform`` / ``normal_dist`` in a custom action's or an
affordance's commands; the draws repeat under one seed, are bound to each episode's identity,
and world 0's draws never move another world's.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from tests.test_townlet.helpers.execution_limits import declare_no_effects
from tests.test_townlet.helpers.group_declarations import agent_members
from tests.test_townlet.helpers.manual_episode import create_world_environment, start_manual_episode, start_vector_action_episode
from tests.test_townlet.regressions.fixtures.episode_lanes import build_authored_parent, step_named_actions
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler

CONFIGS = Path(__file__).resolve().parents[4] / "configs"
SOURCE = CONFIGS / "test" / "token_transfer_a"
LEVEL = "L0_transfer"
DRAWN = ("rolled", "rolled_fn", "rested", "rested_fn")


def _yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text())


def _dump(path: Path, payload: Any) -> None:
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def _variable(variable_id: str) -> dict:
    return {
        "id": variable_id,
        "type": "scalar",
        "lifetime": "episode",
        "expression": None,
        "readable_by": ["engine"],
        "writable_by": ["engine"],
        "exposed_to": [],
        "bounds": None,
        "initial_value": 0.0,
    }


def _draws(sampled: str, called: str) -> list[dict]:
    """A ``sample`` command and a drawing function, each accumulated so every draw is kept."""
    return [
        {"sample": "uniform", "params": {"min": 0.0, "max": 1.0}, "store_in": "scratch"},
        {"modify": sampled, "value": f"{sampled} + scratch"},
        {"modify": called, "value": f"{called} + uniform(0.0, 1.0) + normal_dist(0.0, 1.0)"},
    ]


@pytest.fixture(scope="module")
def pack(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """``token_transfer_a`` (no effect defined, two worlds) with a custom action ``ROLL``
    and the affordance ``BED`` that both draw, and every agent spawned on ``BED``."""
    pack = tmp_path_factory.mktemp("draws") / "pack"
    shutil.copytree(SOURCE, pack, ignore=shutil.ignore_patterns(".compiled"))
    assert _yaml(pack / "effects.yaml")["effects"]["effect_definitions"] == []
    variables = _yaml(pack / "groups.yaml")
    agent_members(variables).extend(_variable(name) for name in ("scratch", *DRAWN))
    _dump(pack / "groups.yaml", variables)
    actions = _yaml(pack / "actions.yaml")
    actions["actions"]["custom_actions"].append(
        {
            "name": "ROLL",
            "when": "true",
            "description": "Draw",
            "writes": [],
            "source_affordance": None,
            "commands": _draws("rolled", "rolled_fn"),
        }
    )
    _dump(pack / "actions.yaml", actions)
    level = pack / "levels" / LEVEL
    level_doc = _yaml(level / "level.yaml")
    level_doc["level"]["enabled_actions"] = {"custom": ["WAIT", "ROLL"]}
    _dump(level / "level.yaml", level_doc)
    affordances = _yaml(level / "affordances.yaml")
    bed = next(entry for entry in affordances["affordances"]["affordances"] if entry["name"] == "BED")
    bed["interactions"]["on_start"] = _draws("rested", "rested_fn")
    _dump(level / "affordances.yaml", affordances)
    arena = _yaml(level / "arena.yaml")
    arena["arena"]["spawn"] = {"type": "fixed", "at": arena["arena"]["placement"]["affordances"]["BED"]["at"]}
    _dump(level / "arena.yaml", arena)
    run = _yaml(level / "run.yaml")
    run["run"]["identity"]["worlds"] = 2
    _dump(level / "run.yaml", run)
    return pack


@pytest.fixture(scope="module")
def universe(pack: Path) -> CompiledUniverse:
    return UniverseCompiler().compile(pack, use_cache=False)


def _run(universe: CompiledUniverse, plan: list[tuple[str, ...]], *, effects: bool = False, device="cpu") -> list[dict[str, torch.Tensor]]:
    """Step ``plan`` (one action per world per tick); the drawn variables and observations after every step."""
    env = create_world_environment(universe, level=LEVEL, worlds=tuple(f"draw-{i}" for i in range(len(plan[0]))), device=device)
    _, step = start_manual_episode(env)
    assert bool(env.effect_manager.catalog.effects) == effects
    trace = []
    for names in plan:
        result = step(torch.tensor([env.action_ids[name] for name in names], dtype=torch.long, device=env.device))
        row = {name: env.vfs_registry.get(name, reader="engine").clone() for name in DRAWN}
        row["obs"] = result.observations.clone()
        trace.append(row)
    return trace


PLAN = [("ROLL", "INTERACT", "ROLL"), ("INTERACT", "ROLL", "WAIT"), ("ROLL", "INTERACT", "INTERACT")]


@pytest.mark.parametrize("reload", [False, True])
def test_command_and_legality_literals_bound_before_play(tmp_path, pack, monkeypatch, reload):
    from townlet.world.expression.evaluator import Evaluator

    source = shutil.copytree(pack, tmp_path / "literal-pack", ignore=shutil.ignore_patterns(".compiled"))
    path = source / "actions.yaml"
    actions = _yaml(path)
    roll = next(action for action in actions["actions"]["custom_actions"] if action["name"] == "ROLL")
    roll["when"] = "rolled >= -17.125"
    roll["commands"] = [
        {"sample": "uniform", "params": {"min": 0.0, "max": 17.125}, "store_in": "scratch"},
        {"if": "scratch < 17.125", "then": [{"modify": "rolled", "value": "rolled + 17.125"}], "else": []},
    ]
    _dump(path, actions)
    compiled = UniverseCompiler().compile(source, use_cache=False)
    if reload:
        cache = tmp_path / "experiment.msgpack"
        compiled.save_to_cache(cache)
        compiled = CompiledUniverse.load_from_cache(cache)

    unbound = []
    original = Evaluator.visit_constant

    def count(self, node):
        if node.value == 17.125:
            unbound.append(node)
        return original(self, node)

    monkeypatch.setattr(Evaluator, "visit_constant", count)
    trace = _run(compiled, [("ROLL", "ROLL"), ("ROLL", "WAIT"), ("ROLL", "ROLL")])
    assert trace[-1]["rolled"].tolist() == [3 * 17.125, 2 * 17.125]
    assert not unbound, f"Materialised 17.125 {len(unbound)} times during play"


def test_a_pack_without_effects_draws_in_a_custom_action_and_an_affordance(universe: CompiledUniverse) -> None:
    last = _run(universe, PLAN)[-1]
    # World 0 rolled twice and rested once, world 1 the reverse, world 2 each once.
    for name in DRAWN:
        assert (last[name] != 0.0).all(), name
    assert 0.0 < float(last["rolled"][2]) < 1.0
    assert 0.0 < float(last["rested"][2]) < 1.0


def test_the_same_seed_draws_the_same_trace(universe: CompiledUniverse) -> None:
    first, second = _run(universe, PLAN), _run(universe, PLAN)
    for tick, (a, b) in enumerate(zip(first, second, strict=True)):
        for key in a:
            assert torch.equal(a[key], b[key]), (tick, key)
    assert first[0]["rolled"][0] != first[0]["rolled"][2], "two worlds drew the same value"


def test_action_and_affordance_draws_do_not_depend_on_an_effect_catalog(tmp_path, pack, universe):
    edited = shutil.copytree(pack, tmp_path / "effects", ignore=shutil.ignore_patterns(".compiled"))
    data = _yaml(CONFIGS / "test/effects_smoke/effects.yaml")
    dormant = data["effects"]["effect_definitions"][0]
    dormant.update(on_tick=[], observable=False)
    data["effects"]["effect_definitions"] = [dormant]
    _dump(edited / "effects.yaml", data)
    measured = _run(UniverseCompiler().compile(edited, use_cache=False), PLAN, effects=True)
    for original, current in zip(_run(universe, PLAN), measured, strict=True):
        for name in DRAWN:
            assert torch.equal(original[name], current[name])


@pytest.mark.parametrize("reading", ["rested", "rested_fn"])
@pytest.mark.parametrize(
    "extra",
    [
        {"sample": "uniform", "params": {"min": 0.0, "max": 1.0}, "store_in": "scratch"},
        {"modify": "scratch", "value": "uniform(0.0, 1.0)"},
    ],
)
def test_unused_roll_draw_cannot_change_a_later_bed_draw(tmp_path, pack, universe, extra, reading, device):
    edited = shutil.copytree(pack, tmp_path / "edited", ignore=shutil.ignore_patterns(".compiled"))
    actions = _yaml(edited / "actions.yaml")
    roll = next(action for action in actions["actions"]["custom_actions"] if action["name"] == "ROLL")
    roll["commands"].append(extra)
    _dump(edited / "actions.yaml", actions)
    plan = [("ROLL", "INTERACT"), ("INTERACT", "INTERACT")]
    reference = _run(universe, plan, device=device)
    measured = _run(UniverseCompiler().compile(edited, use_cache=False), plan, device=device)
    for name in DRAWN:
        assert torch.equal(measured[0][name], reference[0][name])
        assert torch.equal(measured[1][name][1], reference[1][name][1])
    assert measured[1][reading][0] == reference[1][reading][0]


def test_world0s_draws_leave_every_other_world_bitwise_equal(universe: CompiledUniverse) -> None:
    """Worlds 1 and 2 draw on every tick; only world 0's actions differ between the runs."""
    others = [("ROLL", "INTERACT"), ("INTERACT", "ROLL"), ("ROLL", "ROLL"), ("INTERACT", "INTERACT")]
    quiet = _run(universe, [("WAIT", *pair) for pair in others])
    loud = _run(universe, [(world0, *pair) for world0, pair in zip(("ROLL", "INTERACT", "ROLL", "INTERACT"), others, strict=True)])
    assert not torch.equal(quiet[-1]["rolled"][0], loud[-1]["rolled"][0])
    for tick, (a, b) in enumerate(zip(quiet, loud, strict=True)):
        for key in a:
            assert torch.equal(a[key][1:], b[key][1:]), (tick, key)


def test_repeated_draws_count_only_equivalent_sites_on_their_own_route(tmp_path, pack, device):
    def sample(target, minimum):
        return {"sample": "uniform", "params": {"min": minimum, "max": "5.0 + uniform()"}, "store_in": target}

    def guarded(target):
        return {"if": "uniform() >= 0.0", "then": [{"modify": target, "value": "uniform()"}], "else": []}

    def play(directory, *, extra):
        source = shutil.copytree(pack, directory, ignore=shutil.ignore_patterns(".compiled"))
        actions = _yaml(source / "actions.yaml")
        roll = next(action for action in actions["actions"]["custom_actions"] if action["name"] == "ROLL")
        commands = [
            sample("scratch", "0.0 * uniform()" if extra else "0.0"),
            {"modify": "rolled", "value": "scratch"},
            guarded("rested"),
        ]
        if extra:
            # Same distribution, different target. Same guard, different route.
            commands.extend([sample("rested_fn", "0.0"), {"if": "true", "then": [guarded("scratch")], "else": []}])
        commands.extend([sample("scratch", "2.0"), {"modify": "rolled_fn", "value": "scratch"}, guarded("rested_fn")])
        roll["commands"] = commands
        _dump(source / "actions.yaml", actions)
        compiled = UniverseCompiler().compile(source, use_cache=False)
        nodes = compiled.get_level(LEVEL).interactions.custom_actions["ROLL"]
        first, second = nodes[0].draw_sites, nodes[-3].draw_sites
        guards = nodes[2].draw_sites["condition"], nodes[-1].draw_sites["condition"]
        for one, two in ((first["result"], second["result"]), guards):
            assert one.rsplit("/", 1)[0] == two.rsplit("/", 1)[0]
            assert one != two
        if extra:
            assert nodes[3].draw_sites["result"] not in (first["result"], second["result"])
            assert nodes[4].then_commands[0].draw_sites["condition"] not in guards
        sites = (first["result"], first["max"], second["result"], second["max"], *guards)
        assert len(set(sites)) == len(sites)
        return sites, _run(compiled, [("ROLL", "ROLL")], device=device)[0]

    before, control = play(tmp_path / "base", extra=False)
    after, changed = play(tmp_path / "extra", extra=True)
    assert before == after
    for name in DRAWN:
        assert torch.equal(control[name], changed[name]), name


def test_nested_draws_survive_unrelated_insertions_cache_and_row_reordering(tmp_path, pack, device):
    def play(directory, worlds, *, extra):
        source = shutil.copytree(pack, directory, ignore=shutil.ignore_patterns(".compiled"))
        actions = _yaml(source / "actions.yaml")
        roll = next(action for action in actions["actions"]["custom_actions"] if action["name"] == "ROLL")
        body = [
            {"let": "saved", "value": "uniform()"},
            {"modify": "rolled", "value": "saved"},
            {"modify": "rolled_fn", "value": "saved"},
            {"sample": "uniform", "params": {"min": "0.0 * uniform()" if extra else "0.0", "max": "1.0 + uniform()"}, "store_in": "rested"},
            {"modify": "rested_fn", "value": "uniform()"},
        ]
        if extra:
            body.insert(0, {"modify": "scratch", "value": "normal_dist(0.0, 1.0)"})
        cases = [{"when": "uniform() >= 0.0", "do": body}]
        if extra:
            cases.insert(0, {"when": "uniform() < 0.0", "do": [{"modify": "scratch", "value": "uniform()"}]})
        roll["commands"] = [{"if": "true", "then": [{"switch": "true", "cases": cases, "default": []}], "else": []}]
        path = source / "actions.yaml"
        _dump(path, actions)
        if extra:
            path.rename(source / "zz-renamed.yaml")
        compiled = UniverseCompiler().compile(source, use_cache=False)
        if extra:
            cache = tmp_path / "roundtrip.msgpack"
            compiled.save_to_cache(cache)
            compiled = CompiledUniverse.load_from_cache(cache)
        env = create_world_environment(compiled, level=LEVEL, worlds=worlds, device=device)
        _, step = start_manual_episode(env)
        step(torch.full((len(worlds),), env.action_ids["ROLL"], dtype=torch.long, device=env.device))
        for row in range(len(worlds)):
            # Case, let, maximum, sample and value. The edit adds a case, a
            # sibling and a minimum. Neither read of the let draws again.
            counts = env.command_streams.cursors[row].counts
            assert len(counts) == (8 if extra else 5)
            assert set(counts.values()) == {1}
        result = torch.stack([env.vfs_registry.get(name, reader="engine") for name in DRAWN], dim=1)
        assert torch.equal(result[:, 0], result[:, 1]), "a repeated read shares one realised draw"
        assert (result[:, 0] != result[:, 3]).all()
        return {name: result[i].clone() for i, name in enumerate(worlds)}

    expected = play(tmp_path / "base", ("north", "south"), extra=False)
    measured = play(tmp_path / "extra", ("south", "north"), extra=True)
    for world, values in expected.items():
        assert torch.equal(values, measured[world]), world


def test_the_environment_binds_its_streams_to_each_episodes_identity(universe: CompiledUniverse) -> None:
    """Reset binds the command streams to the incoming episode's accepted sequences, with or
    without an effect manager; ``CommandStreams`` derives each world's stream from them."""
    env, step = start_vector_action_episode(universe, level=LEVEL, worlds=("bind-0", "bind-1"))
    context = env.vfs_randomness.context
    assert env.command_streams.episode_seqs == context.world_episode_seqs
    assert env.command_streams.episode_seqs != (0,) * 2, "the accepted sequences must differ from the unbound default"
    assert env.command_streams.run_seed == context.training_seed


def test_a_resumed_run_draws_what_an_uninterrupted_run_draws(pack: Path) -> None:
    """A checkpoint is taken only at a completed episode boundary, where each world's stream is
    re-derived from the run seed, its world ID and the next accepted episode sequence; it holds
    no position across the boundary. Episode 1 after a restore draws bitwise what episode 1 of
    the uninterrupted run draws, and not what episode 0 drew."""
    worlds = ("resume-0", "resume-1")
    plan = (("ROLL", "INTERACT"), ("INTERACT", "ROLL"), ("ROLL", "ROLL"))

    def drawn(parent) -> list[dict[str, torch.Tensor]]:
        rows = []
        for actions in plan:
            step_named_actions(parent, actions)
            rows.append({name: parent.env.vfs_registry.get(name, reader="engine").clone() for name in DRAWN})
        return rows

    source = build_authored_parent(pack, worlds, level_name=LEVEL)
    source.enter()
    assert source.env.effect_manager.catalog.effects == {}
    first = drawn(source)
    source.complete()
    transport = source.completed_transport()
    source.enter(batch=1)
    uninterrupted = drawn(source)

    target = build_authored_parent(pack, worlds, level_name=LEVEL)
    target.restore_completed(transport)
    target.enter(batch=1)
    resumed = drawn(target)

    for tick, (a, b) in enumerate(zip(uninterrupted, resumed, strict=True)):
        for key in a:
            assert torch.equal(a[key], b[key]), (tick, key)
    assert not torch.equal(first[0]["rolled"], uninterrupted[0]["rolled"])


@pytest.mark.parametrize("effects", [False, True])
def test_an_item_command_draws_from_its_worlds_stream(tmp_path: Path, effects: bool, device) -> None:
    """In ``items_smoke``, ``DROP_COIN`` spawns a coin on the
    actor and ``GET`` picks it up, whose ``take`` draws. Each world's draw is its own."""
    pack = tmp_path / "items"
    shutil.copytree(CONFIGS / "test" / "items_smoke", pack, ignore=shutil.ignore_patterns(".compiled"))
    if not effects:
        declare_no_effects(pack)
    variables = _yaml(pack / "groups.yaml")
    agent_members(variables).extend(_variable(name) for name in ("scratch", "found", "found_fn"))
    _dump(pack / "groups.yaml", variables)
    items = _yaml(pack / "items.yaml")
    coin = next(entry for entry in items["items"]["item_types"] if entry["id"] == "coin")
    coin["programs"]["take"] += _draws("found", "found_fn")
    _dump(pack / "items.yaml", items)
    actions = _yaml(pack / "actions.yaml")
    actions["actions"]["custom_actions"].append(
        {
            "name": "DROP_COIN",
            "when": "true",
            "description": "Drop a coin here",
            "writes": [],
            "source_affordance": None,
            "commands": [{"spawn_item": "coin", "position": "target", "quantity": 1, "do": []}],
        }
    )
    _dump(pack / "actions.yaml", actions)
    level = "L0_smoke"
    appearance = _yaml(pack / "levels" / level / "items.yaml")
    for entry in appearance["items_appearance"]["items"]:
        entry["spawn_count"] = 0  # the only item on the floor is the dropped coin
    _dump(pack / "levels" / level / "items.yaml", appearance)
    level_doc = _yaml(pack / "levels" / level / "level.yaml")
    level_doc["level"]["enabled_actions"] = {"custom": ["WAIT", "DROP_COIN"]}
    _dump(pack / "levels" / level / "level.yaml", level_doc)
    universe = UniverseCompiler().compile(pack, use_cache=False)
    env = create_world_environment(universe, level=level, worlds=("coin-0", "coin-1"), device=device)
    _, step = start_manual_episode(env)
    assert bool(env.effect_manager.catalog.effects) == effects
    for names in (("DROP_COIN", "DROP_COIN"), ("GET", "GET")):
        step(torch.tensor([env.action_ids[name] for name in names], dtype=torch.long, device=env.device))
    found = env.vfs_registry.get("found", reader="engine")
    found_fn = env.vfs_registry.get("found_fn", reader="engine")
    assert ((found > 0.0) & (found < 1.0)).all() and (found_fn != 0.0).all()
    assert found[0] != found[1]
