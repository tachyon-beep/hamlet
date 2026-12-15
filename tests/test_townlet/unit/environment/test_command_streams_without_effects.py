"""A command pipeline draws from its world's stream whether or not the pack declares effects.

The per-world command stream belongs to the environment. A pack with no effects declaration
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

from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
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
        "scope": "agent",
        "type": "scalar",
        "lifetime": "episode",
        "expression": None,
        "semantic_type": "custom",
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
    """``token_transfer_a`` (no effects declaration, two worlds) with a custom action ``ROLL``
    and the affordance ``BED`` that both draw, and every agent spawned on ``BED``."""
    pack = tmp_path_factory.mktemp("draws") / "pack"
    shutil.copytree(SOURCE, pack, ignore=shutil.ignore_patterns(".compiled"))
    assert not any("effects" in (_yaml(path) or {}) for path in pack.rglob("*.yaml"))
    variables = _yaml(pack / "variables.yaml")
    variables["variables"]["declarations"].extend(_variable(name) for name in ("scratch", *DRAWN))
    _dump(pack / "variables.yaml", variables)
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


def _run(universe: CompiledUniverse, plan: list[tuple[str, ...]]) -> list[dict[str, torch.Tensor]]:
    """Step ``plan`` (one action per world per tick); the drawn variables and observations after every step."""
    env, step = start_vector_action_episode(universe, level=LEVEL, worlds=tuple(f"draw-{i}" for i in range(len(plan[0]))))
    assert env.effect_manager is None
    trace = []
    for names in plan:
        result = step(torch.tensor([env.action_ids[name] for name in names], dtype=torch.long))
        row = {name: env.vfs_registry.get(name, reader="engine").clone() for name in DRAWN}
        row["obs"] = result.observations.clone()
        trace.append(row)
    return trace


PLAN = [("ROLL", "INTERACT", "ROLL"), ("INTERACT", "ROLL", "WAIT"), ("ROLL", "INTERACT", "INTERACT")]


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


def test_world0s_draws_leave_every_other_world_bitwise_equal(universe: CompiledUniverse) -> None:
    """Worlds 1 and 2 draw on every tick; only world 0's actions differ between the runs."""
    others = [("ROLL", "INTERACT"), ("INTERACT", "ROLL"), ("ROLL", "ROLL"), ("INTERACT", "INTERACT")]
    quiet = _run(universe, [("WAIT", *pair) for pair in others])
    loud = _run(universe, [(world0, *pair) for world0, pair in zip(("ROLL", "INTERACT", "ROLL", "INTERACT"), others, strict=True)])
    assert not torch.equal(quiet[-1]["rolled"][0], loud[-1]["rolled"][0])
    for tick, (a, b) in enumerate(zip(quiet, loud, strict=True)):
        for key in a:
            assert torch.equal(a[key][1:], b[key][1:]), (tick, key)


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
    assert source.env.effect_manager is None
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


def test_an_item_command_draws_from_its_worlds_stream(tmp_path: Path) -> None:
    """``items_smoke`` without its effects declaration: ``DROP_COIN`` spawns a coin on the
    actor and ``GET`` picks it up, whose ``on_pickup`` draws. Each world's draw is its own."""
    pack = tmp_path / "items"
    shutil.copytree(CONFIGS / "test" / "items_smoke", pack, ignore=shutil.ignore_patterns(".compiled"))
    (pack / "effects.yaml").unlink()
    variables = _yaml(pack / "variables.yaml")
    variables["variables"]["declarations"].extend(_variable(name) for name in ("scratch", "found", "found_fn"))
    _dump(pack / "variables.yaml", variables)
    items = _yaml(pack / "items.yaml")
    coin = next(entry for entry in items["items"]["item_types"] if entry["id"] == "coin")
    coin["interactions"]["on_pickup"] = _draws("found", "found_fn")
    _dump(pack / "items.yaml", items)
    actions = _yaml(pack / "actions.yaml")
    actions["actions"]["custom_actions"].append(
        {
            "name": "DROP_COIN",
            "when": "true",
            "description": "Drop a coin here",
            "writes": [],
            "source_affordance": None,
            "commands": [{"spawn_item": "coin", "position": "target", "quantity": 1}],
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
    env, step = start_vector_action_episode(universe, level=level, worlds=("coin-0", "coin-1"))
    assert env.effect_manager is None
    for names in (("DROP_COIN", "DROP_COIN"), ("GET", "GET")):
        step(torch.tensor([env.action_ids[name] for name in names], dtype=torch.long))
    found = env.vfs_registry.get("found", reader="engine")
    found_fn = env.vfs_registry.get("found_fn", reader="engine")
    assert ((found > 0.0) & (found < 1.0)).all() and (found_fn != 0.0).all()
    assert found[0] != found[1]
