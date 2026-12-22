"""An author allocates typed places on an offer with ordinary declarations.

The pack is the documented example, read from "Selecting a place once" in
``docs/config-schemas/enabled_actions.md``, so the guide and the engine cannot drift apart.
Every policy variant below edits those declarations and nothing else.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import append_rules
from tests.test_townlet.helpers.manual_episode import start_vector_action_episode, walk_to_affordances
from tests.test_townlet.helpers.source_bound_pack import (
    bound_action,
    bound_write,
    member,
    offer_row,
    reloaded,
    resume_from_file,
    source_bound_pack,
)
from tests.test_townlet.regressions.fixtures.episode_lanes import (
    EPISODE_LANE_CONFIG,
    LEVEL_NAME,
    build_compiled_parent,
    step_named_actions,
)
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.vfs.registry import VariableRegistry
from townlet.vfs.transition_graph import TransitionPhaseGraph

GUIDE = Path(__file__).resolve().parents[3] / "docs/config-schemas/enabled_actions.md"
WORLDS = ("idle", "worker")
GRANTED = {0, 1}
OFFERS = [
    group["name"]
    for group in yaml.safe_load((EPISODE_LANE_CONFIG / "groups.yaml").read_text())["groups"]["groups"]
    if group["kind"] == "affordance"
]


@dataclass
class Example:
    """The three declarations the guide tells an author to add."""

    offer: list[dict[str, Any]]
    worker: list[dict[str, Any]]
    actions: list[dict[str, Any]]

    def action(self, name: str) -> dict[str, Any]:
        return next(action for action in self.actions if action["name"] == name)

    def write(self, variable: str) -> dict[str, Any]:
        return next(write for write in self.action("RESERVE")["writes"] if write["variable_id"] == variable)

    def offer_member(self, name: str) -> dict[str, Any]:
        return next(row for row in self.offer if row["id"] == name)

    def pack(self, destination: Path) -> Path:
        return source_bound_pack(destination, offer_members=self.offer, worker_members=self.worker, actions=self.actions)


def documented_example() -> Example:
    section = GUIDE.read_text().split("### Selecting a place once\n", 1)[1].split("\n### ", 1)[0]
    return Example(*(yaml.safe_load(block) for block in re.findall(r"```yaml\n(.*?)```", section, re.DOTALL)))


def _compile(pack: Path) -> CompiledUniverse:
    return UniverseCompiler().compile(pack, use_cache=False)


def _fresh_and_reloaded(pack: Path, tmp_path: Path) -> tuple[CompiledUniverse, CompiledUniverse]:
    compiled = _compile(pack)
    return compiled, reloaded(compiled, tmp_path / "universe.msgpack")


def _read(registry: VariableRegistry, name: str) -> torch.Tensor:
    return registry.get(name, reader="engine").clone()


def _run(universe: CompiledUniverse, names: tuple[str, ...]) -> list[tuple[int, bool, int, int]]:
    """Act in world 1 beside an idle world: each decision, its grant and the two holders at WORK."""
    env, step = start_vector_action_episode(universe, level=LEVEL_NAME, worlds=WORLDS)
    registry, work = env.vfs_registry, offer_row(universe, "WORK")
    seen = []
    for name in names:
        step(torch.tensor([env.action_ids["WAIT"], env.action_ids[name]]))
        holders = {place: _read(registry, place) for place in ("holder_a", "holder_b")}
        seen.append(
            (
                int(_read(registry, "selected_place")[1]),
                bool(_read(registry, "granted")[1]),
                *(int(rows[1, work]) for rows in holders.values()),
            )
        )
        # Nothing reaches the idle world or another offer that declares the same members.
        assert _read(registry, "selected_place")[0] == -1 and not _read(registry, "granted")[0]
        for rows in holders.values():
            rows[1, work] = -1
            assert bool((rows == -1).all())
    return seen


def _selections(universe: CompiledUniverse, names: tuple[str, ...]) -> list[int]:
    steps = _run(universe, names)
    assert [granted for _, granted, _, _ in steps] == [place in GRANTED for place, _, _, _ in steps]
    return [place for place, _, _, _ in steps]


def test_the_documented_example_grants_refuses_and_releases(tmp_path: Path) -> None:
    for universe in _fresh_and_reloaded(documented_example().pack(tmp_path / "pack"), tmp_path):
        assert _run(universe, ("RESERVE", "RESERVE", "RESERVE", "RELEASE_A", "RESERVE")) == [
            (0, True, 1, -1),
            (1, True, 1, 1),
            (2, False, 1, 1),
            (-1, False, -1, 1),
            (0, True, 1, 1),
        ]


def _search_b_first(example: Example) -> None:
    write = example.write("selected_place")
    assert write["expression"].count("is_null(holder_b), 2, 0)") == 1
    write["expression"] = write["expression"].replace("is_null(holder_b), 2, 0)", "is_null(holder_b), 3, 0)")


def _refuse_repeats(example: Example) -> None:
    write = example.write("selected_place")
    write["expression"] = f"where(is_null(holder_a) and is_null(holder_b), {write['expression']}, 2)"


def _open_one_place(example: Example) -> None:
    example.offer_member("open_places")["initial_value"] = 1


def _open_one_place_at_work(example: Example) -> None:
    """Only a scalar member takes a different initial value in each offer's group."""
    example.offer_member("open_places").update(type="scalar", initial_value={**dict.fromkeys(OFFERS, 2.0), "WORK": 1.0})


@pytest.mark.parametrize(
    ("edit", "selections"),
    [
        (_search_b_first, [1, 0, 2, -1, 0]),
        (_refuse_repeats, [0, 2, 2, -1, 0]),
        (_open_one_place, [0, 2, 2, -1, 0]),
        (_open_one_place_at_work, [0, 2, 2, -1, 0]),
    ],
)
def test_declarations_alone_change_the_policy(tmp_path: Path, edit: Callable[[Example], None], selections: list[int]) -> None:
    documented = _compile(documented_example().pack(tmp_path / "documented"))
    example = documented_example()
    edit(example)
    edited = _fresh_and_reloaded(example.pack(tmp_path / "edited"), tmp_path)
    for universe in edited:
        assert _selections(universe, ("RESERVE", "RESERVE", "RESERVE", "RELEASE_A", "RESERVE")) == selections

    # Policy never changes storage: every variable keeps its allocated shape and the token rows their widths.
    level, reference = edited[0].get_level(LEVEL_NAME), documented.get_level(LEVEL_NAME)
    assert level.layout_hash == reference.layout_hash
    shapes = []
    for universe in (documented, edited[0]):
        env, _ = start_vector_action_episode(universe, level=LEVEL_NAME, worlds=WORLDS)
        shapes.append(
            {variable.id: _read(env.vfs_registry, variable.id).shape for variable in universe.get_level(LEVEL_NAME).vfs_variables}
        )
    assert shapes[0] == shapes[1]
    assert shapes[0]["holder_a"] == shapes[0]["holder_b"]


def test_lowering_the_limit_keeps_the_holders_and_refuses_the_next_request(tmp_path: Path) -> None:
    example = documented_example()
    example.actions.append(bound_action("CLOSE_ONE", "WORK", [bound_write("open_places", "1")]))
    for universe in _fresh_and_reloaded(example.pack(tmp_path / "pack"), tmp_path):
        steps = _run(universe, ("RESERVE", "RESERVE", "CLOSE_ONE", "RELEASE_A", "RESERVE", "RESERVE"))
        assert steps[2] == (-1, False, 1, 1)
        assert steps[3:] == [(-1, False, -1, 1), (0, True, 1, 1), (2, False, 1, 1)]


def test_a_rule_and_the_drive_read_the_one_recorded_decision(tmp_path: Path) -> None:
    """The third request holds both places yet pays nothing: the grant is read, never the holders."""
    names = ("RESERVE", "RESERVE", "RESERVE", "RELEASE_A", "RESERVE")
    rewards = {}
    for bonus in (0.0, 0.5):
        example = documented_example()
        example.worker.append(member("grants", "int", 0, lifetime="episode"))
        pack = example.pack(tmp_path / f"bonus_{bonus}")
        write = {**bound_write("grants", "1", composition="additive_delta"), "phase": None, "priority": None}
        append_rules(
            pack, [{"id": "count_grants", "priority": None, "phase": "after_interactions", "condition": "granted", "writes": [write]}]
        )
        path = pack / "levels" / LEVEL_NAME / "drive.yaml"
        drive = yaml.safe_load(path.read_text())
        drive["drive"]["extrinsic"].append(
            {"id": "place", "kind": "step", "eligibility": "live", "weight": "1.0", "when": "granted", "value": str(bonus)}
        )
        path.write_text(yaml.safe_dump(drive, sort_keys=False))
        universe = _compile(pack)
        env, step = start_vector_action_episode(universe, level=LEVEL_NAME, worlds=WORLDS)
        paid, counted = [], []
        for name in names:
            paid.append(step(torch.tensor([env.action_ids["WAIT"], env.action_ids[name]])).rewards)
            counted.append(_read(env.vfs_registry, "grants").tolist())
        assert counted == [[0, 1], [0, 2], [0, 2], [0, 2], [0, 3]]
        rewards[bonus] = torch.stack(paid)
    expected = torch.tensor([[0.0, 0.5], [0.0, 0.5], [0.0, 0.0], [0.0, 0.0], [0.0, 0.5]])
    torch.testing.assert_close(rewards[0.5] - rewards[0.0], expected)


@pytest.mark.parametrize("lanes", [("alpha", "beta"), ("beta", "alpha")], ids=["same_rows", "permuted_rows"])
def test_places_follow_their_workers_when_saved_worlds_change_rows(tmp_path: Path, lanes: tuple[str, ...]) -> None:
    roster = WorldRosterDeclaration(("alpha", "beta"))
    compiled, loaded = _fresh_and_reloaded(documented_example().pack(tmp_path / "pack"), tmp_path)
    work = offer_row(compiled, "WORK")
    source = build_compiled_parent(compiled, roster.world_ids, world_roster=roster, level_name=LEVEL_NAME)
    source.enter()
    # Alpha keeps the first place and beta only the second, so the worlds decide differently next.
    for names in (("RESERVE", "RESERVE"), ("WAIT", "RESERVE"), ("WAIT", "RELEASE_A")):
        step_named_actions(source, names)
    source.complete()
    saved = tmp_path / "boundary.pt"
    torch.save(source.completed_transport(), saved)

    def places(env: VectorizedHamletEnv, order: tuple[str, ...]) -> dict[str, tuple[str | None, str | None]]:
        """Which world's worker each place names, by the world that owns the place."""
        rows = [_read(env.vfs_registry, name)[:, work].tolist() for name in ("holder_a", "holder_b")]
        named = {-1: None, **dict(enumerate(order))}
        return {world: (named[rows[0][lane]], named[rows[1][lane]]) for lane, world in enumerate(order)}

    held = {"alpha": ("alpha", None), "beta": (None, "beta")}
    assert places(source.env, roster.world_ids) == held
    resumed = resume_from_file(loaded, saved, lanes=lanes, roster=roster)
    assert places(resumed.env, lanes) == held

    decisions = []
    for parent, order in ((source, roster.world_ids), (resumed, lanes)):
        parent.enter(batch=1)
        assert places(parent.env, order) == held
        requests = []
        for _ in range(2):
            step_named_actions(parent, ("RESERVE", "RESERVE"))
            chosen = _read(parent.env.vfs_registry, "selected_place").tolist()
            requests.append((dict(zip(order, chosen, strict=True)), places(parent.env, order)))
        decisions.append(requests)
    both = {"alpha": ("alpha", "alpha"), "beta": ("beta", "beta")}
    assert decisions[0] == [({"alpha": 1, "beta": 0}, both), ({"alpha": 2, "beta": 2}, both)]
    assert decisions[1] == decisions[0]


@pytest.mark.parametrize("phase", TransitionPhaseGraph.default().action_phases)
def test_a_bound_write_reads_and_changes_only_its_own_offer(tmp_path: Path, phase: str) -> None:
    """Both offers declare the members, and each action reads its own row in its value and condition."""

    def tally(name: str, source: str, amount: str) -> dict[str, Any]:
        return bound_action(
            name, source, [bound_write("tally", amount, condition="tally < limit", composition="additive_delta", phase=phase)]
        )

    limits = {**dict.fromkeys(OFFERS, 0.0), "WORK": 4.0, "SLEEP": 100.0}
    pack = source_bound_pack(
        tmp_path / "pack",
        offer_members=[
            member("tally", "scalar", 0.0, lifetime="episode"),
            member("limit", "scalar", limits, lifetime="episode"),
        ],
        worker_members=[],
        actions=[tally("COUNT_WORK", "WORK", "tally + 1"), tally("COUNT_SLEEP", "SLEEP", "limit")],
    )
    universe = _compile(pack)
    env, step = start_vector_action_episode(universe, level=LEVEL_NAME, worlds=WORLDS)
    expected = torch.zeros_like(_read(env.vfs_registry, "tally"))
    work, sleep = offer_row(universe, "WORK"), offer_row(universe, "SLEEP")
    # WORK doubles its own tally plus one until its limit of 4. SLEEP adds its own limit once.
    for at_work, at_sleep in ((1, 100), (3, 100), (7, 100), (7, 100)):
        step(torch.tensor([env.action_ids["COUNT_WORK"], env.action_ids["COUNT_SLEEP"]]))
        expected[0, work], expected[1, sleep] = at_work, at_sleep
        assert torch.equal(_read(env.vfs_registry, "tally"), expected)


@pytest.mark.parametrize("on_offer", [False, True], ids=["away", "standing_on_the_offer"])
def test_binding_an_offer_neither_moves_the_worker_nor_interacts(tmp_path: Path, on_offer: bool) -> None:
    """RESERVE differs from WAIT only in the members it writes, wherever the worker stands."""
    example = documented_example()
    universe = _compile(example.pack(tmp_path / "pack"))
    declared = {row["id"] for row in (*example.offer, *example.worker)}
    after = {}
    for name in ("WAIT", "RESERVE", "INTERACT"):
        env, step = start_vector_action_episode(universe, level=LEVEL_NAME, worlds=WORLDS)
        if on_offer:
            walk_to_affordances(env, step, ("WORK", "WORK"))
        else:
            assert not bool((env.positions == env.affordance_layout["WORK"]).all(dim=1).any())
        before = env.positions.clone()
        if name != "INTERACT" or on_offer:
            step(torch.full((2,), env.action_ids[name]))
        assert torch.equal(env.positions, before)
        after[name] = {row.id: _read(env.vfs_registry, row.id) for row in universe.get_level(LEVEL_NAME).vfs_variables}
    assert after["RESERVE"]["selected_place"].tolist() == [0, 0]
    moved = {row for row, value in after["WAIT"].items() if not torch.equal(value, after["RESERVE"][row])}
    assert moved == {"selected_place", "granted", "holder_a"} <= declared
    if on_offer:
        # The same worker on the same spot is paid as soon as it does interact.
        assert bool((after["INTERACT"]["money"] > after["RESERVE"]["money"]).all())
