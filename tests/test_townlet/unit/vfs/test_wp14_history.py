"""The temporal-history operators are live.

Every profile expression using `lag`, `delta`,
`moving_average`, `ema`, `rate_of_change`, `rising_edge` or `falling_edge` used to be refused by
the shape proof, so `vfs_history_spec` was always None and the history pipeline was dead.
They are now pointwise in shape, collected from the global and the agent profile, and a
`lag` read is not a dependency edge, so `t: where(<event>, 0.0, lag(t, 1) + 1.0)` is one
declaration. The runtime contract (world/expression/history.py, variables.md "History
operators"):

- one committed sample per instant, after every expression of the instant evaluates;
- before `n` instants exist, `lag(x, n)` is the value `x` held when the episode began
  (declared initial for tick/episode lifetime, carried value for persistent);
- history is episode-scoped for every lifetime; a dead world's history does not advance.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.expression import evaluate_profile
from tests.test_townlet.helpers.group_declarations import append_members
from tests.test_townlet.helpers.manual_episode import start_vector_action_episode, walk_to_positions
from tests.test_townlet.regressions.fixtures.episode_lanes import build_authored_parent, controlled_action_schedule
from townlet.config.variables_config import VariableDeclaration
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError
from townlet.vfs.evaluator import VFSEvaluator
from townlet.vfs.history import collect_history_requirements
from townlet.vfs.profiles import VFSProfileCompiler
from townlet.vfs.schema_hashes import compute_expression_schema_hash

REPO = Path(__file__).resolve().parents[4]
WITNESS = REPO / "configs" / "static_epistemic_access"
LEVEL = "L0_simple"
L5 = REPO / "configs" / "L5_multi_agent"
L5_LEVEL = "L5_multi_agent"


# --- pack helpers ---------------------------------------------------------------------------


def _decl(var_id: str, *, scope: str = "agent", type_: str = "scalar", lifetime: str = "episode", **extra: object) -> dict:
    declaration: dict[str, object] = {
        "id": var_id,
        "scope": scope,
        "type": type_,
        "lifetime": lifetime,
        "expression": None,
        "readable_by": ["engine", "agent"],
        "writable_by": ["engine"],
        "exposed_to": [],
        "bounds": None,
        "initial_value": False if type_ == "bool" else 0.0,
    }
    declaration.update(extra)
    return declaration


def _pack(tmp_path: Path, declarations: list[dict], name: str = "pack") -> Path:
    pack = tmp_path / name
    shutil.copytree(WITNESS, pack, ignore=shutil.ignore_patterns(".compiled"))
    append_members(pack, declarations)
    return pack


def _compile(pack: Path):
    return UniverseCompiler().compile(pack, use_cache=False)


def _env(universe, num_agents: int = 2, level: str = LEVEL):
    return start_vector_action_episode(universe, level=level, worlds=tuple(f"history-{i}" for i in range(num_agents)))


def _history_parent(pack):
    path = pack / "levels" / LEVEL / "run.yaml"
    data = yaml.safe_load(path.read_text())
    data["run"]["identity"]["worlds"] = 2
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    parent = build_authored_parent(pack, ("history-0", "history-1"), level_name=LEVEL)
    parent.enter()
    return parent


def _tick_parent(parent, action):
    with controlled_action_schedule(parent.runtime, parent.env, [(action, action)]):
        parent.population.step_population(parent.env)


def _action(env, name: str) -> int:
    return next(index for index, action in enumerate(env.action_space.actions) if action.name == name)


def _reg(env, var_id: str) -> list:
    return env.vfs_registry.get(var_id, reader="engine").tolist()


def _all(env, name: str) -> torch.Tensor:
    return torch.full((env.num_agents,), _action(env, name), dtype=torch.long)


# --- Every operator compiles, is collected, and tracks ----------------------------------------


R9_CASES = {
    # ADVANCE adds 1.0 to public_state each step; energy loses 0.01 passively; tick counts instants.
    "agent_lag_bar": (
        [_decl("prev_energy", expression="lag(energy, 1)")],
        {"vfs.energy": 1},
        {"prev_energy": [1.0, 1.0, 0.99, 0.98]},
    ),
    "agent_delta_var": (
        [_decl("d_public", expression="delta(public_state)")],
        {"vfs.public_state": 1},
        {"d_public": [0.0, 1.0, 1.0, 1.0]},
    ),
    "global_lag_tick": (
        [_decl("prev_tick", scope="global", expression="lag(tick, 1)")],
        {"vfs.tick": 1},
        {"prev_tick": [0.0, 0.0, 1.0, 2.0]},
    ),
    "global_ema_tick": (
        [_decl("ema_tick", scope="global", expression="ema(tick, 0.5)")],
        {"vfs.tick": 1},
        {"ema_tick": [0.0, 0.5, 1.25, 2.125]},
    ),
    # `rising_edge(tick > 1.0)` names no value; the predicate is declared and named instead.
    "global_rising_edge": (
        [
            _decl("late", scope="global", type_="bool", expression="tick > 1.0"),
            _decl("edge", scope="global", type_="bool", expression="rising_edge(late)"),
        ],
        {"vfs.late": 1},
        {"edge": [False, False, True, False]},
    ),
}


@pytest.mark.parametrize("case", sorted(R9_CASES))
def test_r9_operator_compiles_is_collected_and_tracks(tmp_path: Path, case: str) -> None:
    declarations, spec, expected = R9_CASES[case]
    universe = _compile(_pack(tmp_path, declarations))
    assert universe.vfs_history_spec == spec
    env, step = _env(universe)
    seen: dict[str, list] = {var_id: [_reg(env, var_id)[0]] for var_id in expected}
    for _ in range(3):
        step(_all(env, "ADVANCE"))
        for var_id in expected:
            seen[var_id].append(_reg(env, var_id)[0])
    for var_id, values in expected.items():
        assert seen[var_id] == pytest.approx(values), var_id


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        ("rising_edge(tick > 1.0)", "first argument is a computed expression"),
        ("lag(public_state + 1.0, 1)", "first argument is a computed expression"),
        ("lag(public_state, 0)", r"depth n must be positive; got 0"),
        ("lag(public_state, hidden_score)", "integer"),
        ("ema(public_state, 1.5)", r"alpha must be in \(0, 1\]"),
        ("moving_average(public_state, 0)", r"window must be positive"),
    ],
)
def test_a_temporal_call_the_runtime_cannot_serve_refuses_at_compile(tmp_path: Path, expression: str, message: str) -> None:
    pack = _pack(tmp_path, [_decl("bad", type_="bool" if "edge" in expression else "scalar", expression=expression)])
    with pytest.raises(CompilationError, match=message) as refusal:
        _compile(pack)
    assert "VFS-PROFILE-COMPILE" in str(refusal.value)
    assert "groups.yaml" in str(refusal.value)


def test_a_temporal_operator_in_an_action_write_refuses_it_keeps_no_history(tmp_path: Path) -> None:
    pack = _pack(tmp_path, [])
    actions_path = pack / "actions.yaml"
    actions = yaml.safe_load(actions_path.read_text())
    advance = next(a for a in actions["actions"]["custom_actions"] if a["name"] == "ADVANCE")
    advance["writes"][0]["expression"] = "lag(public_state, 1)"
    actions_path.write_text(yaml.safe_dump(actions, sort_keys=False))
    with pytest.raises(CompilationError, match="temporal history"):
        _compile(pack)


# --- each operator's value over a scripted sequence -------------------------------------------


def _declaration(var_id: str, expression: str | None, *, type_: str = "scalar", initial: object = 0.0) -> VariableDeclaration:
    return VariableDeclaration(
        id=var_id,
        scope="agent",
        type=type_,
        lifetime="episode",
        readable_by=["engine", "agent"],
        writable_by=["engine"],
        exposed_to=[],
        bounds=None,
        initial_value=initial,
        expression=expression,
    )


def _run_scripted(declarations: list[VariableDeclaration], xs: list[list[float]], flags: list[list[bool]], lives: list[list[bool]]):
    """Drive begin_instant → evaluate → write back → commit_instant over a scripted bar `x` and static `flag`."""
    # `x` is a stored agent variable (a meter's shape); its scripted values are written each instant.
    profile = VFSProfileCompiler().compile_profile([*declarations, _declaration("x", None)], cross_scope=[])
    evaluator = VFSEvaluator(history_spec=collect_history_requirements(None, profile))
    expressions = {d.id for d in declarations if d.expression is not None}
    state = {d.id: torch.full((2,), d.initial_value, dtype=torch.bool if d.type == "bool" else torch.float32) for d in declarations}
    trace: dict[str, list[list]] = {name: [] for name in expressions}
    for x, flag, live in zip(xs, flags, lives, strict=True):
        bars = {"x": torch.tensor(x)}
        state["flag"] = torch.tensor(flag)
        evaluator.begin_instant({**state, **bars}, torch.device("cpu"))
        result = evaluate_profile(evaluator, profile, bars, dict(state), marks=expressions)
        state.update({name: result[name] for name in expressions})
        evaluator.commit_instant({**state, **bars}, live=torch.tensor(live))
        for name in expressions:
            trace[name].append(result[name].tolist())
    return trace, evaluator


SCRIPT_X = [[1.0, 5.0], [3.0, 5.0], [2.0, 5.0], [6.0, 5.0], [4.0, 5.0]]
SCRIPT_FLAG = [[False, True], [True, True], [True, True], [False, True], [True, True]]
ALL_LIVE = [[True, True]] * 5


def test_each_operator_over_a_scripted_sequence() -> None:
    declarations = [
        _declaration("flag", None, type_="bool", initial=False),
        _declaration("lag2", "lag(x, 2)"),
        _declaration("d", "delta(x)"),
        _declaration("ma3", "moving_average(x, 3)"),
        _declaration("e", "ema(x, 0.5)"),
        _declaration("roc2", "rate_of_change(x, 2)"),
        _declaration("up", "rising_edge(flag)", type_="bool", initial=False),
        _declaration("down", "falling_edge(flag)", type_="bool", initial=False),
    ]
    trace, _ = _run_scripted(declarations, SCRIPT_X, SCRIPT_FLAG, ALL_LIVE)
    world0 = {name: [row[0] for row in rows] for name, rows in trace.items()}
    # x = 1, 3, 2, 6, 4; the pre-history (seed) is the episode-start value 1.
    assert world0["lag2"] == pytest.approx([1.0, 1.0, 1.0, 3.0, 2.0])
    assert world0["d"] == pytest.approx([0.0, 2.0, -1.0, 4.0, -2.0])
    assert world0["ma3"] == pytest.approx([1.0, 5 / 3, 2.0, 11 / 3, 4.0])
    assert world0["e"] == pytest.approx([1.0, 2.0, 2.0, 4.0, 4.0])
    assert world0["roc2"] == pytest.approx([0.0, 1.0, 0.5, 1.5, 1.0])
    # flag = F, T, T, F, T; its seed is its own episode-start value F.
    assert world0["up"] == [False, True, False, False, True]
    assert world0["down"] == [False, False, False, True, False]
    # World 1 holds x = 5 and flag = T throughout: no change, no edge.
    world1 = {name: [row[1] for row in rows] for name, rows in trace.items()}
    assert world1["d"] == pytest.approx([0.0] * 5)
    assert world1["ma3"] == pytest.approx([5.0] * 5)
    assert world1["up"] == [False] * 5 and world1["down"] == [False] * 5


def test_lag_before_history_exists_is_the_declared_initial_value_of_an_expression_variable() -> None:
    """`doubled`'s history seed is its declared initial value (7.0), not its first evaluation."""
    declarations = [
        _declaration("flag", None, type_="bool", initial=False),
        _declaration("doubled", "x * 2.0", initial=7.0),
        _declaration("prev_doubled", "lag(doubled, 2)"),
    ]
    trace, _ = _run_scripted(declarations, SCRIPT_X, SCRIPT_FLAG, ALL_LIVE)
    assert [row[0] for row in trace["prev_doubled"]] == pytest.approx([7.0, 7.0, 2.0, 6.0, 4.0])


def test_a_dead_worlds_history_does_not_advance() -> None:
    """World 0 is done from instant 2: its ring and its ema freeze; world 1's advance."""
    declarations = [
        _declaration("flag", None, type_="bool", initial=False),
        _declaration("prev", "lag(x, 1)"),
        _declaration("e", "ema(x, 0.5)"),
    ]
    xs = [[1.0, 1.0], [3.0, 3.0], [2.0, 2.0], [6.0, 6.0], [4.0, 4.0]]
    lives = [[True, True], [True, True], [False, True], [False, True], [False, True]]
    trace, _ = _run_scripted(declarations, xs, SCRIPT_FLAG, lives)
    prev = trace["prev"]
    assert [row[1] for row in prev] == pytest.approx([1.0, 1.0, 3.0, 2.0, 6.0])
    # Instant 2's sample (2.0) is never committed for world 0: the last committed is 3.0.
    assert [row[0] for row in prev] == pytest.approx([1.0, 1.0, 3.0, 3.0, 3.0])
    # ema's running state froze at instant 1's 2.0 for world 0.
    assert [row[0] for row in trace["e"]][3:] == pytest.approx([0.5 * 6.0 + 0.5 * 2.0, 0.5 * 4.0 + 0.5 * 2.0])


# --- lag-only self-edges ------------------------------------------------------------------------


def test_a_lag_self_edge_accumulator_is_one_declaration(tmp_path: Path) -> None:
    """`streak` counts the ticks since public_state last passed 1.5; -1.0 seeds the first tick to 0."""
    pack = _pack(tmp_path, [_decl("streak", initial_value=-1.0, expression="where(public_state > 1.5, 0.0, lag(streak, 1) + 1.0)")])
    universe = _compile(pack)
    assert universe.vfs_history_spec == {"vfs.streak": 1}
    env, step = _env(universe)
    values = [_reg(env, "streak")]
    for name in ("WAIT", "WAIT", "ADVANCE", "ADVANCE", "WAIT", "WAIT"):
        step(torch.tensor([_action(env, name), _action(env, "WAIT")]))
        values.append(_reg(env, "streak"))
    # World 0: public_state 0,0,0,1,2,2,2 -> passes 1.5 at the 4th step and stays there.
    assert [v[0] for v in values] == [0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0]
    assert [v[1] for v in values] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]


def test_a_cycle_closed_only_by_lag_sorts_and_evaluates(tmp_path: Path) -> None:
    pack = _pack(tmp_path, [_decl("a", expression="lag(b, 1) + 1.0"), _decl("b", expression="a * 2.0")])
    env, step = _env(_compile(pack))
    seen = [(_reg(env, "a")[0], _reg(env, "b")[0])]
    for _ in range(2):
        step(_all(env, "WAIT"))
        seen.append((_reg(env, "a")[0], _reg(env, "b")[0]))
    assert seen == [(1.0, 2.0), (3.0, 6.0), (7.0, 14.0)]


@pytest.mark.parametrize(
    "declarations",
    [
        [_decl("bad", expression="bad + 1.0")],
        [_decl("bad", expression="delta(bad) + 1.0")],
        [_decl("bad", expression="ema(bad, 0.5)")],
        [_decl("a", expression="b + 1.0"), _decl("b", expression="lag(a, 1) + a")],
    ],
    ids=["plain_self", "delta_self", "ema_self", "two_cycle_not_broken_by_lag"],
)
def test_a_cycle_not_closed_by_lag_still_refuses(tmp_path: Path, declarations: list[dict]) -> None:
    with pytest.raises(CompilationError, match="Circular dependency detected"):
        _compile(_pack(tmp_path, declarations))


def test_lag_of_an_agent_variable_in_a_global_expression_is_still_scope_widening(tmp_path: Path) -> None:
    with pytest.raises(CompilationError, match="cannot widen to per-agent state"):
        _compile(_pack(tmp_path, [_decl("g", scope="global", expression="lag(public_state, 1)")]))


# --- reset and persistent lifetime --------------------------------------------------------------


def test_episode_history_restarts_at_reset_from_the_declared_initial_value(tmp_path: Path) -> None:
    parent = _history_parent(_pack(tmp_path, [_decl("prev_public", expression="lag(public_state, 1)")]))
    env = parent.env
    for _ in range(3):
        _tick_parent(parent, "ADVANCE")
    assert _reg(env, "prev_public") == [2.0, 2.0]
    parent.complete()
    parent.enter(batch=1)
    # public_state is back at 0.0, and so is its history: not last episode's 3.0.
    assert _reg(env, "prev_public") == [0.0, 0.0]
    _tick_parent(parent, "WAIT")
    assert _reg(env, "prev_public") == [0.0, 0.0]


def _persistent_pack(tmp_path: Path, name: str = "pack") -> Path:
    return _pack(
        tmp_path,
        [
            _decl("p_count", scope="global", lifetime="persistent", expression="lag(p_count, 1) + 1.0"),
            _decl("p_lag3", scope="global", expression="lag(p_count, 3)"),
        ],
        name=name,
    )


def test_a_persistent_variables_history_is_seeded_with_its_carried_value_at_reset(tmp_path: Path) -> None:
    """History is episode-scoped for every lifetime. A persistent value carries across the
    reset, so `lag(p, 1)` continues the accumulation exactly, and every deeper lag collapses
    to the carried value until the ring refills."""
    parent = _history_parent(_persistent_pack(tmp_path))
    env = parent.env
    for _ in range(4):
        _tick_parent(parent, "WAIT")
    assert _reg(env, "p_count") == [5.0, 5.0]  # instants 0..4
    assert _reg(env, "p_lag3") == [2.0, 2.0]
    parent.complete()
    parent.enter(batch=1)
    assert _reg(env, "p_count") == [6.0, 6.0]  # lag(p_count, 1) = the carried 5.0
    assert _reg(env, "p_lag3") == [5.0, 5.0]  # not 3.0: the previous episode is not history
    trace = []
    for _ in range(3):
        _tick_parent(parent, "WAIT")
        trace.append((_reg(env, "p_count")[0], _reg(env, "p_lag3")[0]))
    assert trace == [(7.0, 5.0), (8.0, 5.0), (9.0, 6.0)]


def test_resume_from_the_persistent_snapshot_reproduces_history_exactly(tmp_path: Path) -> None:
    """Checkpoints are taken between episodes and resume begins with reset(), which seeds
    every ring from the restored registry: history needs no checkpoint of its own."""
    pack = _persistent_pack(tmp_path)
    continuing = _history_parent(pack)
    for _ in range(4):
        _tick_parent(continuing, "WAIT")
    continuing.complete()
    resumed = build_authored_parent(pack, continuing.env.world_ids, level_name=LEVEL)
    resumed.restore_completed(continuing.completed_transport())
    for parent in (continuing, resumed):
        parent.enter(batch=1)
    for _ in range(4):
        for name in ("p_count", "p_lag3"):
            assert _reg(resumed.env, name) == _reg(continuing.env, name)
        for parent in (continuing, resumed):
            _tick_parent(parent, "WAIT")


# --- per-world independence ---------------------------------------------------------------------


def test_history_is_per_world_a_world0_difference_never_reaches_world1(tmp_path: Path) -> None:
    pack = _pack(
        tmp_path,
        [
            _decl("prev2", expression="lag(public_state, 2)"),
            _decl("smooth", expression="ema(public_state, 0.3)"),
            _decl("climb", expression="rate_of_change(public_state, 2)"),
        ],
    )
    universe = _compile(pack)
    (run_a, step_a), (run_b, step_b) = _env(universe), _env(universe)
    wait, advance = _action(run_a, "WAIT"), _action(run_a, "ADVANCE")
    for k in range(5):
        step_a(torch.tensor([advance, wait]))
        step_b(torch.tensor([wait if k % 2 else advance, wait]))
        for var_id in ("prev2", "smooth", "climb"):
            assert _reg(run_a, var_id)[1] == _reg(run_b, var_id)[1], (k, var_id)
    assert _reg(run_a, "smooth")[0] != _reg(run_b, "smooth")[0]


def test_a_done_worlds_history_freezes_in_the_environment(tmp_path: Path) -> None:
    pack = _pack(tmp_path, [_decl("prev_tick", scope="global", expression="lag(tick, 1)")])
    path = pack / "actions.yaml"
    data = yaml.safe_load(path.read_text())
    advance = next(action for action in data["actions"]["custom_actions"] if action["name"] == "ADVANCE")
    write = dict(advance["writes"][0], variable_id="energy", expression="0.0", composition="overwrite", telemetry_label="end_lane")
    advance["writes"].append(write)
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    env, step = _env(_compile(pack))
    for _ in range(2):
        step(_all(env, "WAIT"))
    result = step(torch.tensor([_action(env, "ADVANCE"), _action(env, "WAIT")]))
    assert result.dones.tolist() == [True, False]
    assert _reg(env, "prev_tick") == [2.0, 2.0]
    for _ in range(2):
        step(_all(env, "WAIT"))
    # World 0 keeps the lag it published on tick 3. Only world 1 reads tick 4.
    assert _reg(env, "prev_tick") == [2.0, 4.0]


# --- history in the hash ------------------------------------------------------------------------


def test_the_hash_moves_with_the_lag_depth(tmp_path: Path) -> None:
    shallow = _compile(_pack(tmp_path, [_decl("prev", expression="lag(public_state, 1)")], name="shallow"))
    deep = _compile(_pack(tmp_path, [_decl("prev", expression="lag(public_state, 2)")], name="deep"))
    assert shallow.vfs_history_spec == {"vfs.public_state": 1}
    assert deep.vfs_history_spec == {"vfs.public_state": 2}
    assert shallow.get_level(LEVEL).vfs_hash != deep.get_level(LEVEL).vfs_hash
    profiles = [(u.compiled_vfs_profiles.global_profile, u.compiled_vfs_profiles.agent_profile) for u in (shallow, deep)]
    assert compute_expression_schema_hash(global_profile=profiles[0][0], agent_profile=profiles[0][1]) != compute_expression_schema_hash(
        global_profile=profiles[1][0], agent_profile=profiles[1][1]
    )


def test_a_lag_read_is_not_a_dependency_but_a_same_instant_read_is(tmp_path: Path) -> None:
    universe = _compile(
        _pack(tmp_path, [_decl("a", expression="lag(b, 1) + public_state"), _decl("b", expression="a * 2.0")]),
    )
    dependencies = universe.compiled_vfs_profiles.agent_profile.dependencies
    assert dependencies["a"] == ("public_state",)  # b is read through lag: no edge
    assert dependencies["b"] == ("a",)


# --- the worked example: L5 time_since_last_sleep -----------------------------------------------


def test_l5_time_since_last_sleep_counts_ticks_since_energy_last_rose() -> None:
    universe = _compile(L5)
    assert universe.vfs_history_spec == {"vfs.energy": 1, "vfs.time_since_last_sleep": 1}
    env, step = _env(universe, level=L5_LEVEL)
    sleep = env.affordance_layout["SLEEP"]
    targets = env.positions.clone()
    targets[0] = sleep[0]
    occupied = {tuple(pos[0].tolist()) for _, pos in env.affordance_layout.items()}
    targets[1] = torch.tensor(next((x, y) for x in range(7, -1, -1) for y in range(7, -1, -1) if (x, y) not in occupied))
    walk_to_positions(env, step, targets)
    wait, interact = _action(env, "WAIT"), _action(env, "INTERACT")
    values = [_reg(env, "time_since_last_sleep")]
    for k in range(6):
        step(torch.tensor([interact if k == 3 else wait, wait]))
        values.append(_reg(env, "time_since_last_sleep"))
    assert [v[0] for v in values] == [values[0][0] + i for i in range(4)] + [0.0, 1.0, 2.0]
    assert [v[1] for v in values] == [values[0][1] + i for i in range(7)]


@pytest.mark.parametrize("depth", [256, 257, 300])
def test_large_authorised_windows_use_one_ring_per_input(tmp_path: Path, depth: int) -> None:
    pack = _pack(
        tmp_path,
        [
            _decl("earlier", expression=f"lag(public_state, {depth})"),
            _decl("average", expression=f"moving_average(public_state, {depth})"),
        ],
    )
    universe = _compile(pack)
    assert universe.vfs_history_spec["vfs.public_state"] == depth
    env, step = _env(universe)
    step(_all(env, "ADVANCE"))
    assert _reg(env, "earlier") == [0, 0]
    assert _reg(env, "average") == pytest.approx([1 / depth, 1 / depth])


def test_history_refusal_accounts_for_the_batch_before_allocation(tmp_path: Path) -> None:
    pack = _pack(tmp_path, [_decl("earlier", expression="lag(public_state, 500001)")])
    run = pack / "levels" / LEVEL / "run.yaml"
    settings = yaml.safe_load(run.read_text())
    settings["run"]["identity"]["worlds"] = 2
    run.write_text(yaml.safe_dump(settings, sort_keys=False))
    with pytest.raises(CompilationError, match=r"public_state.*1000002.*1000000") as refusal:
        _compile(pack)
    assert "run.yaml" in str(refusal.value)


def test_long_and_short_reads_share_a_ring_with_independent_cursors() -> None:
    from townlet.world.expression.history import TemporalHistory

    history = TemporalHistory({"vfs.tick": 300}, torch.device("cpu"))
    first = 2**24
    tick = torch.tensor([first, first])
    history.seed({"tick": tick})
    for i in range(1, 603):
        tick = torch.tensor([first + i, first + i // 2])
        history.commit({"tick": tick}, torch.tensor([True, i % 2 == 0]))
    assert history.lag("vfs.tick", 300).tolist() == [first + 303, first + 2]
    for window in (1, 10, 256, 257, 301):
        actual = history.moving_average("vfs.tick", tick + 1, window)
        expected = (tick.double() + 1 - (window - 1) / 2).float()
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("window", [1, 2, 257, 250_000])
def test_integer_history_preserves_low_bits_before_dividing(device: torch.device, window: int) -> None:
    """Adjacent ticks, cancelling totals and opposite int64 extremes all produce float32."""
    profile = VFSProfileCompiler().compile_profile(
        [
            _declaration("clock", None, type_="int", initial=0),
            _declaration("debt", None, type_="int", initial=0),
            _declaration("rate", f"rate_of_change(clock, {window})"),
            _declaration("mean", f"moving_average(debt, {window})"),
        ],
        cross_scope=[],
    )
    evaluator = VFSEvaluator(history_spec=collect_history_requirements(None, profile))
    high, low = 2**63 - 1, -(2**63)
    # Four worlds at a 250,000-sample depth exercise the full per-ring budget.
    part = high // max(1, window - 1)
    total = part * (window - 1)
    before = [2**53, -(2**53), low, high]
    after = [2**53 + 1, -(2**53) - 1, high, low]
    seed = [part, -part, low, high]
    current = [1 - total, total - 1, high, low]
    evaluator.begin_instant({"clock": torch.tensor(before, device=device), "debt": torch.tensor(seed, device=device)}, device)
    inputs = {"clock": torch.tensor(after, device=device), "debt": torch.tensor(current, device=device)}
    result = evaluate_profile(evaluator, profile, {}, inputs, device=device, marks={"rate", "mean"})
    rate = [(now - past) / window for now, past in zip(after, before, strict=True)]
    mean = [(now + (window - 1) * past) / window for now, past in zip(current, seed, strict=True)]
    for name, expected in (("mean", mean), ("rate", rate)):
        assert result[name].dtype == torch.float32
        assert torch.equal(result[name], torch.tensor(expected, dtype=torch.float32, device=device))


def test_actual_history_storage_refuses_before_creating_any_ring() -> None:
    from townlet.world.expression.history import TemporalHistory

    history = TemporalHistory({"vfs.a": 1, "vfs.b": 500_001}, torch.device("cpu"))
    with pytest.raises(ValueError, match=r"b.*1000002.*1000000"):
        history.seed({"a": torch.zeros(2), "b": torch.zeros(2)})
    assert not history.seeded
