"""Random draws reach VFS state (re-review `authoring` A2).

`uniform` and `normal_dist` are admitted in global and agent variable expressions,
transition rules and action writes. A draw is one per row of its context, from that
world's own counter-based values (`townlet.vfs.random_draws`, S1): world w's draws
depend on the run seed, the episode, the tick, the draw site and w alone, never on the
batch size or on another world's actions. The item spawn predicate carries no stream and refuses.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import append_rules, authored_rules_path
from tests.test_townlet.helpers.expression import evaluate_profile
from tests.test_townlet.helpers.group_declarations import append_members
from tests.test_townlet.helpers.manual_episode import start_manual_episode
from tests.test_townlet.regressions.fixtures.episode_lanes import build_authored_parent, step_named_actions
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.determinism import seed_all
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.items.manager import SpawnPredicateReads
from townlet.universe import __main__ as compiler_cli
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError
from townlet.vfs.evaluator import VFSEvaluator
from townlet.vfs.namespace import SPAWN_PREDICATE
from townlet.vfs.profiles import CompiledGlobalProfile, CompiledVariable
from townlet.vfs.random_draws import DrawStream, VFSRandomness, VFSWorldContext, reference_uniform
from townlet.vfs.schema import VariableDef, VariableScope
from townlet.vfs.vtc import VTCTransitionRuleProgram, VTCWriteTarget, compile_vtc_transition_rules
from townlet.world.expression import ExpressionParser
from townlet.world.expression.checked import ExpressionCheckError, Origin, check_expr

REPO = Path(__file__).resolve().parents[4]
WITNESS = REPO / "configs" / "static_epistemic_access"
LEVEL = "L0_simple"
N = 4
STEPS = 64
MINMAX = {"kind": "minmax", "min": 0.0, "max": 3.0, "clip": True}


def _environment(universe, num_agents: int = N, seed: int = 7):
    ids = tuple(f"expression-world-{index}" for index in range(num_agents))
    roster = WorldRosterDeclaration.from_dict({"schema": "world-roster-v1", "world_ids": list(ids)})
    return VectorizedHamletEnv.from_universe(
        universe,
        num_agents=num_agents,
        level_name=LEVEL,
        device="cpu",
        world_roster=roster,
        training_seed=seed,
        lane_world_ids=ids,
    )


def _started(universe, num_agents: int = N, seed: int = 7):
    env = _environment(universe, num_agents, seed)
    observation, step = start_manual_episode(env, training_seed=seed)
    return env, observation, step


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


def _rule(rule_id: str, variable_id: str, expression: str, *, condition: str | None = None, composition: str = "overwrite") -> dict:
    return {
        "id": rule_id,
        "priority": None,
        "phase": "after_effects",
        "condition": condition,
        "writes": [
            {
                "variable_id": variable_id,
                "expression": expression,
                "composition": composition,
                "condition": None,
                "clamp": None,
                "phase": None,
                "priority": None,
                "telemetry_label": None,
            }
        ],
    }


def _pack(
    tmp_path: Path,
    declarations: list[dict],
    *,
    rules: list[dict] | None = None,
    advance_writes: list[dict] | None = None,
    name: str = "pack",
) -> Path:
    pack = tmp_path / name
    shutil.copytree(WITNESS, pack, ignore=shutil.ignore_patterns(".compiled"))
    append_members(pack, declarations)
    if rules is not None:
        append_rules(pack, rules)
    if advance_writes is not None:
        actions_path = pack / "actions.yaml"
        actions = yaml.safe_load(actions_path.read_text())
        advance = next(action for action in actions["actions"]["custom_actions"] if action["name"] == "ADVANCE")
        advance["writes"] += advance_writes
        actions_path.write_text(yaml.safe_dump(actions, sort_keys=False))
    return pack


def _compile(pack: Path):
    return UniverseCompiler().compile(pack, use_cache=False)


def _refusal(pack: Path) -> str:
    with pytest.raises(CompilationError) as excinfo:
        _compile(pack)
    return str(excinfo.value)


def _action(env, name: str) -> int:
    return next(index for index, action in enumerate(env.action_space.actions) if action.name == name)


def _reg(env, var_id: str) -> torch.Tensor:
    return env.vfs_registry.get(var_id, reader="engine")


# The authored mechanics under test: per-world weather that re-rolls every 4 ticks (a
# global expression closed through `lag`), a per-agent literal-argument draw, a draw around
# a per-agent value, a rule rolling a global, and an action write rolling an agent value.
RANDOM_DECLARATIONS = [
    _decl(
        "weather",
        scope="global",
        expression="where(tick % 4 == 0, uniform(0.0, 3.0), lag(weather, 1))",
        semantic_type="custom",
        exposed_to=["agent"],
        normalization=MINMAX,
    ),
    _decl("noise", expression="uniform(0.0, 1.0)"),
    _decl("jitter", expression="normal_dist(public_state, 0.1)"),
    _decl("yesterday", scope="global", expression="lag(weather, 1)"),
    _decl("roll", scope="global"),
    _decl("luck"),
]
RANDOM_RULES = [_rule("roll_rule", "roll", "uniform(0.0, 1.0)")]
ADVANCE_LUCK = [
    {
        "variable_id": "luck",
        "expression": "uniform(0.0, 1.0)",
        "condition": None,
        "composition": "overwrite",
        "phase": "after_completions",
        "priority": 0,
        "clamp": None,
        "telemetry_label": "advance_luck",
    }
]
RANDOM_VARIABLES = ("weather", "noise", "jitter", "yesterday", "roll", "luck")


@pytest.fixture(scope="module")
def random_universe(tmp_path_factory: pytest.TempPathFactory):
    return _compile(_pack(tmp_path_factory.mktemp("random"), RANDOM_DECLARATIONS, rules=RANDOM_RULES, advance_writes=ADVANCE_LUCK))


def _snapshot(env, world: int, obs: torch.Tensor) -> dict[str, Any]:
    return {
        "obs": obs[world].clone(),
        "meters": env.vfs_registry.agent_state()[world].clone(),
        "position": env.positions[world].clone(),
        "registry": {var_id: _reg(env, var_id)[world].clone() for var_id in env.vfs_registry.variables},
    }


def _run(universe, actions: list[torch.Tensor], *, num_agents: int = N, seed: int = 7) -> list[list[dict[str, Any]]]:
    """Per step (reset first), every world's snapshot."""
    seed_all(seed)
    env, obs, step = _started(universe, num_agents, seed)
    trace = [[_snapshot(env, world, obs) for world in range(num_agents)]]
    for step_actions in actions:
        obs = step(step_actions).observations
        trace.append([_snapshot(env, world, obs) for world in range(num_agents)])
    return trace


def _assert_equal(a: Any, b: Any, where: str) -> None:
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b), where
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), where
        for key in a:
            _assert_equal(a[key], b[key], f"{where}.{key}")
    elif isinstance(a, list):
        assert len(a) == len(b), where
        for index, (left, right) in enumerate(zip(a, b, strict=True)):
            _assert_equal(left, right, f"{where}[{index}]")
    else:
        assert a == b, where


def _quiet(env_like_num_agents: int, wait: int, steps: int) -> list[torch.Tensor]:
    return [torch.full((env_like_num_agents,), wait, dtype=torch.long) for _ in range(steps)]


# --- admission -------------------------------------------------------------------------------


def test_random_draws_compile_in_expressions_rules_and_action_writes(random_universe) -> None:
    schedule = random_universe.get_level(LEVEL).transition_schedule
    # Apart from the witness level's own meter dynamics (tick_* and cascade_* rules, and its
    # move_cost and interact_cost action costs), the one rule rolls `roll`.
    rules = schedule.transition_rule_program.rules
    dynamics = [rule for rule in rules if rule.rule_id.startswith(("tick_", "cascade_")) or rule.rule_id in ("move_cost", "interact_cost")]
    assert {rule.variable_id for rule in rules if rule not in dynamics} == {"roll"}
    assert "luck" in {write.variable_id for write in schedule.action_write_program.writes}


def test_a_literal_argument_draw_in_an_agent_expression_is_one_draw_per_row(random_universe) -> None:
    seed_all(3)
    env, _, step = _started(random_universe, seed=3)
    noise = _reg(env, "noise")
    assert noise.shape == (N,)
    assert len(set(noise.tolist())) == N
    assert torch.all((noise >= 0.0) & (noise < 1.0))


def test_a_global_draw_differs_across_worlds_and_a_rule_rolls_per_world(random_universe) -> None:
    seed_all(3)
    env, _, step = _started(random_universe, seed=3)
    wait = _action(env, "WAIT")
    step(torch.full((N,), wait, dtype=torch.long))
    assert len(set(_reg(env, "weather").tolist())) == N
    assert len(set(_reg(env, "roll").tolist())) == N
    assert torch.all((_reg(env, "weather") >= 0.0) & (_reg(env, "weather") < 3.0))


def test_weather_holds_for_k_ticks_and_lag_of_a_random_variable_reads_its_history(random_universe) -> None:
    seed_all(5)
    env, _, step = _started(random_universe, seed=5)
    wait = torch.full((N,), _action(env, "WAIT"), dtype=torch.long)
    weather = [_reg(env, "weather").clone()]
    yesterday = [_reg(env, "yesterday").clone()]
    for _ in range(9):
        step(wait)
        weather.append(_reg(env, "weather").clone())
        yesterday.append(_reg(env, "yesterday").clone())
    # Ticks 0..3 hold the tick-0 roll, 4..7 the tick-4 roll, 8.. the tick-8 roll.
    for tick in range(1, 4):
        assert torch.equal(weather[tick], weather[0]), tick
    for tick in range(5, 8):
        assert torch.equal(weather[tick], weather[4]), tick
    assert not torch.equal(weather[4], weather[0])
    assert not torch.equal(weather[8], weather[4])
    # `yesterday` is the committed weather of the previous instant (the declared 0.0 at tick 0).
    assert torch.equal(yesterday[0], torch.zeros(N))
    for tick in range(1, 10):
        assert torch.equal(yesterday[tick], weather[tick - 1]), tick


def test_an_action_write_draw_lands_on_the_acting_agents_row_only(random_universe) -> None:
    seed_all(5)
    env, _, step = _started(random_universe, seed=5)
    actions = torch.full((N,), _action(env, "WAIT"), dtype=torch.long)
    actions[1] = _action(env, "ADVANCE")
    step(actions)
    luck = _reg(env, "luck")
    assert luck[1] != 0.0
    assert torch.equal(luck[[0, 2, 3]], torch.zeros(3))


# --- S1: isolation, reproducibility, batch-size independence --------------------------------


def test_same_seed_runs_are_bitwise_identical(random_universe) -> None:
    seed_all(7)
    probe = _environment(random_universe)
    wait, advance = _action(probe, "WAIT"), _action(probe, "ADVANCE")
    actions = _quiet(N, wait, STEPS)
    for step in range(0, STEPS, 3):
        actions[step] = actions[step].clone()
        actions[step][step % N] = advance
    _assert_equal(_run(random_universe, actions), _run(random_universe, actions), "A/A")


def test_world0s_actions_leave_every_other_worlds_draws_identical(random_universe) -> None:
    seed_all(7)
    probe = _environment(random_universe)
    wait, advance = _action(probe, "WAIT"), _action(probe, "ADVANCE")
    env, _, _ = _started(random_universe)
    movements = [action for action in env.action_space.actions if action.type == "movement"]
    forward = next(action for action in movements if env.get_action_masks()[0, action.id])
    backward = next(action for action in movements if tuple(action.delta) == tuple(-v for v in forward.delta))
    movement = (forward.id, backward.id)
    quiet = _quiet(N, wait, STEPS)
    busy = [row.clone() for row in quiet]
    for step in range(STEPS):
        busy[step][0] = advance if step % 2 else movement[(step // 2) % len(movement)]

    trace_a = _run(random_universe, quiet)
    trace_b = _run(random_universe, busy)

    for step, (snap_a, snap_b) in enumerate(zip(trace_a, trace_b, strict=True)):
        for world in range(1, N):
            _assert_equal(snap_a[world], snap_b[world], f"step {step} world {world}")
    # World 0 did act: its action-write draw and its public state moved.
    assert trace_b[-1][0]["registry"]["luck"] != 0.0
    assert trace_b[-1][0]["registry"]["public_state"] > 0.0


def test_a_worlds_draws_do_not_depend_on_the_batch_size(random_universe) -> None:
    seed_all(7)
    probe = _environment(random_universe)
    wait = _action(probe, "WAIT")
    small = _run(random_universe, _quiet(N, wait, 16), num_agents=N)
    large = _run(random_universe, _quiet(2 * N, wait, 16), num_agents=2 * N)
    for step, (snap_small, snap_large) in enumerate(zip(small, large, strict=True)):
        for world in range(N):
            for var_id in ("weather", "noise", "roll", "yesterday"):
                assert torch.equal(snap_small[world]["registry"][var_id], snap_large[world]["registry"][var_id]), (step, world, var_id)


def test_a_new_episode_re_derives_every_worlds_stream(tmp_path):
    pack = _pack(tmp_path, RANDOM_DECLARATIONS, rules=RANDOM_RULES, advance_writes=ADVANCE_LUCK)
    path = pack / "levels" / LEVEL / "run.yaml"
    data = yaml.safe_load(path.read_text())
    data["run"]["identity"]["seed"] = 11
    data["run"]["identity"]["worlds"] = N
    path.write_text(yaml.safe_dump(data))
    parent = build_authored_parent(pack, tuple(f"expression-world-{i}" for i in range(N)), level_name=LEVEL)
    parent.enter()
    first = _reg(parent.env, "noise").clone()
    step_named_actions(parent, ("WAIT",) * N)
    parent.complete()
    parent.enter(batch=1)
    assert torch.all(_reg(parent.env, "noise") != first)


# --- lifetimes and consumers -----------------------------------------------------------------


def test_a_random_expression_is_stored_not_inlined_so_a_rule_reads_the_observed_draw(tmp_path: Path) -> None:
    """Inlining `coin` into the rule would draw again; the rule must see the value the observation showed."""
    pack = _pack(
        tmp_path,
        [_decl("coin", scope="global", expression="uniform(0.0, 1.0)"), _decl("copy", scope="global")],
        rules=[_rule("copy_rule", "copy", "coin")],
    )
    universe = _compile(pack)
    seed_all(2)
    env, _, step = _started(universe, seed=2)
    wait = torch.full((N,), _action(env, "WAIT"), dtype=torch.long)
    for _ in range(3):
        shown = _reg(env, "coin").clone()
        step(wait)
        # The rule ran at instant k on the draw the instant-k observation carried; `coin`
        # then re-rolled for instant k+1.
        assert torch.equal(_reg(env, "copy"), shown)
        assert not torch.equal(_reg(env, "coin"), shown)


def test_a_formula_combines_fresh_stock_with_one_saved_rate_while_a_sampled_product_stays_fixed(tmp_path: Path) -> None:
    pack = _pack(
        tmp_path,
        [
            _decl("stock", initial_value=2.0, bounds=[0.0, 10.0]),
            _decl("rate", expression="uniform(0.0, 1.0)"),
            _decl("price", expression="fraction(stock) * rate"),
            _decl("quote", expression="fraction(stock) * uniform(0.0, 1.0)"),
            _decl("first"),
            _decl("second"),
            _decl("fixed"),
        ],
        rules=[
            {**_rule("restock", "stock", "8.0"), "phase": "after_interactions"},
            _rule("customer_a", "first", "price"),
            _rule("customer_b", "second", "price"),
            _rule("keep_quote", "fixed", "quote"),
        ],
    )
    whole = _compile(pack)
    # Write the later fragment first. Its declared order must still preserve the same reads and draw identities.
    source = authored_rules_path(pack)
    data = yaml.safe_load(source.read_text())["rules"]
    rows = data["rules"]
    fragments = [
        {"rules": {**data, "rules": part, "fragment_order": {"rules": order}}} for order, part in ((20, rows[-3:]), (10, rows[:-3]))
    ]
    source.write_text(yaml.safe_dump_all(fragments, sort_keys=False))
    split = CompiledUniverse.from_dict(_compile(pack).to_dict())
    assert whole.get_level(LEVEL).family_hashes == split.get_level(LEVEL).family_hashes
    samples = []
    for universe in (whole, split):
        env, _, step = _started(universe)
        rate, quote = _reg(env, "rate").clone(), _reg(env, "quote").clone()
        step(torch.full((N,), _action(env, "WAIT"), dtype=torch.long))
        assert torch.equal(_reg(env, "first"), 0.8 * rate)
        assert torch.equal(_reg(env, "second"), 0.8 * rate)
        assert torch.equal(_reg(env, "fixed"), quote)
        samples.append(torch.stack((rate, quote, _reg(env, "rate"), _reg(env, "quote"))))
    assert torch.equal(*samples)


def test_inspect_names_saved_samples_and_only_the_shared_condition_draws(tmp_path, capsys, monkeypatch):
    draw = "uniform(0.0, 1.0)"
    rule = _rule("test_both", "first", f"rate + {draw}", condition=f"{draw} < 0.5")
    write = rule["writes"][0]
    write["condition"] = rule["condition"]  # Identical text, but this second call belongs to each write.
    rule["writes"].append({**write, "variable_id": "second"})
    pack = _pack(
        tmp_path,
        [_decl("rate", expression=draw), _decl("weather", scope="global", expression=draw), _decl("first"), _decl("second")],
        rules=[rule],
    )
    product = _compile(pack)
    artifact = tmp_path / "shared.msgpack"
    product.save_to_cache(artifact)
    capsys.readouterr()
    monkeypatch.setattr(DrawStream, "uniform", lambda *_: pytest.fail("Inspection consumed a sample"))
    command = ["inspect", str(artifact), "--level", LEVEL]
    assert compiler_cli.main([*command, "--format", "json"]) == 0
    report = json.loads(capsys.readouterr().out)
    samples = {row["site"]: row["scope"] for row in report["sampled_variables"]}
    assert samples["var:rate"] == "agent" and samples["var:weather"] == "global"
    writes = [row for row in report["rule_writes"] if row["rule"] == "test_both"]
    assert [row["target"] for row in writes] == ["first", "second"]
    assert [row["rule_condition_draws"] for row in writes] == [{"site": "rule:test_both:condition", "calls": 1, "scope": "agent"}] * 2
    assert compiler_cli.main(command) == 0
    table = capsys.readouterr().out
    assert "var:rate (agent)" in table and "var:weather (global)" in table
    assert table.count("rule:test_both:condition (1 draw per agent row)") == 2


@pytest.mark.parametrize("formula", ["(stock + stock)", "twice"])
def test_reuse_preserves_discarded_draws_and_the_shared_rule_condition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, formula: str
) -> None:
    draw = "uniform(0.0, 1.0)"
    # The discarded branch must draw, but its invalid arithmetic must stay discarded.
    expression = f"where(stock < 0.0, {draw} + 1.0 / (stock - stock), {formula}) - {formula} + {draw}"
    predicate = f"{formula} > 0.0 and {draw} < 1.0"
    rule = _rule("check_draws", "first", expression, condition=predicate)
    write = rule["writes"][0]
    write["condition"] = predicate
    rule["writes"].append({**write, "variable_id": "second"})
    universe = _compile(
        _pack(
            tmp_path,
            [_decl("stock", initial_value=1.0), _decl("twice", expression="stock + stock"), _decl("first"), _decl("second")],
            rules=[rule],
        )
    )
    rules = universe.get_level(LEVEL).transition_schedule.transition_rule_program
    program = VTCTransitionRuleProgram(tuple(r for r in rules.rules if r.rule_id == "check_draws"), rules.symbols)
    device = torch.device("cpu")
    ids = ("left", "right")
    source = VFSRandomness(context=VFSWorldContext(training_seed=7, world_ids=ids, world_episode_seqs=(1, 1)))
    observed: list[torch.Tensor] = []
    uniform = DrawStream.uniform

    def record(self: DrawStream, name: str, like: torch.Tensor) -> torch.Tensor:
        observed.append(uniform(self, name, like))
        return observed[-1]

    def expected(site: str, ordinal: int) -> torch.Tensor:
        return torch.tensor(
            [
                reference_uniform(training_seed=7, world_id=world, world_episode_seq=1, tick=5, site=site, ordinal=ordinal, element=0)
                for world in ids
            ]
        )

    monkeypatch.setattr(DrawStream, "uniform", record)
    result = program.apply(
        vfs_state={"stock": torch.tensor([1.0, 2.0]), "first": torch.zeros(2), "second": torch.zeros(2)},
        active_mask=torch.ones(2, dtype=torch.bool),
        device=device,
        draws=source.instant(tick=5, device=device),
        interactions=None,
        variable_bounds={},
        day_length=None,
        literals=program.bind_literals(device),
    )
    assert len(observed) == 8
    for index, target in enumerate(("first", "second")):
        shared, local, discarded, used = observed[4 * index : 4 * (index + 1)]
        assert torch.equal(shared, expected("rule:check_draws:condition", 0))
        assert torch.equal(local, expected(f"rule:check_draws:{index}:condition", 0))
        assert torch.equal(discarded, expected(f"rule:check_draws:{index}:expression", 0))
        assert torch.equal(used, expected(f"rule:check_draws:{index}:expression", 1))
        assert torch.equal(result.values[target], used)


def test_a_tick_lifetime_random_expression_compiles_but_a_rule_reading_it_refuses(tmp_path: Path) -> None:
    _compile(_pack(tmp_path, [_decl("flash", scope="global", lifetime="tick", expression="uniform(0.0, 1.0)")], name="alone"))
    message = _refusal(
        _pack(
            tmp_path,
            [_decl("flash", scope="global", lifetime="tick", expression="uniform(0.0, 1.0)"), _decl("copy", scope="global")],
            rules=[_rule("copy_rule", "copy", "flash")],
            name="read",
        )
    )
    assert "tick-lifetime expression variable 'flash'" in message
    assert "a random stream on the context" in message
    assert "lifetime episode" in message


def test_an_item_spawn_predicate_refuses_a_draw_and_names_the_expression_variable_route() -> None:
    namespace = SpawnPredicateReads.namespace(
        variables=[
            VariableDef(
                computed=False,
                bounds=None,
                id="g",
                scope="global",
                type="scalar",
                lifetime="episode",
                default=0.0,
                readable_by=["engine"],
                writable_by=["engine"],
            )
        ],
    )
    with pytest.raises(ExpressionCheckError) as caught:
        check_expr("uniform(0.0, 1.0) < g", Origin.synthetic("<spawn predicate>", "when"), SPAWN_PREDICATE, namespace)
    (refusal,) = [message for _, message in caught.value.problems]
    assert "'uniform', which needs a random stream on the context, which an item spawn predicate does not carry" in refusal
    assert "Declare the quantity as a global or agent expression variable and read it by name" in refusal


# --- the engine never falls through to torch's global stream --------------------------------


def _profile(expression: str) -> CompiledGlobalProfile:
    variable = CompiledVariable(
        bounds=None,
        readable_by=("engine", "agent"),
        writable_by=("engine",),
        name="x",
        lifetime="episode",
        type="float",
        exposed_to=(),
        expression=expression,
        ast=ExpressionParser().parse(expression),
    )
    return CompiledGlobalProfile(variables=[variable], dependencies={"x": ()})


def test_the_profile_evaluator_refuses_to_sample_without_the_world_streams() -> None:
    evaluator = VFSEvaluator(history_spec=None)
    with pytest.raises(RuntimeError, match=r"Engine defect: expression variable\(s\) \['x'\] sample"):
        evaluate_profile(evaluator, _profile("uniform(0.0, 1.0)"), bars={}, vfs_state={}, marks={"x"}, device=torch.device("cpu"))
    ids = ("profile-west", "profile-center", "profile-east")
    randomness = VFSRandomness(context=VFSWorldContext(training_seed=7, world_ids=ids, world_episode_seqs=(1, 1, 1)))
    drawn = evaluate_profile(
        evaluator,
        _profile("uniform(0.0, 1.0)"),
        bars={},
        vfs_state={},
        marks={"x"},
        device=torch.device("cpu"),
        draws=randomness.instant(tick=5, device=torch.device("cpu")),
    )["x"]
    assert drawn.shape == (3,)
    expected = [
        reference_uniform(training_seed=7, world_id=world_id, world_episode_seq=1, tick=5, site="var:x", ordinal=0, element=0)
        for world_id in ids
    ]
    assert drawn.tolist() == pytest.approx(expected, abs=0.0)


def test_a_rule_program_refuses_to_sample_without_the_world_streams() -> None:
    targets = {"g": VTCWriteTarget(VariableScope.GLOBAL, "scalar", (), bounds=None, expression=None)}
    program = compile_vtc_transition_rules([_rule("r", "g", "uniform(0.0, 1.0)")], targets)
    with pytest.raises(RuntimeError, match="Engine defect: VTC transition rules ran without the instant's draws"):
        VTCTransitionRuleProgram(program.rules, program.symbols).apply(
            literals=program.bind_literals(torch.device("cpu")),
            variable_bounds={},
            day_length=None,
            vfs_state={"g": torch.zeros(2)},
            active_mask=torch.tensor([True, True]),
            device=torch.device("cpu"),
            interactions=None,
            draws=None,
        )
    with pytest.raises(RuntimeError, match="draws for 3 worlds, not 2"):
        VTCTransitionRuleProgram(program.rules, program.symbols).apply(
            literals=program.bind_literals(torch.device("cpu")),
            variable_bounds={},
            day_length=None,
            vfs_state={"g": torch.zeros(2)},
            active_mask=torch.tensor([True, True]),
            device=torch.device("cpu"),
            interactions=None,
            draws=VFSRandomness(
                context=VFSWorldContext(training_seed=0, world_ids=("rule-west", "rule-center", "rule-east"), world_episode_seqs=(0, 0, 0))
            ).instant(tick=0, device=torch.device("cpu")),
        )
