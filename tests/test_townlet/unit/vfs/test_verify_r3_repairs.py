"""Repairs for the adversarial verification of 636192e0 (R3 verifier, V1-V7).

VFS draws are counter-based (`townlet.vfs.random_draws`): every value is a pure function of
(training seed, exact world ID, world episode sequence, tick, site, ordinal, element).
Each case compiles a scratch pack and steps it through current world authority gates.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import append_rules, mutate_arena_yaml
from tests.test_townlet.helpers.group_declarations import agent_members, append_members
from tests.test_townlet.helpers.manual_episode import start_manual_episode
from tests.test_townlet.regressions.fixtures.episode_lanes import build_authored_parent, step_named_actions
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.determinism import seed_all
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

REPO = Path(__file__).resolve().parents[4]
WITNESS = REPO / "configs" / "static_epistemic_access"
LEVEL = "L0_simple"
MINMAX = {"kind": "minmax", "min": 0.0, "max": 3.0, "clip": True}


def _environment(universe, num_agents: int, seed: int):
    ids = tuple(f"repair-world-{index}" for index in range(num_agents))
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


def _seeded_parent(pack, num_agents, seed):
    path = pack / "levels" / LEVEL / "run.yaml"
    data = yaml.safe_load(path.read_text())
    data["run"]["identity"]["seed"] = seed
    data["run"]["identity"]["worlds"] = num_agents
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return build_authored_parent(pack, tuple(f"repair-world-{i}" for i in range(num_agents)), level_name=LEVEL)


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


def _write(variable_id: str, expression: str, *, condition: str | None = None) -> dict:
    return {
        "variable_id": variable_id,
        "expression": expression,
        "composition": "overwrite",
        "condition": condition,
        "clamp": None,
        "phase": None,
        "priority": None,
        "telemetry_label": None,
    }


def _rule(rule_id: str, writes: list[dict], *, condition: str | None = None) -> dict:
    return {"id": rule_id, "priority": None, "phase": "after_effects", "condition": condition, "writes": writes}


def _pack(tmp_path: Path, declarations: list[dict], *, rules: list[dict] | None = None, name: str = "pack") -> Path:
    pack = tmp_path / name
    shutil.copytree(WITNESS, pack, ignore=shutil.ignore_patterns(".compiled"))
    append_members(pack, declarations)
    if rules is not None:
        append_rules(pack, rules)
    return pack


def _compile(pack: Path):
    return UniverseCompiler().compile(pack, use_cache=False)


def _refusal(pack: Path) -> str:
    with pytest.raises(CompilationError) as caught:
        _compile(pack)
    return str(caught.value)


def _env(universe, num_agents: int, seed: int = 7):
    seed_all(seed)
    env = _environment(universe, num_agents, seed)
    _, execute = start_manual_episode(env, training_seed=seed)
    return env, execute


def _wait(env) -> int:
    return next(index for index, action in enumerate(env.action_space.actions) if action.name == "WAIT")


def _reg(env, var_id: str) -> torch.Tensor:
    return env.vfs_registry.get(var_id, reader="engine").clone()


def _trajectory(universe, variables: tuple[str, ...], *, num_agents: int, steps: int, seed: int = 7) -> list[dict[str, torch.Tensor]]:
    env, execute = _env(universe, num_agents, seed)
    wait = _wait(env)
    trace = [{name: _reg(env, name) for name in variables}]
    for _ in range(steps):
        execute(torch.full((num_agents,), wait, dtype=torch.long))
        trace.append({name: _reg(env, name) for name in variables})
    return trace


# --- V1: a draw fills its context's full joined shape, every element its own world's -----

AFFORDANCE_DECLS = [_decl("aff_v", scope="affordance"), _decl("aff_w", scope="affordance", initial_value=1.0)]


@pytest.mark.parametrize(
    "expression",
    ["uniform() * aff_w", "uniform(0.0, aff_w)", "where(aff_w > 0.5, uniform(), 0.0)", "normal_dist(0.0, aff_w)", "uniform()"],
)
def test_v1_an_affordance_rule_draw_is_one_value_per_world_affordance_row(tmp_path: Path, expression: str) -> None:
    universe = _compile(_pack(tmp_path, AFFORDANCE_DECLS, rules=[_rule("roll", [_write("aff_v", expression)])]))
    by_n: dict[int, torch.Tensor] = {}
    for num_agents in (1, 3, 4, 7):
        env, execute = _env(universe, num_agents)
        execute(torch.full((num_agents,), _wait(env), dtype=torch.long))
        value = _reg(env, "aff_v")
        affordances = value.shape[1]
        assert value.shape == (num_agents, affordances)
        # Every element of a world's row is its own draw, and no two worlds share a row.
        assert all(len(set(value[world].tolist())) == affordances for world in range(num_agents))
        assert len({tuple(value[world].tolist()) for world in range(num_agents)}) == num_agents
        by_n[num_agents] = value
    for num_agents in (3, 4, 7):  # N-independence: world w's row is the same whatever the batch size
        assert torch.equal(by_n[num_agents][:1], by_n[1])
        assert torch.equal(by_n[num_agents][:3], by_n[7][:3])


def test_v1_a_rule_condition_draw_on_an_affordance_target_is_per_row(tmp_path: Path) -> None:
    rules = [_rule("gate", [_write("aff_v", "1.0", condition="uniform() < aff_w * 0.5")])]
    universe = _compile(_pack(tmp_path, AFFORDANCE_DECLS, rules=rules))
    seven, step_seven = _env(universe, 7)
    step_seven(torch.full((7,), _wait(seven), dtype=torch.long))
    one, step_one = _env(universe, 1)
    step_one(torch.full((1,), _wait(one), dtype=torch.long))
    fired = _reg(seven, "aff_v")
    assert torch.equal(fired[:1], _reg(one, "aff_v"))
    assert len({tuple(fired[world].tolist()) for world in range(7)}) > 1


def test_v1_a_rule_conditions_draw_is_shared_by_all_its_writes(tmp_path: Path) -> None:
    """The rule-level condition is one draw per row for the whole rule: its writes fire together."""
    declarations = [_decl("first"), _decl("second")]
    rules = [_rule("coin", [_write("first", "1.0"), _write("second", "1.0")], condition="uniform() < 0.5")]
    universe = _compile(_pack(tmp_path, declarations, rules=rules))
    env, execute = _env(universe, 64)
    execute(torch.full((64,), _wait(env), dtype=torch.long))
    first, second = _reg(env, "first"), _reg(env, "second")
    assert torch.equal(first, second)
    assert 0 < int(first.sum()) < 64


# --- V2: a draw is never a compile-time constant ------------------------------------------


def test_v2_compiling_a_draw_into_a_reference_write_consumes_no_global_randomness(tmp_path: Path) -> None:
    declarations = [_decl("aref", type_="agent_ref", initial_value=None)]
    rules = [_rule("pick", [_write("aref", "where(uniform() < 0.5, -1, 0)")])]
    pack = _pack(tmp_path, declarations, rules=rules)
    outcomes = set()
    for seed in range(12):
        torch.manual_seed(seed)
        before = torch.get_rng_state()
        message = _refusal(pack)
        assert torch.equal(before, torch.get_rng_state()), "the compile drew from torch's global generator"
        outcomes.add("not provably an entity of the writing world" in message)
    assert outcomes == {True}, "admission must not depend on the global seed"


def test_v2_the_constant_folder_refuses_a_draw() -> None:
    from townlet.world.expression import ExpressionParser
    from townlet.world.expression.proofs import is_constant

    parser = ExpressionParser()
    assert is_constant(parser.parse("max(-1, 0) - 1"))
    assert not is_constant(parser.parse("where(uniform() < 0.5, -1, 0)"))
    assert not is_constant(parser.parse("normal_dist()"))


def test_v2_a_draw_into_a_vector_target_is_not_a_constant(tmp_path: Path) -> None:
    declarations = [_decl("vec", type_="vec2f", initial_value=[0.0, 0.0])]
    message = _refusal(_pack(tmp_path, declarations, rules=[_rule("spread", [_write("vec", "uniform()")])]))
    assert "it draws a random value per row" in message


# --- V3: draws are keyed on stable sites, not on evaluation order -------------------------

V3_DECLS = [
    _decl("a_one", expression="normal_dist(0.0, 1.0)"),
    _decl("g_rand", scope="global", expression="uniform(0.0, 1.0)"),
    _decl("a_two", expression="uniform(0.0, 1.0) + normal_dist(0.0, 1.0)"),
    _decl("a_target"),
    _decl("g_target", scope="global"),
]
V3_RULES = [_rule("roll_a", [_write("a_target", "uniform()")]), _rule("roll_g", [_write("g_target", "normal_dist()")])]
V3_VARS = ("a_one", "g_rand", "a_two", "a_target", "g_target")


def _same(left: list[dict[str, torch.Tensor]], right: list[dict[str, torch.Tensor]], names: tuple[str, ...] = V3_VARS) -> bool:
    return all(torch.equal(a[name], b[name]) for a, b in zip(left, right, strict=True) for name in names)


def test_v3_moving_or_reordering_declarations_rerolls_nothing(tmp_path: Path) -> None:
    base = _trajectory(_compile(_pack(tmp_path, V3_DECLS, rules=V3_RULES, name="base")), V3_VARS, num_agents=3, steps=6)

    moved_pack = _pack(tmp_path, V3_DECLS, rules=V3_RULES, name="moved")
    path = moved_pack / "groups.yaml"
    data = yaml.safe_load(path.read_text())
    members = agent_members(data)
    a_two = next(member for member in members if member["id"] == "a_two")
    members.remove(a_two)
    members.insert(0, a_two)
    agent = next(row for row in data["groups"]["groups"] if row["kind"] == "agent")
    data["groups"]["groups"].remove(agent)
    data["groups"]["fragment_order"] = {"groups": 20}
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    (moved_pack / "aaa").mkdir()
    early = {"groups": {"version": "1.0", "traits": {}, "member_traits": {}, "groups": [agent]}}
    early["groups"]["fragment_order"] = {"groups": 10}
    (moved_pack / "aaa" / "early.yaml").write_text(yaml.safe_dump(early, sort_keys=False))
    assert _same(base, _trajectory(_compile(moved_pack), V3_VARS, num_agents=3, steps=6))

    reversed_pack = _pack(tmp_path, list(reversed(V3_DECLS)), rules=list(reversed(V3_RULES)), name="reversed")
    assert _same(base, _trajectory(_compile(reversed_pack), V3_VARS, num_agents=3, steps=6))


@pytest.mark.parametrize(
    ("extra_declarations", "extra_rules"),
    [
        ([_decl("unrelated_a", expression="uniform(0.0, 1.0)")], []),
        ([_decl("unrelated_g", scope="global", expression="normal_dist()")], []),
        ([_decl("unrelated_t")], [_rule("unrelated_rule", [_write("unrelated_t", "uniform()")])]),
    ],
)
def test_v3_an_unrelated_random_mechanic_rerolls_nothing_else(tmp_path: Path, extra_declarations: list, extra_rules: list) -> None:
    base = _trajectory(_compile(_pack(tmp_path, V3_DECLS, rules=V3_RULES, name="base")), V3_VARS, num_agents=3, steps=6)
    extended = _pack(tmp_path, extra_declarations + V3_DECLS, rules=extra_rules + V3_RULES, name="extended")
    assert _same(base, _trajectory(_compile(extended), V3_VARS, num_agents=3, steps=6))


def test_v3_same_seed_is_bitwise_identical_and_another_seed_differs(tmp_path: Path) -> None:
    universe = _compile(_pack(tmp_path, V3_DECLS, rules=V3_RULES))
    first = _trajectory(universe, V3_VARS, num_agents=4, steps=8, seed=7)
    assert _same(first, _trajectory(universe, V3_VARS, num_agents=4, steps=8, seed=7))
    assert not _same(first, _trajectory(universe, V3_VARS, num_agents=4, steps=8, seed=8))


@pytest.mark.parametrize("num_agents", [2, 4, 7])
def test_v3_world0_differential(tmp_path: Path, num_agents: int) -> None:
    """World 0 acts differently (ADVANCE, then dies by its action stream); worlds 1..N-1 are untouched."""
    end_lane = _rule("end_after_advances", [_write("energy", "-2.0")], condition="public_state >= 3.0")
    universe = _compile(_pack(tmp_path, V3_DECLS, rules=[*V3_RULES, end_lane]))

    def run(perturb: bool) -> list[dict[str, Any]]:
        env, execute = _env(universe, num_agents)
        wait, advance = _wait(env), env.action_ids["ADVANCE"]
        trace = []
        for tick in range(24):
            actions = torch.full((num_agents,), wait, dtype=torch.long)
            if perturb and not env.dones[0] and tick % 2 == 0:
                actions[0] = advance
            result = execute(actions)
            obs, rewards, dones = result.observations, result.rewards, result.dones
            trace.append(
                {
                    "obs": obs[1:].clone(),
                    "rewards": rewards[1:].clone(),
                    "dones": dones[1:].clone(),
                    "meters": env.vfs_registry.agent_state()[1:].clone(),
                    **{name: _reg(env, name)[1:] for name in env.vfs_registry.variables if _reg(env, name).dim() >= 1},
                }
            )
        assert bool(env.dones[0]) == perturb and not env.dones[1:].any()
        return trace

    quiet, perturbed = run(False), run(True)
    for left, right in zip(quiet, perturbed, strict=True):
        for key in left:
            assert torch.equal(left[key], right[key]), key


def test_v3_resume_from_a_checkpoint_reproduces_the_draws(tmp_path: Path) -> None:
    """Restore a completed native checkpoint and compare the next reset and five ticks."""
    pack = _pack(tmp_path, V3_DECLS, rules=V3_RULES)
    seed_all(11)
    source = _seeded_parent(pack, 3, 11)
    for batch in range(3):
        source.enter(batch)
        for _ in range(3):
            step_named_actions(source, ("WAIT",) * 3)
        source.complete()
    checkpoint = source.completed_transport()
    assert checkpoint["native_boundary"]["world_state"]["vfs_random_context"]["world_episode_seqs"] == [3, 3, 3]

    def trace(parent):
        parent.enter(batch=3)
        readings = [{name: _reg(parent.env, name) for name in V3_VARS}]
        for _ in range(5):
            step_named_actions(parent, ("WAIT",) * 3)
            readings.append({name: _reg(parent.env, name) for name in V3_VARS})
        return readings

    expected = trace(source)
    seed_all(999)
    receiver = build_authored_parent(pack, source.env.world_ids, level_name=LEVEL)
    receiver.restore_completed(checkpoint)
    assert _same(expected, trace(receiver))


def test_v3_the_runner_checkpoint_carries_the_draw_state() -> None:
    from townlet.training.checkpoint_utils import DEMO_CHECKPOINT_KEYS

    assert {"vfs_random_state", "native_boundary"} <= DEMO_CHECKPOINT_KEYS


def test_v7_the_seed_is_captured_at_construction(tmp_path: Path) -> None:
    """Another environment's seed_all after construction never shifts this environment's draws."""
    pack = _pack(tmp_path, V3_DECLS, rules=V3_RULES)
    other_pack = _pack(tmp_path, V3_DECLS, rules=V3_RULES, name="other")

    def run(interleave):
        seed_all(1)
        source = _seeded_parent(pack, 2, 1)
        source.enter()
        step_named_actions(source, ("WAIT", "WAIT"))
        source.complete()
        if interleave:
            seed_all(2)
            other = _seeded_parent(other_pack, 2, 2)
            other.enter()
        source.enter(batch=1)
        return _reg(source.env, "g_rand")

    assert torch.equal(run(False), run(True))


def test_draw_kernel_matches_the_reference_specification() -> None:
    from townlet.vfs.random_draws import VFSRandomness, VFSWorldContext, reference_uniform

    ids = ("kernel-west", "kernel-center", "kernel-east")
    randomness = VFSRandomness(context=VFSWorldContext(training_seed=2**63 + 12345, world_ids=ids, world_episode_seqs=(2, 2, 2)))
    stream = randomness.instant(tick=9, device=torch.device("cpu")).stream("var:x", (3, 5))
    stream.uniform("uniform", torch.zeros(()))
    second = stream.uniform("uniform", torch.zeros(()))
    expected = [
        [
            reference_uniform(
                training_seed=2**63 + 12345,
                world_id=world_id,
                world_episode_seq=2,
                tick=9,
                site="var:x",
                ordinal=1,
                element=element,
            )
            for element in range(5)
        ]
        for world_id in ids
    ]
    assert torch.equal(second, torch.tensor(expected, dtype=torch.float32))
    normal_context = VFSWorldContext(
        training_seed=2**63 + 12345,
        world_ids=tuple(f"normal-world-{index}" for index in range(8192)),
        world_episode_seqs=(2,) * 8192,
    )
    normal = (
        VFSRandomness(context=normal_context)
        .instant(tick=0, device=torch.device("cpu"))
        .stream("var:n", (8192,))
        .normal("n", torch.zeros(()))
    )
    assert abs(float(normal.mean())) < 0.05 and abs(float(normal.std()) - 1.0) < 0.05


# --- V4: a static initialised by initial_value_mode is read at its runtime value ---------


def test_v4_an_expression_over_a_mode_initialised_tensor_compiles_resets_and_steps(tmp_path: Path) -> None:
    tensor = _decl("t1", type_="tensor1d", shape=[3], initial_value_mode="ones")
    del tensor["initial_value"]
    declarations = [tensor, _decl("first_element", expression="gather(t1, 0) + energy * 0.0")]
    env, execute = _env(_compile(_pack(tmp_path, declarations)), 2)
    assert _reg(env, "first_element").tolist() == [1.0, 1.0]
    execute(torch.full((2,), _wait(env), dtype=torch.long))
    assert _reg(env, "first_element").tolist() == [1.0, 1.0]


# --- V5: vector equality is refused where one bool per row is declared --------------------


@pytest.mark.parametrize("operator", ["==", "!="])
def test_v5_vector_equality_refuses_at_compile(tmp_path: Path, operator: str) -> None:
    declarations = [_decl("vecv", type_="vec2f", initial_value=[0.0, 1.0]), _decl("same", type_="bool", expression=f"vecv {operator} vecv")]
    pack = _pack(tmp_path, declarations)
    message = _refusal(pack)
    assert "'vec2f' has elements" in message
    assert _located(pack, message, "VFS-PROFILE-COMPILE").startswith("expression:")


def test_v5_element_equality_compiles_and_steps(tmp_path: Path) -> None:
    declarations = [
        _decl("vecv", type_="vec2f", initial_value=[0.0, 1.0]),
        _decl("same", type_="bool", expression="gather(vecv, 1) == 1.0"),
    ]
    env, execute = _env(_compile(_pack(tmp_path, declarations)), 2)
    execute(torch.full((2,), _wait(env), dtype=torch.long))
    assert _reg(env, "same").tolist() == [True, True]


# --- V6: a position function names a deployed affordance, refused at compile otherwise -----


def _located(pack: Path, message: str, code: str) -> str:
    import re

    match = re.search(rf"\[{re.escape(code)}\] (\S+):(\d+)", message)
    assert match is not None, message
    path, line = Path(match.group(1)), int(match.group(2))
    assert path.is_relative_to(pack)
    return path.read_text().splitlines()[line - 1].strip()


def test_v6_an_unknown_affordance_name_refuses_at_the_expression(tmp_path: Path) -> None:
    pack = _pack(tmp_path, [_decl("to_nope", expression='distance_to_affordance("NOPE")')])
    message = _refusal(pack)
    assert "no affordance is named 'NOPE'" in message
    assert _located(pack, message, "EXPRESSION-AFFORDANCE-UNKNOWN").startswith("expression:")


def _without_cook(pack: Path) -> Path:
    training = pack / f"levels/{LEVEL}/level.yaml"
    training.write_text(training.read_text().replace("    - COOK\n", ""))
    mutate_arena_yaml(training.parent, lambda arena: arena["placement"]["affordances"].pop("COOK"))
    return pack


def test_v6_a_distance_to_an_undeployed_affordance_refuses_naming_the_level(tmp_path: Path) -> None:
    pack = _without_cook(_pack(tmp_path, [_decl("to_cook", expression='distance_to_affordance("COOK")')]))
    message = _refusal(pack)
    assert f"level '{LEVEL}' does not deploy 'COOK'" in message


def test_v6_in_range_of_an_undeployed_affordance_compiles_and_reads_false(tmp_path: Path) -> None:
    pack = _without_cook(_pack(tmp_path, [_decl("near_cook", type_="bool", initial_value=True, expression='in_range("COOK", 1.0)')]))
    env, execute = _env(_compile(pack), 2)
    execute(torch.full((2,), _wait(env), dtype=torch.long))
    assert _reg(env, "near_cook").tolist() == [False, False]


def test_v6_a_deployed_affordance_compiles_exposed_and_reads_a_finite_distance(tmp_path: Path) -> None:
    declaration = _decl(
        "to_cook",
        expression='distance_to_affordance("COOK")',
        semantic_type="custom",
        exposed_to=["agent"],
        normalization={"kind": "minmax", "min": 0.0, "max": 16.0, "clip": True},
    )
    env, execute = _env(_compile(_pack(tmp_path, [declaration])), 2)
    execute(torch.full((2,), _wait(env), dtype=torch.long))
    assert bool(torch.isfinite(_reg(env, "to_cook")).all())


# --- P3: declared widths and literal indices are static facts ------------------------------


@pytest.mark.parametrize(
    ("declarations", "expression", "code"),
    [
        (
            [_decl("v2", type_="vec2f", initial_value=[0.0, 0.0]), _decl("v3", type_="vec3f", initial_value=[0.0, 0.0, 0.0])],
            "distance(v2, v3)",
            "EXPRESSION-VECTOR-WIDTH",
        ),
        (
            [_decl("vn", type_="vecNf", dims=4, initial_value=[0.0] * 4), _decl("v2", type_="vec2f", initial_value=[0.0, 0.0])],
            "manhattan_distance(vn, v2)",
            "EXPRESSION-VECTOR-WIDTH",
        ),
        ([_decl("v2", type_="vec2f", initial_value=[0.0, 0.0])], "gather(v2, 5) + energy", "EXPRESSION-INDEX-RANGE"),
        ([_decl("v2", type_="vec2f", initial_value=[0.0, 0.0])], "gather(v2, -1) + energy", "EXPRESSION-INDEX-RANGE"),
    ],
)
def test_p3_static_width_and_index_errors_refuse_at_compile(tmp_path: Path, declarations: list, expression: str, code: str) -> None:
    pack = _pack(tmp_path, [*declarations, _decl("probe", expression=expression)])
    message = _refusal(pack)
    assert _located(pack, message, code).startswith("expression:")


def test_p3_matching_widths_and_in_range_indices_compile_and_step(tmp_path: Path) -> None:
    declarations = [
        _decl("v2", type_="vec2f", initial_value=[3.0, 4.0]),
        _decl("w2", type_="vec2f", initial_value=[0.0, 0.0]),
        _decl("probe", expression="distance(v2, w2) + gather(v2, 1) + energy * 0.0"),
    ]
    env, execute = _env(_compile(_pack(tmp_path, declarations)), 2)
    execute(torch.full((2,), _wait(env), dtype=torch.long))
    assert _reg(env, "probe").tolist() == pytest.approx([9.0, 9.0])


@pytest.mark.parametrize(
    ("expression", "code"),
    [
        ("gather(one_hot(0, 3), 3)", "EXPRESSION-INDEX-RANGE"),
        ("gather(one_hot(-1, 3), 0)", "EXPRESSION-INDEX-RANGE"),
        ("gather(normalize(scatter(vn, 2, 1.0)), 4)", "EXPRESSION-INDEX-RANGE"),
        ("gather(scatter(one_hot(0, 3), -1, 0.0), 0)", "EXPRESSION-INDEX-RANGE"),
        ('gather(direction_to_affordance("COOK"), 2)', "EXPRESSION-INDEX-RANGE"),
        ("distance(normalize(vn), one_hot(0, 3))", "EXPRESSION-VECTOR-WIDTH"),
        ('manhattan_distance(one_hot(0, 4), direction_to_affordance("COOK"))', "EXPRESSION-VECTOR-WIDTH"),
        ("if within_radius(scatter(vn, 0, 2), one_hot(0, 3), 2.0) then 1 else 0", "EXPRESSION-VECTOR-WIDTH"),
        ("nearest(normalize(one_hot(0, 3)), candidates)", "EXPRESSION-VECTOR-WIDTH"),
        ("gather(if true then one_hot(0, 2) else one_hot(1, 2), 2)", "EXPRESSION-INDEX-RANGE"),
        ("gather(where(true, one_hot(0, 2), one_hot(1, 2)), 2)", "EXPRESSION-INDEX-RANGE"),
        ("gather(masked_set(vn, one_hot(1, 4), true), 4)", "EXPRESSION-INDEX-RANGE"),
        ("gather(if true then vn else one_hot(1, 3), 0)", "EXPRESSION-VECTOR-WIDTH"),
        ("gather(where(false, one_hot(1, 3), vn), 0)", "EXPRESSION-VECTOR-WIDTH"),
        ("gather(masked_set(vn, one_hot(1, 3), true), 0)", "EXPRESSION-VECTOR-WIDTH"),
    ],
)
def test_call_width_refusal_points_at_the_expression(tmp_path: Path, expression: str, code: str) -> None:
    declarations = [
        _decl("vn", type_="vecNf", dims=4, initial_value=[0.0] * 4),
        _decl("candidates", type_="tensor2d", shape=[2, 4], initial_value=[[0.0] * 4] * 2),
        _decl("probe", expression=f"({expression}) + energy"),
    ]
    pack = _pack(tmp_path, declarations)
    message = _refusal(pack)
    assert _located(pack, message, code).startswith("expression:")
    assert expression in message


def test_call_width_proof_is_rebuilt_from_the_cached_pack(tmp_path: Path) -> None:
    expression = 'gather(normalize(scatter(one_hot(1, 2), 0, 0.0)), 1) + gather(direction_to_affordance("COOK"), 1) * 0.0'
    payload = _compile(_pack(tmp_path, [_decl("probe", expression=expression)])).to_dict()
    restored = CompiledUniverse.from_dict(payload)
    env, execute = _env(restored, 2)
    execute(torch.full((2,), _wait(env), dtype=torch.long))
    assert _reg(env, "probe").tolist() == [1.0, 1.0]
    probe = next(d for d in agent_members(payload) if d["id"] == "probe")
    probe["expression"] = 'gather(direction_to_affordance("COOK"), 2)'
    with pytest.raises(ValueError, match="EXPRESSION-INDEX-RANGE"):
        CompiledUniverse.from_dict(payload)


def test_standalone_profile_checks_the_width_of_a_declared_vector_through_scatter() -> None:
    from townlet.config.variables_config import VariableDeclaration
    from townlet.vfs.profiles import VariableExpressionError, VFSProfileCompiler

    declarations = [
        _decl("vn", type_="vecNi", dims=4, initial_value=[0] * 4),
        _decl("probe", expression="gather(normalize(scatter(vn, 2, 1)), 4)"),
    ]
    profile = [VariableDeclaration.model_validate(d) for d in declarations]
    with pytest.raises(VariableExpressionError, match="width 4"):
        VFSProfileCompiler().compile_profile(profile, cross_scope=())
