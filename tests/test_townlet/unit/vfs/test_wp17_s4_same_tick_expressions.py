"""Expression variables are same-tick inputs to writes.

A designer names a derived quantity (`rich: cash > 0.5`) and gates a write on it
(`condition: rich`). Before this change the write read the value the last profile
evaluation stored: one tick behind when an earlier phase of the same tick moved the
input, and for a `tick`-lifetime variable always its declared literal, because tick
state resets before the action phases and profiles evaluate only at the end of a step.

Now the compiler substitutes each expression variable's expression (recursively) into
the write and rule ASTs that read it, so a write reads the expression evaluated on the
state the write sees. An expression calling a function that needs evaluation-time
context (a history operator, the engine step, positions) is not inlined: a write reads
its stored value, and a `tick`-lifetime one refuses at compile.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import append_rules
from tests.test_townlet.helpers.group_declarations import append_members
from tests.test_townlet.helpers.manual_episode import start_named_action_episode, start_vector_action_episode, walk_to_affordances
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError
from townlet.vfs import schema_hashes
from townlet.vfs.profiles import CompiledGlobalProfile, CompiledVariable
from townlet.vfs.schema import VariableDef, WriteSpec
from townlet.vfs.vtc import (
    VTCTransitionRuleProgram,
    VTCWriteRefusalError,
    compile_vtc_action_writes,
    compile_vtc_transition_rules,
    vtc_write_targets,
)
from townlet.world.expression import BinaryOp, Evaluator, ExpressionParser, OperatorType, read_paths
from townlet.world.expression.domain import ExpressionDomainError, Typed

WITNESS = Path(__file__).resolve().parents[4] / "configs" / "static_epistemic_access"
LEVEL = "L0_simple"
EARLY_PHASE = "after_interactions"
LATE_PHASE = "after_completions"
RULE_PHASE = "after_effects"


def _yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def _dump(path: Path, payload: dict) -> None:
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def _decl(var_id: str, *, scope: str = "agent", type: str = "scalar", lifetime: str = "episode", **extra: object) -> dict:
    declaration: dict[str, object] = {
        "id": var_id,
        "scope": scope,
        "type": type,
        "lifetime": lifetime,
        "expression": None,
        "readable_by": ["engine", "agent"],
        "writable_by": ["engine"],
        "exposed_to": [],
        "bounds": None,
        "initial_value": False if type == "bool" else 0.0,
    }
    declaration.update(extra)
    return declaration


def _write(variable_id: str, expression: str, *, phase: str = LATE_PHASE, condition: str | None = None) -> dict:
    return {
        "variable_id": variable_id,
        "expression": expression,
        "condition": condition,
        "composition": "additive_delta",
        "phase": phase,
        "priority": 0,
        "clamp": None,
        "telemetry_label": f"w_{variable_id}",
    }


def _record(variable_id: str, expression: str, *, phase: str = RULE_PHASE, condition: str | None = None) -> dict:
    write = _write(variable_id, expression)
    write.update(composition="overwrite", phase=None, priority=None, telemetry_label=None)
    return {"id": f"record_{variable_id}", "priority": None, "phase": phase, "condition": condition, "writes": [write]}


def _pack(tmp_path: Path, *, declarations: list[dict], writes: list[dict], rules: list[dict] | None = None, name: str = "pack") -> Path:
    """The witness pack with extra variables, ADVANCE's writes replaced, and optional transition rules."""
    pack = tmp_path / name
    shutil.copytree(WITNESS, pack, ignore=shutil.ignore_patterns(".compiled"))
    append_members(pack, declarations)
    actions = _yaml(pack / "actions.yaml")
    advance = next(action for action in actions["actions"]["custom_actions"] if action["name"] == "ADVANCE")
    advance["writes"] = writes
    _dump(pack / "actions.yaml", actions)
    if rules is not None:
        append_rules(pack, rules)
    return pack


def _compile(pack: Path) -> CompiledUniverse:
    return UniverseCompiler().compile(pack, use_cache=False)


def _compilations(pack: Path) -> tuple[CompiledUniverse, CompiledUniverse, CompiledUniverse]:
    compiler = UniverseCompiler()
    fresh = compiler.compile(pack)
    # Use the cache reader directly so a failed load cannot silently become a fresh compilation.
    cache = compiler.cache_artifact_path(pack, fresh.metadata.provenance_id)
    return fresh, CompiledUniverse.load_from_cache(cache), CompiledUniverse.from_dict(fresh.to_dict())


def _episode(universe: CompiledUniverse, num_agents: int = 1):
    worlds = tuple(f"expression-world-{i}" for i in range(num_agents))
    return start_named_action_episode(universe, level=LEVEL, worlds=worlds)


def _read(env: VectorizedHamletEnv, name: str) -> list:
    return env.vfs_registry.get(name, reader="engine").tolist()


def _cash_pack(tmp_path: Path, *, rich: str = "cash > 0.5", rules: list[dict] | None = None, name: str = "pack") -> Path:
    """`cash` rises in an early action phase; later writes are gated on expressions over it.

    At reset `cash` is 0, so every stored expression is false: a write that read the
    stored value would miss on the first tick. Only a write that reads the expression
    evaluated on the state it sees (cash = 1 after the early phase) hits.
    """
    return _pack(
        tmp_path,
        name=name,
        declarations=[
            _decl("cash"),
            _decl("rich_t", type="bool", lifetime="tick", expression=rich),
            _decl("rich_e", type="bool", lifetime="episode", expression=rich),
            _decl("cash_x2", lifetime="tick", expression="cash * 2.0"),
            _decl("very_rich", type="bool", expression="cash_x2 > 1.5"),
            _decl("hits_t"),
            _decl("hits_e"),
            _decl("hits_nested"),
            _decl("rule_hits"),
        ],
        writes=[
            _write("cash", "1.0", phase=EARLY_PHASE),
            _write("hits_t", "1.0", condition="rich_t"),
            _write("hits_e", "1.0", condition="rich_e"),
            _write("hits_nested", "1.0", condition="very_rich"),
        ],
        rules=rules,
    )


def test_r11a_bar_money_condition_sees_rich_on_the_same_tick_for_both_lifetimes(tmp_path: Path) -> None:
    """`rich: money > 0.1`, money 0.5 throughout; the tick-lifetime write used to never hit."""
    pack = _pack(
        tmp_path,
        declarations=[
            _decl("rich", type="bool", lifetime="tick", expression="money > 0.1"),
            _decl("rich_ep", type="bool", lifetime="episode", expression="money > 0.1"),
            _decl("hits_tick_lifetime"),
            _decl("hits_episode_lifetime"),
        ],
        writes=[
            _write("hits_tick_lifetime", "1.0", condition="rich"),
            _write("hits_episode_lifetime", "1.0", condition="rich_ep"),
        ],
    )
    env, step = _episode(_compile(pack))
    for tick in range(1, 4):
        step("ADVANCE")
        assert _read(env, "hits_tick_lifetime") == [float(tick)]
        assert _read(env, "hits_episode_lifetime") == [float(tick)]


def test_condition_reads_the_expression_on_the_state_the_write_sees(tmp_path: Path) -> None:
    """An earlier action phase moves the input; a later write gated on the expression sees it that tick."""
    env, step = _episode(_compile(_cash_pack(tmp_path)))
    assert _read(env, "rich_e") == [False]  # what a stored read would see on tick 1
    step("ADVANCE")
    assert _read(env, "cash") == [1.0]
    assert _read(env, "hits_t") == [1.0]
    assert _read(env, "hits_e") == [1.0]


def _restock_pack(tmp_path: Path, restock_phase: str) -> Path:
    return _pack(
        tmp_path,
        declarations=[
            _decl("stock", initial_value=2.0, bounds=[0.0, 10.0]),
            _decl("portion", expression="fraction(stock)"),
            _decl("enough", type="bool", expression="portion >= 0.5"),
            _decl("direct"),
            _decl("named"),
            _decl("direct_choice"),
            _decl("nested_choice"),
        ],
        writes=[],
        rules=[
            _record("stock", "8.0", phase=restock_phase),
            _record("direct", "fraction(stock)"),
            _record("named", "portion"),
            _record("direct_choice", "1.0", condition="fraction(stock) >= 0.5"),
            _record("nested_choice", "1.0", condition="enough"),
        ],
    )


@pytest.mark.parametrize(("restock_phase", "first_fraction", "first_choice"), [(EARLY_PHASE, 0.8, 1.0), (RULE_PHASE, 0.2, 0.0)])
def test_named_fraction_reads_the_current_snapshot(tmp_path: Path, restock_phase: str, first_fraction: float, first_choice: float) -> None:
    pack = _restock_pack(tmp_path, restock_phase)
    for universe in _compilations(pack):
        env, step = _episode(universe)
        for fraction, choice in [(first_fraction, first_choice), (0.8, 1.0)]:
            step("WAIT")
            assert _read(env, "direct_choice") == [choice]
            assert _read(env, "nested_choice") == [choice]
            assert _read(env, "direct") == pytest.approx([fraction])
            assert _read(env, "named") == pytest.approx([fraction])


def test_incompatible_expression_timing_cannot_reuse_a_stored_vfs_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pack = _restock_pack(tmp_path, EARLY_PHASE)
    with monkeypatch.context() as patch:
        patch.setattr(schema_hashes, "EXPRESSION_SEMANTICS_VERSION", "old-timing")
        stale = _compile(pack)
        payload = stale.to_dict()
    assert _compile(pack).get_level(LEVEL).vfs_hash != stale.get_level(LEVEL).vfs_hash
    with pytest.raises(ValueError, match="vfs_hash"):
        CompiledUniverse.from_dict(payload)


def test_a_tick_fraction_in_an_action_guard_and_value_reads_the_prior_phase(tmp_path: Path) -> None:
    pack = _pack(
        tmp_path,
        declarations=[
            _decl("stock", initial_value=2.0, bounds=[0.0, 10.0]),
            _decl("portion", lifetime="tick", expression="fraction(stock)"),
            _decl("seen"),
        ],
        writes=[_write("stock", "6.0", phase=EARLY_PHASE), _write("seen", "portion", condition="portion >= 0.5")],
    )
    env, step = _episode(_compile(pack))
    step("ADVANCE")
    assert _read(env, "seen") == pytest.approx([0.8])


def test_saved_predicate_and_lag_keep_their_instant_after_restock(tmp_path: Path) -> None:
    pack = _pack(
        tmp_path,
        declarations=[
            _decl("stock", initial_value=2.0, bounds=[0.0, 10.0]),
            _decl("enough", type="bool", expression="fraction(stock) >= 0.5"),
            _decl("previous", expression="lag(stock, 1)"),
            _decl("saved", type="bool", initial_value=True),
            _decl("current", type="bool"),
            _decl("old_stock"),
        ],
        writes=[],
        rules=[
            _record("saved", "enough", phase=EARLY_PHASE),
            _record("stock", "8.0", phase=EARLY_PHASE),
            _record("current", "enough"),
            _record("old_stock", "previous"),
        ],
    )
    env, step = _episode(_compile(pack))
    step("WAIT")
    assert _read(env, "saved") == [False]
    assert _read(env, "old_stock") == [2.0]
    assert _read(env, "current") == [True]
    step("WAIT")
    assert _read(env, "saved") == [True]
    assert _read(env, "old_stock") == [2.0]


def test_unbounded_fraction_refuses_at_its_declaration_before_inlining(tmp_path: Path) -> None:
    pack = _pack(
        tmp_path,
        declarations=[_decl("stock"), _decl("portion", expression="fraction(stock)"), _decl("seen")],
        writes=[_write("seen", "portion")],
    )
    with pytest.raises(CompilationError) as error:
        _compile(pack)
    issue = next(issue for issue in error.value.issues if issue.code == "EXPRESSION-FRACTION-UNBOUNDED")
    assert "stock" in issue.message
    assert issue.location is not None and "groups.yaml:" in issue.location


def test_command_re_reads_the_fraction_after_modifying_private_stock(tmp_path: Path) -> None:
    pack = _pack(
        tmp_path,
        declarations=[
            _decl("stock", initial_value=2.0, bounds=[0.0, 10.0], readable_by=["engine"]),
            _decl("portion", expression="fraction(stock)"),
            _decl("before"),
            _decl("after"),
            _decl("after_direct"),
        ],
        writes=[],
    )
    path = pack / "actions.yaml"
    actions = _yaml(path)
    advance = next(action for action in actions["actions"]["custom_actions"] if action["name"] == "ADVANCE")
    advance["commands"] = [
        {"modify": "before", "value": "portion"},
        {"modify": "stock", "value": "8.0"},
        {"modify": "after", "value": "portion"},
        {"modify": "after_direct", "value": "fraction(stock)"},
    ]
    _dump(path, actions)
    env, step = start_vector_action_episode(_compile(pack), level=LEVEL, worlds=("restocked", "unchanged"))
    step(torch.tensor([env.action_ids["ADVANCE"], env.action_ids["WAIT"]]))
    assert _read(env, "before") == pytest.approx([0.2, 0.0])
    assert _read(env, "after") == pytest.approx([0.8, 0.0])
    assert _read(env, "after_direct") == _read(env, "after")
    assert _read(env, "stock") == [8.0, 2.0]
    with pytest.raises(PermissionError, match="stock"):
        env.vfs_registry.get("stock", reader="agent")


def test_declared_scalar_rounds_before_inlined_arithmetic(tmp_path: Path) -> None:
    pack = _pack(
        tmp_path,
        declarations=[
            _decl("counted", type="int", initial_value=16_777_217),
            _decl("rounded", expression="counted"),
            _decl("seen"),
        ],
        writes=[],
        rules=[_record("seen", "rounded - 16777216")],
    )
    env, step = _episode(_compile(pack))
    step("WAIT")
    assert _read(env, "counted") == [16_777_217]
    assert _read(env, "rounded") == [16_777_216.0]
    assert _read(env, "seen") == [0.0]


def _isolated_reader(universe: CompiledUniverse) -> Callable[[dict[str, torch.Tensor], list[bool]], torch.Tensor]:
    """Bind the one lowered rule. Profile publication and compilation do their own work."""
    rules = universe.get_level(LEVEL).transition_schedule.transition_rule_program
    target = next(rule for rule in rules.rules if rule.variable_id == "seen")
    program = VTCTransitionRuleProgram((target,), rules.symbols)
    device = torch.device("cpu")
    literals = program.bind_literals(device)

    def run(state: dict[str, torch.Tensor], active: list[bool]) -> torch.Tensor:
        return program.apply(
            vfs_state=state,
            active_mask=torch.tensor(active),
            device=device,
            draws=None,
            interactions=None,
            variable_bounds={},
            day_length=None,
            literals=literals,
        ).values["seen"]

    return run


def _doubling_pack(tmp_path: Path, depth: int) -> Path:
    chain = [_decl(f"x{i + 1}", expression=f"x{i} + x{i}") for i in range(depth)]
    return _pack(
        tmp_path,
        declarations=[_decl("x0", initial_value=1.0), *chain, _decl("seen")],
        writes=[],
        rules=[_record("seen", f"x{depth}")],
    )


@pytest.mark.parametrize(("depth", "expected"), [(4, [16.0, 32.0]), (8, [256.0, 512.0]), (9, [512.0, 1024.0])])
def test_repeated_doubling_costs_one_addition_per_named_formula(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, depth: int, expected: list[float]
) -> None:
    pack = _doubling_pack(tmp_path, depth)
    visit = Evaluator.visit_binary_op

    def count_additions(self: Evaluator, node: BinaryOp) -> Typed:
        nonlocal additions
        if node.op == OperatorType.ADD:
            additions += 1
        return visit(self, node)

    for universe in _compilations(pack):
        run = _isolated_reader(universe)
        additions = 0
        with monkeypatch.context() as patch:
            patch.setattr(Evaluator, "visit_binary_op", count_additions)
            result = run({"x0": torch.tensor([1.0, 2.0]), "seen": torch.zeros(2)}, [True, True])
        assert result.tolist() == expected
        assert additions <= depth


def _quotient_pack(tmp_path: Path, expression: str) -> Path:
    return _pack(
        tmp_path,
        declarations=[_decl("divisor", initial_value=1.0), _decl("quotient", expression="1.0 / divisor"), _decl("seen")],
        writes=[_write("divisor", "-1.0", phase=EARLY_PHASE)],
        rules=[_record("seen", expression)],
    )


@pytest.mark.parametrize(
    ("expression", "site"),
    [
        ("where(divisor > 0.0, quotient, 0.0) + quotient", "rule record_seen expression"),
        ("quotient + where(divisor > 0.0, quotient, 0.0)", "rule record_seen expression"),
        ("where(divisor > 0.0, quotient, 0.0) + where(divisor > 0.0, quotient, 0.0)", "profile quotient"),
    ],
)
@pytest.mark.parametrize("bad", [0, 1])
def test_reused_division_checks_only_each_selected_use_and_the_scheduled_profile(
    tmp_path: Path, expression: str, site: str, bad: int
) -> None:
    universe = _compile(_quotient_pack(tmp_path, expression))
    env, step = start_vector_action_episode(universe, level=LEVEL, worlds=("first", "second"))
    actions = torch.full((2,), env.action_ids["WAIT"])
    actions[bad] = env.action_ids["ADVANCE"]
    with pytest.raises(ExpressionDomainError) as error:
        step(actions)
    assert error.value.site == site
    assert error.value.worlds == (bad,)


def test_reused_invalid_rows_are_checked_only_when_active(tmp_path: Path) -> None:
    universe = _compile(_quotient_pack(tmp_path, "quotient + quotient"))
    run = _isolated_reader(universe)
    state = {"divisor": torch.tensor([0.0, 2.0]), "seen": torch.tensor([5.0, 5.0])}
    assert run(state, [False, True]).tolist() == [5.0, 1.0]
    with pytest.raises(ExpressionDomainError) as error:
        run(state, [True, False])
    assert error.value.worlds == (0,)
    assert run(state, [False, True]).tolist() == [5.0, 1.0]


def test_the_combined_rule_and_write_guard_share_the_same_calculation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rule = _record("seen", "1.0", condition="quotient > 0.0")
    rule["writes"][0]["condition"] = "quotient <= 1.0"
    pack = _pack(
        tmp_path,
        declarations=[_decl("divisor", initial_value=1.0), _decl("quotient", expression="1.0 / divisor"), _decl("seen")],
        writes=[],
        rules=[rule],
    )
    run = _isolated_reader(_compile(pack))
    visit = Evaluator.visit_binary_op
    divisions = 0

    def count_divisions(self: Evaluator, node: BinaryOp) -> Typed:
        nonlocal divisions
        if node.op == OperatorType.DIV:
            divisions += 1
        return visit(self, node)

    monkeypatch.setattr(Evaluator, "visit_binary_op", count_divisions)
    result = run({"divisor": torch.tensor([2.0, 0.5]), "seen": torch.zeros(2)}, [True, True])
    assert result.tolist() == [1.0, 0.0]
    assert divisions == 1


def test_nested_expression_variables_inline_recursively(tmp_path: Path) -> None:
    """`very_rich` reads `cash_x2` (tick lifetime) reads `cash`: the compiled condition reads only `cash`."""
    universe = _compile(_cash_pack(tmp_path))
    nested = next(w for w in universe.get_level(LEVEL).transition_schedule.action_write_program.writes if w.variable_id == "hits_nested")
    assert nested.condition == "very_rich"  # the authored text is the declaration's identity
    assert nested.condition_ast is not None
    assert read_paths(nested.condition_ast) == frozenset({"cash"})
    env, step = _episode(universe)
    step("ADVANCE")
    assert _read(env, "hits_nested") == [1.0]


def test_transition_rule_reads_an_expression_variable_on_the_same_tick(tmp_path: Path) -> None:
    """A rule after the action phases sees `rich_t` evaluated on the post-action state, not its reset literal."""
    rule = {
        "id": "reward_rich",
        "priority": None,
        "phase": RULE_PHASE,
        "condition": "rich_t",
        "writes": [
            {
                "variable_id": "rule_hits",
                "expression": "rule_hits + 1.0",
                "composition": "overwrite",
                "condition": None,
                "clamp": None,
                "phase": None,
                "priority": None,
                "telemetry_label": None,
            }
        ],
    }
    env, step = _episode(_compile(_cash_pack(tmp_path, rules=[rule])))
    step("ADVANCE")
    assert _read(env, "rule_hits") == [1.0]
    step("ADVANCE")
    assert _read(env, "rule_hits") == [2.0]


def test_inlining_survives_the_cache_round_trip(tmp_path: Path) -> None:
    """The load path rebuilds the schedule from the serialized profiles and inlines the same way."""
    universe = _compile(_cash_pack(tmp_path))
    cache = tmp_path / "universe.msgpack"
    universe.save_to_cache(cache)
    loaded = CompiledUniverse.load_from_cache(cache)
    env, step = _episode(loaded)
    step("ADVANCE")
    assert _read(env, "hits_t") == [1.0]
    assert _read(env, "hits_nested") == [1.0]


def test_changing_the_expression_moves_the_compared_hash(tmp_path: Path) -> None:
    """The write's text is unchanged, so the transition graph hash holds; the expression moves `vfs_hash`.

    The canonical write hashes its authored (pre-substitution) AST, and the expression
    enters `vfs_hash` — the hash checkpoints compare — through the expression schema
    hash. Together they cover the substituted program.
    """
    before = _compile(_cash_pack(tmp_path, rich="cash > 0.5", name="before")).get_level(LEVEL)
    after = _compile(_cash_pack(tmp_path, rich="cash > 0.7", name="after")).get_level(LEVEL)
    assert before.transition_graph_hash == after.transition_graph_hash
    assert before.vfs_hash != after.vfs_hash


def test_per_world_differential(tmp_path: Path) -> None:
    """Each world's write reads its own world's expression: agent state and a per-world global alike."""
    pack = _pack(
        tmp_path,
        declarations=[
            _decl("cash"),
            _decl("rich", type="bool", lifetime="tick", expression="cash > 0.5"),
            _decl("heat", scope="global"),
            _decl("warm", scope="global", type="bool", lifetime="tick", expression="heat > 0.5"),
            _decl("hits_rich"),
            _decl("hits_warm"),
        ],
        writes=[
            _write("cash", "1.0", phase=EARLY_PHASE),
            _write("hits_rich", "1.0", condition="rich"),
            _write("hits_warm", "1.0", condition="warm"),
        ],
    )
    path = pack / "levels" / LEVEL / "affordances.yaml"
    affordances = _yaml(path)
    for affordance in affordances["affordances"]["affordances"]:
        if affordance["name"] == "SLEEP":
            affordance["interactions"]["on_start"].append({"modify": "heat", "value": "1.0"})
        if affordance["name"] == "WORK":
            affordance["interactions"]["on_start"].append({"modify": "cash", "value": "-5.0"})
    _dump(path, affordances)
    env, step = start_vector_action_episode(_compile(pack), level=LEVEL, worlds=("warm", "poor"))
    walk_to_affordances(env, step, ("SLEEP", "WORK"))
    step(torch.full((2,), env.action_ids["INTERACT"]))
    assert _read(env, "cash") == [0.0, -5.0]
    assert _read(env, "heat") == [1.0, 0.0]
    step(torch.full((2,), env.action_ids["ADVANCE"]))
    assert _read(env, "hits_rich") == [1.0, 0.0]
    assert _read(env, "hits_warm") == [1.0, 0.0]


# --- Context-bound expressions (history operators, step, positions) are never inlined ---------------

_PARSER = ExpressionParser()


def _variable_def(var_id: str, *, var_type: str = "scalar", lifetime: str = "episode") -> VariableDef:
    return VariableDef(
        computed=False,
        bounds=None,
        id=var_id,
        scope="agent",
        type=var_type,
        lifetime=lifetime,
        readable_by=["engine"],
        writable_by=["engine"],
        default=False if var_type == "bool" else 0.0,
    )


def _compiled(var_id: str, expression: str | None, *, var_type: str = "scalar", lifetime: str = "episode") -> CompiledVariable:
    return CompiledVariable(
        bounds=None,
        name=var_id,
        type="float" if var_type == "scalar" else var_type,
        exposed_to=(),
        lifetime=lifetime,
        readable_by=("engine",),
        writable_by=("engine",),
        expression=expression,
        ast=None if expression is None else _PARSER.parse(expression),
    )


def _history_targets(lagged_lifetime: str) -> dict:
    """`lagged: lag(energy, 1)` (context-bound) and `dropping: lagged > energy` (pure, reads it)."""
    variables = [
        _variable_def("lagged", lifetime=lagged_lifetime),
        _variable_def("dropping", var_type="bool"),
        _variable_def("state"),
    ]
    profile = CompiledGlobalProfile(
        variables=[
            _compiled("state", None),
            _compiled("lagged", "lag(energy, 1)", lifetime=lagged_lifetime),
            _compiled("dropping", "lagged > energy", var_type="bool"),
        ],
        dependencies={"state": (), "lagged": (), "dropping": ("lagged",)},
    )
    return vtc_write_targets(variables, (None, profile))


class _Action:
    def __init__(self, write: WriteSpec) -> None:
        self.id = 0
        self.name = "ACT"
        self.source_affordance = None
        self.writes = (write,)


def _action_write(condition: str) -> _Action:
    return _Action(WriteSpec(**_write("state", "1.0", condition=condition)))


def test_episode_history_expression_is_read_stored_not_inlined() -> None:
    targets = _history_targets("episode")
    (direct,) = compile_vtc_action_writes([_action_write("lagged > 0.5")], targets).writes
    assert direct.condition_ast is not None
    assert read_paths(direct.condition_ast) == frozenset({"lagged"})
    # A pure expression over it inlines, and keeps the stored read of the history operand.
    (nested,) = compile_vtc_action_writes([_action_write("dropping")], targets).writes
    assert nested.condition_ast is not None
    assert read_paths(nested.condition_ast) == frozenset({"lagged", "energy"})


@pytest.mark.parametrize("condition", ["lagged > 0.5", "dropping"])
def test_tick_history_expression_read_by_a_write_refuses(condition: str) -> None:
    """Tick state resets before the action phases, so a stored read would only see the literal."""
    with pytest.raises(VTCWriteRefusalError) as excinfo:
        compile_vtc_action_writes([_action_write(condition)], _history_targets("tick"))
    (refusal,) = excinfo.value.refusals
    assert refusal.kind == "type"
    assert "tick-lifetime expression variable 'lagged'" in refusal.message
    assert "'lag'" in refusal.message


def test_tick_history_expression_read_by_a_rule_refuses() -> None:
    rule = {
        "id": "r",
        "priority": None,
        "phase": RULE_PHASE,
        "condition": "dropping",
        "writes": [
            {
                "variable_id": "state",
                "expression": "1.0",
                "phase": None,
                "priority": None,
                "telemetry_label": None,
                "clamp": None,
                "composition": "overwrite",
                "condition": None,
            }
        ],
    }
    with pytest.raises(VTCWriteRefusalError, match="tick-lifetime expression variable 'lagged'"):
        compile_vtc_transition_rules([rule], _history_targets("tick"))


def test_write_calling_a_history_operator_directly_refuses() -> None:
    """A transition write evaluates without temporal history; it names the quantity as a variable instead."""
    with pytest.raises(VTCWriteRefusalError, match="calls 'lag'"):
        compile_vtc_action_writes([_action_write("lag(energy, 1) > 0.5")], _history_targets("episode"))


def test_tick_lifetime_history_read_refuses_at_compile_with_file_line(tmp_path: Path) -> None:
    """End to end: the profile compiler admits `lag`; a write reading a tick-lifetime one is located."""
    pack = _pack(
        tmp_path,
        declarations=[_decl("lagged", lifetime="tick", expression="lag(money, 1)"), _decl("hits")],
        writes=[_write("hits", "1.0", condition="lagged > 0.1")],
    )
    with pytest.raises(CompilationError) as excinfo:
        _compile(pack)
    message = str(excinfo.value)
    assert "VTC-WRITE-TYPE" in message and "actions.yaml:" in message
    assert "tick-lifetime expression variable 'lagged'" in message and "'lag'" in message


def test_episode_lifetime_history_read_compiles_and_reads_storage(tmp_path: Path) -> None:
    """The episode-lifetime twin compiles; the write keeps a stored read of `lagged` and runs."""
    pack = _pack(
        tmp_path,
        declarations=[_decl("lagged", lifetime="episode", expression="lag(money, 1)"), _decl("hits")],
        writes=[_write("hits", "1.0", condition="lagged > 0.1")],
    )
    universe = _compile(pack)
    (write,) = universe.get_level(LEVEL).transition_schedule.action_write_program.writes
    assert write.condition_ast is not None
    assert read_paths(write.condition_ast) == frozenset({"lagged"})
    env, step = _episode(universe)
    for _ in range(3):
        step("ADVANCE")
    assert _read(env, "hits")[0] <= 3.0


# --- Reference writes are provably world-local (coordinator item, S1) ------------------------------
#
# `aref <- agent_id * 0` reads state, so the constant check passed it, and it killed the batch
# at runtime ("Engine defect: agent_ref ... names agent 0") in every world but world 0.


def test_is_null_inlined_in_a_write_tracks_assignment_and_clearing_after_cache_rebuild(tmp_path: Path) -> None:
    pack = _pack(
        tmp_path,
        declarations=[
            _decl("buddy", type="agent_ref", initial_value=None),
            _decl("unassigned", type="bool", expression="is_null(buddy)"),
            _decl("hits"),
        ],
        writes=[
            {**_write("buddy", "where(unassigned, agent_id, -1)", phase=EARLY_PHASE), "composition": "overwrite"},
            _write("hits", "1.0", condition="not unassigned"),
        ],
    )
    fresh = _compile(pack)
    cache = tmp_path / "refs.msgpack"
    fresh.save_to_cache(cache)
    for universe in (fresh, CompiledUniverse.load_from_cache(cache)):
        env, step = _episode(universe, num_agents=2)
        assert _read(env, "unassigned") == [True, True]
        step("ADVANCE")
        assert _read(env, "buddy") == [0, 1]
        assert _read(env, "unassigned") == [False, False]
        assert _read(env, "hits") == [1.0, 1.0]
        step("ADVANCE")
        assert _read(env, "buddy") == [-1, -1]
        assert _read(env, "unassigned") == [True, True]
        assert _read(env, "hits") == [1.0, 1.0]


def _ref_targets() -> dict:
    variables = [
        _variable_def("buddy", var_type="agent_ref"),
        _variable_def("partner", var_type="agent_ref"),
        _variable_def("held", var_type="item_ref"),
        _variable_def("state"),
    ]
    return vtc_write_targets(variables, ())


def _ref_action(variable_id: str, expression: str) -> _Action:
    return _Action(WriteSpec(**{**_write(variable_id, expression), "composition": "overwrite"}))


@pytest.mark.parametrize(
    "expression",
    ["agent_id * 0", "agent_id + 1", "agent_id - agent_id", "max(agent_id, 0)", "where(state > 0.5, agent_id, 0)", "argmax(state)"],
)
def test_an_agent_ref_write_that_can_name_another_world_refuses(expression: str) -> None:
    with pytest.raises(VTCWriteRefusalError, match="numeric|not provably an entity of th") as excinfo:
        compile_vtc_action_writes([_ref_action("buddy", expression)], _ref_targets())
    assert excinfo.value.refusals[0].kind == "type"


@pytest.mark.parametrize("expression", ["agent_id", "-1", "where(state > 0.5, agent_id, -1)", "if state > 0.5 then -1 else agent_id"])
def test_self_null_and_choices_between_them_are_the_agent_ref_writes(expression: str) -> None:
    compile_vtc_action_writes([_ref_action("buddy", expression)], _ref_targets())


def test_agent_id_is_not_an_item_ref() -> None:
    with pytest.raises(VTCWriteRefusalError, match="'held', declared item_ref"):
        compile_vtc_action_writes([_ref_action("held", "agent_id")], _ref_targets())


def test_a_reference_write_refuses_at_compile_with_file_line(tmp_path: Path) -> None:
    pack = _pack(
        tmp_path,
        declarations=[_decl("aref", type="agent_ref", initial_value=-1)],
        writes=[{**_write("aref", "where(is_null(aref), 0, 1)"), "composition": "overwrite"}],
    )
    with pytest.raises(CompilationError) as excinfo:
        _compile(pack)
    message = str(excinfo.value)
    assert "VTC-WRITE-TYPE" in message and "actions.yaml" in message
    assert "not provably an entity of the writing world" in message
