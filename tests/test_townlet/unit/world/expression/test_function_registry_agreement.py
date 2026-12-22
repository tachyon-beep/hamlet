"""The type checker and the evaluator agree for every registered expression function.

For each ``FUNCTION_SPECS`` entry, one expression with a per-agent argument is parsed,
type-checked and evaluated on a batch-3 context. The declared return type must name the
evaluated dtype, and the result must keep the batch axis: ``[3]`` for a scalar-typed
result, ``[3, D]`` for a vector-typed one. A function without a row here fails the
coverage test, so a new function cannot ship without proving the contract.

The context is the enriched one (temporal history, positions and the substrate, meter
bounds, this step's interactions): what a
function needs from its context is a separate contract (``FunctionSpec.requires``).
"""

from __future__ import annotations

import pytest
import torch

from tests.test_townlet.helpers.expression import expression_context
from townlet.substrate.grid2d import Grid2DSubstrate
from townlet.world.affordance_layout import AffordanceLayout
from townlet.world.expression.ast_nodes import OperatorType
from townlet.world.expression.context import ActionsTaken, ExecutionContext, InteractionSlots
from townlet.world.expression.evaluator import Evaluator
from townlet.world.expression.frame import Frame
from townlet.world.expression.functions import FUNCTION_SPECS, VectorTypes
from townlet.world.expression.history import TemporalHistory
from townlet.world.expression.parser import ExpressionParser
from townlet.world.expression.type_checker import TypeChecker, TypeCheckError

BATCH = 3

SCHEMA = {
    "f": "float",
    "g": "float",
    "i": "int",
    "j": "int",
    "b": "bool",
    "pos": "vec2f",
    "ipos": "vec2i",
    "goal": "vec2f",
    "home": "vec2f",
    "v3": "vec3f",
    "n": "vecNf",
    "sites": "tensor2d",
    "started": "int",
    "owner": "agent_ref",
}

# One expression per registered function. Every row carries a per-agent argument so the
# shape half of the contract is exercised, not just the dtype half.
CASES: dict[str, str] = {
    "count": "count(kit, apple)",
    "contains": "contains(kit, item)",
    "capacity": "capacity(Locker.box)",
    "occupied": "occupied(kit, 0)",
    "located": "located(item)",
    "placed": "placed(item)",
    # Math
    "max": "max(f, g)",
    "min": "min(i, 2)",
    "abs": "abs(f - 0.5)",
    "clamp": "clamp(f, 0.2, 0.8)",
    "clamp01": "clamp01(i)",
    "sigmoid": "sigmoid(i)",
    "tanh": "tanh(f)",
    "smoothstep": "smoothstep(0.0, 1.0, f)",
    "threshold": "threshold(f, 0.2, 0.8)",
    "exp": "exp(f)",
    "log": "log(abs(f) + 0.5)",
    "sqrt": "sqrt(abs(f))",
    "sin": "sin(f)",
    "cos": "cos(i)",
    "floor": "floor(f)",
    "ceil": "ceil(f)",
    "round": "round(f)",
    "sign": "sign(f - 0.5)",
    "lerp": "lerp(i, 2.0, f)",
    "step": "step(0.5, f)",
    # Statistics
    "mean": "mean(i, i)",
    "variance": "variance(f, g)",
    "sum": "sum(i, i)",
    "product": "product(i, 2)",
    "min_all": "min_all(f, 0.5)",
    "max_all": "max_all(i, i)",
    "argmin": "argmin(f, g)",
    "argmax": "argmax(f, 0.5)",
    "count_where": "count_where(b, true)",
    # Agent reductions (one candidate per world, filtered by b)
    "sum_over": "sum_over(f, where: b, empty: 0.0)",
    "min_over": "min_over(f - 0.5, where: b, empty: 0.0)",
    "max_over": "max_over(i, where: b, empty: 0)",
    "mean_over": "mean_over(i, where: b, empty: 0.0)",
    "any_over": "any_over(b, where: b, empty: false)",
    "all_over": "all_over(f > 0.2, where: b, empty: true)",
    # Logic and masks
    "is_null": "is_null(owner)",
    "all": "all(b, b)",
    "any": "any(b, true)",
    "xor": "xor(b, f > 0.5)",
    "one_of": "one_of(i, 2, 5, 1000003)",
    "where": "where(b, f, g)",
    "masked_add": "masked_add(f, 1.0, b)",
    "masked_set": "masked_set(f, 1.0, b)",
    "gather": "gather(n, i - 1)",
    "scatter": "scatter(n, i - 1, g)",
    "one_hot": "one_hot(i - 1, 3)",
    # Sampling
    "normal_dist": "normal_dist(f, 0.1)",
    "uniform": "uniform(f, 1.0)",
    "perlin_noise": "perlin_noise(f, g)",
    # Temporal
    "time_in_window": "time_in_window(i, 1, 3)",
    "phase_sin": "phase_sin(i, 24.0)",
    "phase_cos": "phase_cos(i, 24)",
    "lag": "lag(f, 1)",
    "delta": "delta(f)",
    "moving_average": "moving_average(i, 2)",
    "ema": "ema(f, 0.5)",
    "rate_of_change": "rate_of_change(f, 1)",
    "rising_edge": "rising_edge(b)",
    "falling_edge": "falling_edge(b)",
    # Spatial
    "distance": "distance(pos, goal)",
    "manhattan_distance": "manhattan_distance(pos, home)",
    "within_radius": "within_radius(pos, goal, 0.5)",
    "nearest": "nearest(pos, sites)",
    "normalize": "normalize(pos)",
    "vector": "vector(f, i)",
    # Affordance
    "distance_to_affordance": 'distance_to_affordance("WORK")',
    "in_range": 'in_range("WORK", 2.0)',
    "direction_to_affordance": 'direction_to_affordance("WORK")',
    "completed": 'completed("WORK")',
    "interacted": 'interacted("WORK")',
    "interrupted": 'interrupted("WORK")',
    "interaction_progress": 'interaction_progress("WORK")',
    "acted": 'acted("WORK")',
    "acted_movement": "acted_movement()",
    "fraction": "fraction(f)",
}

# A second expression for every function whose declared type depends on its argument
# types: the arguments mix int and float (or an int literal against a float input) so the
# promotion rule is exercised, not just the homogeneous case. A function whose return type
# is fixed has no row here.
MIXED_CASES: dict[str, str] = {
    "max": "max(i, f)",
    "min": "min(i, 0.5)",
    "abs": "abs(i)",
    "clamp": "clamp(i, 0.2, 0.8)",
    "floor": "floor(i)",
    "ceil": "ceil(i)",
    "round": "round(i)",
    "sign": "sign(i - 2)",
    "min_all": "min_all(i, f)",
    "max_all": "max_all(i, 0.5)",
    "sum_over": "sum_over(i, where: b, empty: 0)",
    "min_over": "min_over(i, where: b, empty: 0)",
    "max_over": "max_over(f, where: b, empty: 0.0)",
    "where": "where(b, i, 0.5)",
    "masked_add": "masked_add(i, 0.5, b)",
    "masked_set": "masked_set(i, 0.5, b)",
    "gather": "gather(ipos, j % 2)",
    "scatter": "scatter(pos, j % 2, i)",
    "lag": "lag(i, 1)",
    "delta": "delta(i)",
    "normalize": "normalize(ipos)",
}

POS = torch.tensor([[0.0, 0.0], [1.0, 1.0], [3.0, 4.0]])
IPOS = torch.tensor([[0, 0], [1, 1], [3, 4]])
GOAL = torch.tensor([[0.0, 4.0], [1.0, 1.0], [0.0, 0.0]])
# `home` and `sites` are globals: one row per world (S1), here the same in every world.
HOME = torch.tensor([2.0, 2.0]).expand(BATCH, 2).clone()
SITES = torch.tensor([[0.0, 1.0], [2.0, 3.0], [10.0, 10.0]]).expand(BATCH, 3, 2).clone()


def make_context() -> ExecutionContext:
    bars = {
        "f": torch.tensor([0.1, 0.5, 0.9]),
        "g": torch.tensor([0.3, 0.3, 0.3]),
        "i": torch.tensor([1, 2, 3]),
        "j": torch.tensor([3, 1, 2]),
        "b": torch.tensor([True, False, True]),
    }
    vfs = {
        "pos": POS.clone(),
        "ipos": IPOS.clone(),
        "goal": GOAL.clone(),
        "home": HOME.clone(),
        "v3": torch.zeros(BATCH, 3),
        "n": torch.zeros(BATCH, 5),
        "sites": SITES.clone(),
        "started": torch.tensor([3, 7, 9]),
        "owner": torch.tensor([0, -1, 2]),
    }
    history = TemporalHistory({"vfs.f": 4, "vfs.b": 4, "vfs.i": 4}, torch.device("cpu"))
    history.seed(
        {"f": torch.zeros(BATCH), "b": torch.zeros(BATCH, dtype=torch.bool), "i": torch.zeros(BATCH, dtype=torch.long)},
    )
    return expression_context(
        Frame(BATCH, ()),
        collection_read=lambda op, path, arg: bars["i" if op in ("count", "capacity") else "b"],
        schema=SCHEMA,
        day_length=24,
        bars=bars,
        vfs=vfs,
        temporal={},
        affordance_layout=AffordanceLayout(torch.tensor([[[2.0, 2.0]]]).expand(BATCH, -1, -1), {"WORK": 0}),
        agent_positions=POS.clone(),
        history=history,
        rng=torch.Generator().manual_seed(0),
        substrate=Grid2DSubstrate(8, 8, ("clamp", "clamp"), "manhattan", "square", False, blocked=()),
        variable_bounds={"f": (torch.tensor(0.0), torch.tensor(2.0))},
        interactions=InteractionSlots(
            torch.tensor([0, -1, 0]),
            torch.tensor([0, 0, -1]),
            {"WORK": 0},
            ActionsTaken(torch.tensor([1, -1, 0]), {"WAIT": 0, "WORK": 1}, torch.tensor([False, False, False])),
            interrupted=torch.tensor([-1, -1, 0]),
            ticks=torch.tensor([0, 2, 0]),
            durations={"WORK": 3},
        ),
    )


def dtype_class(value: torch.Tensor) -> str:
    if value.dtype == torch.bool:
        return "bool"
    if value.is_floating_point():
        return "float"
    return "int"


def declared_class(declared: str) -> str:
    if declared in {"int", "float", "bool"}:
        return declared
    if declared in VectorTypes:
        return "int" if declared.endswith("i") else "float"
    raise AssertionError(f"unexpected declared type {declared!r}")


def check_and_evaluate(expression: str) -> tuple[str, torch.Tensor]:
    ast = ExpressionParser().parse(expression)
    declared = TypeChecker(SCHEMA).check(ast)
    frame = Frame(BATCH, ())
    evaluator = Evaluator(frame, make_context())
    result = evaluator.evaluate(ast)
    assert result.kind == declared
    assert result.rank == int(declared in VectorTypes)
    assert isinstance(result.value, torch.Tensor)
    return declared, frame.settle(result.value, result.rank)


def test_cases_cover_every_registered_function() -> None:
    assert set(CASES) == set(FUNCTION_SPECS), {
        "missing a case": sorted(set(FUNCTION_SPECS) - set(CASES)),
        "case for an unregistered function": sorted(set(CASES) - set(FUNCTION_SPECS)),
    }
    assert set(MIXED_CASES) <= set(FUNCTION_SPECS), sorted(set(MIXED_CASES) - set(FUNCTION_SPECS))


def test_mixed_cases_cover_every_argument_dependent_return_type() -> None:
    """A function whose declared type varies with its argument types needs a mixed row.

    Probe: the same spec with all-int and all-float arguments; when the two declared
    types differ the return type is argument-dependent.
    """
    argument_dependent = set()
    for name, spec in FUNCTION_SPECS.items():
        if spec.max_args == 0:
            continue
        arity = spec.min_args if spec.min_args > 0 else 1
        try:
            all_int = spec.return_type(["int"] * arity)
            all_float = spec.return_type(["float"] * arity)
        except IndexError:
            continue
        if all_int != all_float:
            argument_dependent.add(name)
    assert argument_dependent <= set(MIXED_CASES), sorted(argument_dependent - set(MIXED_CASES))


@pytest.mark.parametrize("name", sorted(FUNCTION_SPECS))
def test_declared_type_matches_evaluated_dtype_and_batch_shape(name: str) -> None:
    _assert_agreement(CASES[name])


@pytest.mark.parametrize("name", sorted(MIXED_CASES))
def test_declared_type_matches_evaluated_dtype_with_mixed_argument_types(name: str) -> None:
    _assert_agreement(MIXED_CASES[name])


def _assert_agreement(expression: str) -> None:
    declared, value = check_and_evaluate(expression)
    assert isinstance(value, torch.Tensor), f"{expression} evaluated to {type(value).__name__}"
    assert dtype_class(value) == declared_class(declared), f"{expression}: declared {declared}, evaluated {value.dtype}"
    if declared in VectorTypes:
        assert value.dim() == 2 and value.shape[0] == BATCH, f"{expression}: declared {declared}, shape {tuple(value.shape)}"
        if declared.startswith("vec2"):
            assert value.shape[1] == 2
    else:
        assert tuple(value.shape) == (BATCH,), f"{expression}: declared {declared}, shape {tuple(value.shape)}"


@pytest.mark.parametrize(
    "choice",
    [
        "where(true, i, owner)",
        "if true then owner else i",
        "where(b, where(b, i, -1), owner)",
        "if b then owner else (if b then -1 else i)",
        "where(b, owner, 0)",
        "where(b, owner, agent_id * 0)",
        "where(b, item.held, agent_id)",
        "masked_set(owner, i, b)",
        "masked_set(owner, where(b, i, owner), b)",
    ],
)
def test_reference_choice_cannot_turn_an_arbitrary_int_into_a_reference(choice: str) -> None:
    schema = {**SCHEMA, "agent_id": "agent_ref", "item.held": "item_ref"}
    with pytest.raises(TypeCheckError, match="agent_ref|item_ref"):
        TypeChecker(schema).check(ExpressionParser().parse(f"is_null({choice})"))


@pytest.mark.parametrize(
    "choice",
    [
        "where(b, owner, -1)",
        "if b then owner else (0 - 1)",
        "if b then (if b then -1 else agent_id) else owner",
        "where(b, item.held, -1)",
        "where(b, agent_id, owner)",
        "masked_set(owner, where(b, -1, owner), b)",
    ],
)
def test_reference_choice_accepts_only_proven_world_local_values(choice: str) -> None:
    schema = {**SCHEMA, "agent_id": "agent_ref", "item.held": "item_ref"}
    assert TypeChecker(schema).check(ExpressionParser().parse(f"is_null({choice})")) == "bool"


@pytest.mark.parametrize("kind", ["agent_ref", "item_ref", "affordance_ref", "effect_ref"])
def test_is_null_distinguishes_the_null_reference_from_row_zero_and_assigned_rows(kind: str) -> None:
    frame = Frame(3, ())
    schema = {"item.owner": kind}
    ast = ExpressionParser().parse("is_null(item.owner)")
    assert TypeChecker(schema).check(ast) == "bool"
    context = expression_context(frame, schema=schema, bars={}, vfs={}, temporal={}, item_state={"owner": torch.tensor([0, -1, 2])})
    assert Evaluator(frame, context).settled(ast).tolist() == [False, True, False]


@pytest.mark.parametrize("arg", ["-1", "i", "f", "b", "pos", "sites", '"owner"'])
def test_is_null_rejects_non_reference_operands(arg: str) -> None:
    with pytest.raises(TypeCheckError, match="requires a reference"):
        TypeChecker(SCHEMA).check(ExpressionParser().parse(f"is_null({arg})"))


@pytest.mark.parametrize("expression", ["owner == -1", "0 != owner", "owner == i"])
def test_references_do_not_compare_with_integers(expression: str) -> None:
    with pytest.raises(TypeCheckError, match="compatible operands"):
        TypeChecker(SCHEMA).check(ExpressionParser().parse(expression))


def test_mean_of_ints_promotes_to_float() -> None:
    declared, value = check_and_evaluate("mean(i, 2)")
    assert declared == "float"
    assert torch.allclose(value, torch.tensor([1.5, 2.0, 2.5]))


def test_stacked_functions_broadcast_a_literal_against_per_agent_inputs() -> None:
    for expression, expected in (
        ("sum(i, 1)", torch.tensor([2.0, 3.0, 4.0])),
        ("product(i, 2)", torch.tensor([2.0, 4.0, 6.0])),
        ("max_all(i, 2)", torch.tensor([2, 2, 3])),
        ("count_where(b, true)", torch.tensor([2, 1, 2])),
    ):
        _declared, value = check_and_evaluate(expression)
        assert torch.equal(value, expected), expression


@pytest.mark.parametrize(
    "op,left,right,expected",
    [
        (OperatorType.ADD, "int", "int", "int"),
        (OperatorType.SUB, "int", "float", "float"),
        (OperatorType.MUL, "float", "int", "float"),
        (OperatorType.DIV, "int", "int", "float"),
        (OperatorType.DIV, "float", "int", "float"),
        (OperatorType.MOD, "int", "int", "int"),
        (OperatorType.POW, "int", "int", "int"),
        (OperatorType.POW, "float", "float", "float"),
    ],
)
def test_arithmetic_operators_declare_the_evaluated_dtype(op: OperatorType, left: str, right: str, expected: str) -> None:
    operand = {"int": "i", "float": "f"}
    declared, value = check_and_evaluate(f"{operand[left]} {op.value} {operand[right]}")
    assert declared == expected
    assert dtype_class(value) == expected


def test_integer_division_is_real_division() -> None:
    declared, value = check_and_evaluate("i / 2")
    assert declared == "float"
    assert torch.allclose(value, torch.tensor([0.5, 1.0, 1.5]))


def test_distance_functions_reduce_the_vector_axis_only() -> None:
    assert torch.allclose(check_and_evaluate("distance(pos, goal)")[1], torch.tensor([4.0, 0.0, 5.0]))
    assert torch.allclose(check_and_evaluate('distance(pos, goal, "manhattan")')[1], torch.tensor([4.0, 0.0, 7.0]))
    assert torch.allclose(check_and_evaluate("manhattan_distance(pos, goal)")[1], torch.tensor([4.0, 0.0, 7.0]))
    assert torch.equal(check_and_evaluate("within_radius(pos, goal, 4.5)")[1], torch.tensor([True, True, False]))
    assert torch.equal(check_and_evaluate("nearest(pos, sites)")[1], torch.tensor([0, 0, 1]))


def test_distance_against_a_global_vector_is_per_agent_and_between_globals_is_per_world() -> None:
    per_agent = check_and_evaluate("manhattan_distance(pos, home)")[1]
    assert torch.allclose(per_agent, torch.tensor([4.0, 2.0, 3.0]))
    per_world = check_and_evaluate("distance(home, home)")[1]
    assert torch.equal(per_world, torch.zeros(BATCH))


def test_masked_functions_promote_an_int_value_against_a_float_argument() -> None:
    """Reviewer probe: `masked_add(i, 0.5, b)` typed float but evaluated int64 and truncated 0.5 to 0."""
    declared, value = check_and_evaluate("masked_add(i, 0.5, b)")
    assert declared == "float"
    assert torch.allclose(value, torch.tensor([1.5, 2.0, 3.5]))
    declared, value = check_and_evaluate("masked_set(i, 0.5, b)")
    assert declared == "float"
    assert torch.allclose(value, torch.tensor([0.5, 2.0, 0.5]))
    # A 0-dim float literal against a batched int64 tensor promotes to float under torch's rules.
    assert torch.promote_types(torch.int64, torch.tensor(0.5).dtype) == torch.float32


def test_masked_functions_keep_an_int_value_against_an_int_argument() -> None:
    declared, value = check_and_evaluate("masked_add(i, 1, b)")
    assert declared == "int"
    assert torch.equal(value, torch.tensor([2, 2, 4]))


def test_distance_between_int_and_float_vectors_is_measured_in_float_and_symmetric() -> None:
    """Reviewer probe: `distance(ipos, goal)` truncated the float vector to int, giving [0, 0, 5]."""
    euclid = check_and_evaluate("distance(ipos, goal)")[1]
    assert torch.allclose(euclid, torch.tensor([4.0, 0.0, 5.0]))
    swapped = check_and_evaluate("distance(goal, ipos)")[1]
    assert torch.equal(euclid, swapped)
    goal_half = torch.tensor([[0.5, 0.5], [1.5, 1.5], [0.0, 0.0]])
    assert torch.allclose(_distance_values("distance(ipos, goal)", goal_half), torch.tensor([0.70710678, 0.70710678, 5.0]))
    assert torch.allclose(_distance_values("manhattan_distance(ipos, goal)", goal_half), torch.tensor([1.0, 1.0, 7.0]))
    assert torch.allclose(_distance_values("manhattan_distance(goal, ipos)", goal_half), torch.tensor([1.0, 1.0, 7.0]))
    assert torch.equal(_distance_values("within_radius(ipos, goal, 1)", goal_half), torch.tensor([True, True, False]))


def _distance_values(expression: str, goal: torch.Tensor) -> torch.Tensor:
    ast = ExpressionParser().parse(expression)
    TypeChecker(SCHEMA).check(ast)
    context = make_context()
    context.reads["goal"] = (context.reads["goal"][0], goal)
    return Evaluator(context.frame, context).settled(ast)


def test_nearest_measures_int_points_against_float_candidates_in_float() -> None:
    context = make_context()
    context.reads["sites"] = (context.reads["sites"][0], torch.tensor([[0.9, 0.9], [1.9, 1.9]]).expand(BATCH, 2, 2).clone())
    ast = ExpressionParser().parse("nearest(ipos, sites)")
    TypeChecker(SCHEMA).check(ast)
    # ipos row (1,1) is 0.14 from (0.9,0.9); truncating the candidates to (0,0)/(1,1) would pick row 1.
    assert torch.equal(Evaluator(context.frame, context).settled(ast), torch.tensor([0, 0, 1]))


@pytest.mark.parametrize(
    "expression",
    [
        "distance(pos, v3)",
        "manhattan_distance(pos, v3)",
        "within_radius(pos, v3, 1.0)",
    ],
)
def test_vectors_of_different_static_widths_are_refused_at_type_check(expression: str) -> None:
    """Reviewer probe: vec2f against vec3f type-checked and crashed at the first evaluation."""
    ast = ExpressionParser().parse(expression)
    with pytest.raises(TypeCheckError, match="requires vectors of one width"):
        TypeChecker(SCHEMA).check(ast)


@pytest.mark.parametrize("candidates", ["pos", "v3", "n"])
def test_nearest_refuses_vector_candidates_at_type_check(candidates: str) -> None:
    """S1: a vector variable's rows are the batch's worlds, so they are never one world's candidates."""
    ast = ExpressionParser().parse(f"nearest(pos, {candidates})")
    with pytest.raises(TypeCheckError, match="must be a tensor2d of candidate rows"):
        TypeChecker(SCHEMA).check(ast)


def test_nearest_refuses_candidates_without_the_points_world_axis_at_evaluation() -> None:
    context = make_context()
    context.reads["sites"] = (context.reads["sites"][0], torch.tensor([[0.9, 0.9], [1.9, 1.9], [5.0, 5.0]]))  # [K, D]: no per-world axis
    ast = ExpressionParser().parse("nearest(pos, sites)")
    TypeChecker(SCHEMA).check(ast)
    with pytest.raises(ValueError, match="does not fit frame"):
        Evaluator(context.frame, context).settled(ast)


@pytest.mark.parametrize(
    "expression",
    [
        "distance(pos, n)",
        "manhattan_distance(n, pos)",
        "within_radius(pos, n, 1.0)",
        "nearest(n, sites)",
    ],
)
def test_a_vecn_width_mismatch_is_a_named_error_at_evaluation(expression: str) -> None:
    """A vecN* type carries no width, so the mismatch surfaces when the function runs, naming it."""
    ast = ExpressionParser().parse(expression)
    TypeChecker(SCHEMA).check(ast)
    name = expression.split("(")[0]
    with pytest.raises(ValueError, match=rf"Function '{name}' requires vectors of one width, got widths"):
        Evaluator(Frame(BATCH, ()), make_context()).settled(ast)


@pytest.mark.parametrize(
    "expression",
    [
        "gather(one_hot(0, 3), 3)",
        "scatter(normalize(pos), 2, 1.0)",
        "distance(one_hot(1, 4), scatter(v3, 0, 1.0))",
    ],
)
def test_type_checker_rejects_call_widths_known_without_a_pack(expression: str) -> None:
    with pytest.raises(TypeCheckError, match="width"):
        TypeChecker(SCHEMA).check(ExpressionParser().parse(expression))


def test_a_result_built_only_from_literals_is_world_invariant() -> None:
    declared, value = check_and_evaluate("one_hot(2, 3)")
    assert declared == "vecNf"
    assert torch.equal(value, torch.tensor([[0.0, 0.0, 1.0]]).expand(BATCH, 3))
    declared, value = check_and_evaluate("one_hot(i - 1, 3)")
    assert declared == "vecNf"
    assert tuple(value.shape) == (BATCH, 3)


def test_normalize_returns_a_unit_vector_per_agent() -> None:
    declared, value = check_and_evaluate("normalize(pos)")
    assert declared == "vec2f"
    assert torch.allclose(value, torch.tensor([[0.0, 0.0], [0.70710678, 0.70710678], [0.6, 0.8]]))


@pytest.mark.parametrize(
    "expression",
    [
        "distance(f, g)",
        "manhattan_distance(f, 1.0)",
        "within_radius(f, g, 0.5)",
        "nearest(f, sites)",
        "normalize(f)",
    ],
)
def test_distance_functions_refuse_scalar_arguments_at_type_check(expression: str) -> None:
    ast = ExpressionParser().parse(expression)
    with pytest.raises(TypeCheckError, match="must be a vector variable"):
        TypeChecker(SCHEMA).check(ast)


def test_distance_between_scalars_points_at_abs() -> None:
    ast = ExpressionParser().parse("distance(f, g)")
    with pytest.raises(TypeCheckError, match=r"abs\(a - b\)"):
        TypeChecker(SCHEMA).check(ast)


def test_every_spec_carries_documentation_metadata() -> None:
    for spec in FUNCTION_SPECS.values():
        assert spec.signature.startswith(spec.name + "("), spec.name
        assert spec.summary.endswith("."), spec.name
        assert spec.returns, spec.name
