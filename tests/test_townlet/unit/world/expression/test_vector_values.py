"""Vector values: construction, arithmetic, rounding, refusals, domains and isolation.

Each element follows the rule for numbers of its type. A number beside a vector
applies to every element of its own row, so the batches here have as many worlds as
the vectors have elements: a number that lined up with the wrong axis would still
have a valid shape and would mix worlds.
"""

from __future__ import annotations

import pytest
import torch

from tests.test_townlet.helpers.expression import batch_variant_rows, evaluate_marked_rows, evaluate_rows, expression_context
from townlet.vfs.namespace import GLOBAL_EXPRESSION, Namespace
from townlet.vfs.schema import VariableScope
from townlet.world.expression.ast_nodes import FunctionCall
from townlet.world.expression.checked import Expr, ExpressionCheckError, Origin, check_expr
from townlet.world.expression.domain import ExpressionDomainError
from townlet.world.expression.evaluator import Evaluator
from townlet.world.expression.frame import Frame
from townlet.world.expression.parser import ExpressionParser
from townlet.world.expression.proofs import ConstantIndices
from townlet.world.expression.type_checker import TypeChecker, TypeCheckError

CPU = torch.device("cpu")
INT64_MAX, INT64_MIN = 2**63 - 1, -(2**63)
VARIABLES = {
    "f": ("scalar", ()),
    "i": ("int", ()),
    "b": ("bool", ()),
    "v": ("vec2f", (2,)),
    "w": ("vec2f", (2,)),
    "u": ("vec3f", (3,)),
    "n2": ("vecNf", (2,)),
    "n4": ("vecNf", (4,)),
    "k": ("vec2i", (2,)),
    "m": ("vec2i", (2,)),
    "k3": ("vecNi", (3,)),
    "t": ("tensor1d", (2,)),
}


def _check(text: str) -> Expr:
    namespace = Namespace(
        variables=[(name, VariableScope.GLOBAL, kind, shape) for name, (kind, shape) in VARIABLES.items()], item_profiles={}
    )
    return check_expr(text, Origin.synthetic("pack.yaml", "site"), GLOBAL_EXPRESSION, namespace)


def _refused(text: str) -> tuple[str | None, str]:
    with pytest.raises(ExpressionCheckError) as caught:
        _check(text)
    ((code, message),) = caught.value.problems
    return code, message


def _same_bits(left: torch.Tensor, right: torch.Tensor) -> None:
    assert left.dtype == right.dtype == torch.float32
    assert torch.equal(left.view(torch.int32), right.view(torch.int32)), (left.tolist(), right.tolist())


# --- Types ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expression", "kind"),
    [
        ("vector(f)", "vecNf"),
        ("vector(1, 2)", "vec2f"),
        ("vector(f, i, 0.5)", "vec3f"),
        ("vector(f, f, f, f)", "vecNf"),
        ("v + w", "vec2f"),
        ("v - n2", "vec2f"),
        ("n2 + v", "vec2f"),
        ("n2 + n2", "vecNf"),
        ("n4 - vector(1, 2, 3, 4)", "vecNf"),
        ("v * f", "vec2f"),
        ("i * v", "vec2f"),
        ("v / i", "vec2f"),
        ("-v", "vec2f"),
        ("-n4", "vecNf"),
        ("floor(v)", "vec2f"),
        ("ceil(n4)", "vecNf"),
        ("round(v * 0.5)", "vec2f"),
        # An integer vector follows the integer rules, and meets floats as an int does.
        ("k + m", "vec2i"),
        ("k * i", "vec2i"),
        ("-k", "vec2i"),
        ("k3 - k3", "vecNi"),
        ("round(k)", "vec2i"),
        ("k / i", "vec2f"),
        ("k * 0.5", "vec2f"),
        ("k + v", "vec2f"),
        ("k - n2", "vec2f"),
        # Two names for one width and element type are one kind of value.
        ("if b then v else n2", "vec2f"),
        ("where(b, n2, v)", "vec2f"),
        ("if b then n2 else n2", "vecNf"),
    ],
)
def test_the_checker_and_the_evaluator_agree_on_the_type_and_width(expression: str, kind: str) -> None:
    checked = _check(expression)
    assert checked.type == kind
    result = _run(expression)
    assert (result.kind, result.rank) == (kind, 1)
    assert result.value.dtype == (torch.int64 if kind.endswith("i") else torch.float32)
    # The width is known at compile time: the last element is readable and the next one is not.
    width = result.value.shape[-1]
    _check(f"gather({expression}, {width - 1})")
    assert _refused(f"gather({expression}, {width})")[0] == "EXPRESSION-INDEX-RANGE"


def _run(expression: str):
    columns = {
        "f": torch.tensor([0.5, 2.0]),
        "i": torch.tensor([2, 3]),
        "b": torch.tensor([True, False]),
        "v": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        "w": torch.tensor([[10.0, 20.0], [30.0, 40.0]]),
        "u": torch.ones(2, 3),
        "n2": torch.tensor([[5.0, 6.0], [7.0, 8.0]]),
        "n4": torch.ones(2, 4),
        "k": torch.tensor([[1, 2], [3, 4]]),
        "m": torch.tensor([[10, 20], [30, 40]]),
        "k3": torch.ones(2, 3, dtype=torch.int64),
    }
    context = expression_context(
        Frame(2, ()),
        schema={name: "float" if kind == "scalar" else kind for name, (kind, _) in VARIABLES.items()},
        bars={},
        vfs=columns,
        temporal={},
    )
    return Evaluator(context.frame, context).evaluate(ExpressionParser().parse(expression))


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("vector(f, i)", [[0.5, 2.0], [2.0, 3.0]]),
        ("vector(f, 1)", [[0.5, 1.0], [2.0, 1.0]]),
        ("v + w", [[11.0, 22.0], [33.0, 44.0]]),
        ("v - n2", [[-4.0, -4.0], [-4.0, -4.0]]),
        ("v + vector(1.0, 0.0)", [[2.0, 2.0], [4.0, 4.0]]),
        ("v * f", [[0.5, 1.0], [6.0, 8.0]]),
        ("f * v", [[0.5, 1.0], [6.0, 8.0]]),
        ("v * i", [[2.0, 4.0], [9.0, 12.0]]),
        ("v / f", [[2.0, 4.0], [1.5, 2.0]]),
        ("-v", [[-1.0, -2.0], [-3.0, -4.0]]),
        ("k * i", [[2, 4], [9, 12]]),
        ("i * k", [[2, 4], [9, 12]]),
        ("k / i", [[0.5, 1.0], [1.0, 4 / 3]]),
        ("k - m", [[-9, -18], [-27, -36]]),
        ("k + v", [[2.0, 4.0], [6.0, 8.0]]),
        ("if b then v else -v", [[1.0, 2.0], [-3.0, -4.0]]),
        ("where(b, v * 2.0, vector(f, f))", [[2.0, 4.0], [2.0, 2.0]]),
        ("gather(v * f, i - 2)", [0.5, 8.0]),
        ("distance(v, v + vector(3.0, 4.0))", [5.0, 5.0]),
    ],
)
def test_a_number_applies_to_every_element_of_its_own_row(expression: str, expected: list) -> None:
    result = _run(expression)
    torch.testing.assert_close(result.value, torch.tensor(expected), rtol=0, atol=0)


def test_a_vector_of_literals_keeps_the_world_axis() -> None:
    context = expression_context(Frame(3, ()), bars={}, vfs={}, temporal={})
    assert Evaluator(context.frame, context).settled(ExpressionParser().parse("vector(1, 2.5) * 2")).tolist() == [[2.0, 5.0]] * 3


def test_a_frame_with_two_row_axes_keeps_both() -> None:
    frame = Frame(2, (2,))
    rows = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    world = torch.tensor([10.0, 100.0]).reshape(2, 1)
    context = expression_context(frame, bars={"f": rows, "g": world}, vfs={}, temporal={})
    value = Evaluator(frame, context).settled(ExpressionParser().parse("vector(f, 1.0) * g"))
    assert value.tolist() == [[[10.0, 10.0], [20.0, 10.0]], [[300.0, 100.0], [400.0, 100.0]]]


# --- Exact values --------------------------------------------------------------------------


@pytest.mark.parametrize("expression", ["v * 1.0", "1.0 * v", "v * 1", "v / 1.0", "-(-v)"])
def test_the_standard_move_times_one_is_the_same_bits(expression: str) -> None:
    v = torch.tensor([[0.0, -0.0], [1e-45, -1e-45], [1.1754942e-38, -1e-39], [0.1, -3.4028235e38], [16777217.0, 1 / 3]])
    assert (v[1] != 0).all()  # the probe holds denormals and has not flushed them
    _same_bits(evaluate_rows(expression, {"v": v}, device=CPU), v)


def test_rounding_is_the_scalar_function_on_each_element() -> None:
    v = torch.tensor([[0.5, -0.5], [1.5, -1.5], [2.5, -2.5], [0.7, -0.0], [-0.2, 1e20]])
    for name in ("floor", "ceil", "round"):
        whole = evaluate_rows(f"{name}(v)", {"v": v}, device=CPU)
        for element in range(2):
            _same_bits(whole[:, element].contiguous(), evaluate_rows(f"{name}(x)", {"x": v[:, element].clone()}, device=CPU))


def test_integer_vectors_stay_exact_beyond_float_precision() -> None:
    k = torch.tensor([[2**53 + 1, 1], [INT64_MAX - 1, INT64_MIN + 1]])
    assert evaluate_rows("k + vone", {"k": k, "vone": torch.ones(2, 2, dtype=torch.int64)}, device=CPU).tolist() == [
        [2**53 + 2, 2],
        [INT64_MAX, INT64_MIN + 2],
    ]
    assert evaluate_rows("-k", {"k": k}, device=CPU).tolist() == [[-(2**53) - 1, -1], [INT64_MIN + 2, INT64_MAX]]
    assert evaluate_rows("round(k)", {"k": k}, device=CPU).tolist() == k.tolist()


# --- Refusals ------------------------------------------------------------------------------


@pytest.mark.parametrize("expression", ["v * w", "v / w", "k * m", "v * n2", "v % w", "v ** w"])
def test_two_vectors_only_add_and_subtract(expression: str) -> None:
    code, message = _refused(expression)
    assert code == "EXPRESSION-VECTOR-OPERATOR"
    assert "does not combine two vectors" in message and repr(expression) in message


@pytest.mark.parametrize("expression", ["v + 1.0", "f - v", "i + k", "1.0 / v", "v % 2.0", "v ** 2.0", "2.0 ** v"])
def test_an_undefined_mix_of_a_vector_and_a_number_is_refused(expression: str) -> None:
    assert _refused(expression)[0] == "EXPRESSION-VECTOR-OPERATOR"


@pytest.mark.parametrize(
    ("expression", "widths"),
    [
        ("v + vector(1.0, 0.0, 0.0)", (2, 3)),
        ("n4 - v", (4, 2)),
        ("vector(1.0) + v", (1, 2)),
        ("k + k3", (2, 3)),
        ("v + round(u * 2.0)", (2, 3)),
        ("v - (if b then u else -u)", (2, 3)),
    ],
)
def test_unequal_widths_are_refused_with_both(expression: str, widths: tuple[int, int]) -> None:
    code, message = _refused(expression)
    assert code == "EXPRESSION-VECTOR-WIDTH"
    assert f"widths {widths[0]} and {widths[1]}" in message


def test_an_unknown_width_is_refused_and_never_broadcast() -> None:
    with pytest.raises(TypeCheckError, match="widths unknown and 2") as caught:
        TypeChecker({"x": "vecNf", "v": "vec2f"}).check(ExpressionParser().parse("x + v"))
    assert caught.value.code == "EXPRESSION-VECTOR-WIDTH"
    with pytest.raises(ValueError, match="widths 1 and 2"):
        evaluate_rows("x + v", {"x": torch.ones(2, 1), "v": torch.ones(2, 2)}, device=CPU)


@pytest.mark.parametrize(
    "expression", ["v + b", "b * v", '"s" + v', "t * 2.0", "t + v", "-t", "-b", "not v", "v < w", "v == w", "floor(b)", "round(t)"]
)
def test_other_types_stay_refused(expression: str) -> None:
    _refused(expression)


@pytest.mark.parametrize("arguments", ["", "v, 1.0", "b, 1.0", '"s", 1.0'])
def test_vector_takes_one_or_more_numbers(arguments: str) -> None:
    with pytest.raises(ExpressionCheckError):
        _check(f"vector({arguments})")


@pytest.mark.parametrize("expression", ["if b then {} else {}", "where(b, {}, {})"])
def test_the_branches_of_a_choice_share_their_width_and_element_type(expression: str) -> None:
    code, message = _refused(expression.format("u", "n2"))
    assert code == "EXPRESSION-VECTOR-WIDTH" and "widths 3 and 2" in message
    # An integer vector is never stored as a float one because of the branch beside it.
    assert _refused(expression.format("v", "k"))[0] is None
    with pytest.raises(TypeCheckError, match="one known width, got vecNf and vec2f"):
        TypeChecker({"b": "bool", "x": "vecNf", "v": "vec2f"}).check(ExpressionParser().parse(expression.format("x", "v")))


# --- Domains -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expression", "columns", "marked"),
    [
        ("v / f", {"v": torch.ones(3, 2), "f": torch.tensor([1.0, 0.0, 2.0])}, [False, True, False]),
        ("v / f", {"v": torch.zeros(2, 2), "f": torch.tensor([0.0, 1.0])}, [True, False]),
        ("k / i", {"k": torch.ones(2, 2, dtype=torch.int64), "i": torch.tensor([0, 1])}, [True, False]),
        ("v * 1e30", {"v": torch.tensor([[1.0, 1.0], [1.0, 1e10]])}, [False, True]),
        ("v + v", {"v": torch.tensor([[3e38, 0.0], [1e38, 0.0]])}, [True, False]),
        ("k + k", {"k": torch.tensor([[1, 2], [1, INT64_MAX]])}, [False, True]),
        ("k * i", {"k": torch.tensor([[INT64_MIN, 1], [2, 3]]), "i": torch.tensor([-1, -1])}, [True, False]),
        ("-k", {"k": torch.tensor([[1, INT64_MIN], [2, 3]])}, [True, False]),
        ("vector(1.0 / f, 2.0)", {"f": torch.tensor([0.0, 4.0])}, [True, False]),
        ("round(v / f)", {"v": torch.ones(2, 2), "f": torch.tensor([0.0, 1.0])}, [True, False]),
    ],
)
def test_one_bad_element_marks_its_own_row_only(expression: str, columns: dict[str, torch.Tensor], marked: list[bool]) -> None:
    assert evaluate_marked_rows(expression, columns, device=CPU)[1].tolist() == marked


@pytest.mark.parametrize("choice", ["where(f != 0.0, v / f, v)", "if f == 0.0 then v else v / f"])
def test_a_selection_discards_the_other_vectors_mark_per_row(choice: str) -> None:
    v, f = torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([0.0, 2.0])
    value, marks = evaluate_marked_rows(choice, {"v": v, "f": f}, device=CPU)
    assert value.tolist() == [[1.0, 2.0], [1.5, 2.0]]
    assert marks.tolist() == [False, False]
    # Reversed, the marked branch is chosen where it is marked and nowhere else.
    _, marks = evaluate_marked_rows("where(f == 0.0, v / f, v)", {"v": v, "f": f}, device=CPU)
    assert marks.tolist() == [True, False]


def test_a_live_error_names_the_world_and_shows_the_vector_it_used() -> None:
    context = expression_context(
        Frame(2, ()), bars={"f": torch.tensor([1.0, 0.0])}, vfs={"v": torch.tensor([[1.0, 2.0], [3.0, 4.0]])}, temporal={}
    )
    evaluator, ast = Evaluator(context.frame, context), ExpressionParser().parse("v / f + v")
    evaluator.settled_live(ast, site="site", live=torch.tensor([True, False]))
    with pytest.raises(ExpressionDomainError) as caught:
        evaluator.settled_live(ast, site="site", live=None)
    assert caught.value.worlds == (1,)
    assert "numerator=[3.0, 4.0]" in str(caught.value) and "denominator=0.0" in str(caught.value)


# --- Static proofs -------------------------------------------------------------------------


def test_the_constant_index_proof_reads_through_vector_arithmetic() -> None:
    """The proof needs the vector's width, and it must fold a number computed from vectors as a live row does."""
    proof = ConstantIndices({})
    ast = _check("gather(v * 2.0 + w, 1 + 1)").ast
    assert isinstance(ast, FunctionCall) and ast.index_width == 2
    with pytest.raises(TypeCheckError, match="index 2 into width 2"):
        proof.check(ast)
    proof.check(_check("gather(-(v / f), 1 + 0)").ast)
    # The bad read is an operand of vector arithmetic, so its error always reaches the result.
    with pytest.raises(TypeCheckError, match="index 5 into width 2"):
        proof.check(_check("distance(v * gather(w, 2 + 3), w)").ast)
    # Here a constant guard discards it.
    proof.check(_check("where(gather(vector(1.0, 2.0) * 2.0, 1) > 5.0, gather(w, 2 + 3), 0.0)").ast)
    assert proof.value(_check("if gather(vector(1.0, 2.0) * 2.0, 1) == 4.0 then 7 else 8").ast) == 7


# --- Isolation -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "expression",
    [
        "vector(f, i, 0.1)",
        "v + w",
        "v - w * f",
        "v * 0.1",
        "f * v",
        "v / f",
        "k / i",
        "-v",
        "floor(v * f)",
        "ceil(v / 3.0)",
        "round(v * 7.0)",
        "k * i - k",
    ],
)
def test_a_rows_vector_does_not_depend_on_its_batch(expression: str) -> None:
    generator = torch.Generator().manual_seed(31)
    probes = 128
    columns = {
        "f": torch.randn(probes, generator=generator),
        "i": torch.randint(-3, 4, (probes,), generator=generator),
        "v": torch.randn(probes, 2, generator=generator) * 10,
        "w": torch.randn(probes, 2, generator=generator),
        "k": torch.randint(-(2**62), 2**62, (probes, 2), generator=generator),
    }
    special = torch.tensor([[0.0, -0.0], [1e-45, 3e38], [float("inf"), 1.0], [float("nan"), 1.0]])
    columns["v"][:4], columns["f"][4:6] = special, 0.0
    failures = batch_variant_rows(expression, columns, device=CPU)
    assert not failures, f"{len(failures)} batch-variant rows, first: {failures[:3]}"


def test_changing_one_world_leaves_the_others_bitwise_identical() -> None:
    generator = torch.Generator().manual_seed(37)
    f, v = torch.randn(3, generator=generator), torch.randn(3, 3, generator=generator)
    expression = "round((v + vector(f, 1.0, f)) * f) - v / f"
    before = evaluate_rows(expression, {"f": f, "v": v}, device=CPU)
    f, v = f.clone(), v.clone()
    f[0], v[0] = 0.0, torch.tensor([float("inf"), -5.0, 1e38])
    after, marks = evaluate_marked_rows(expression, {"f": f, "v": v}, device=CPU)
    assert marks.tolist() == [True, False, False]
    _same_bits(before[1:].contiguous(), after[1:].contiguous())
