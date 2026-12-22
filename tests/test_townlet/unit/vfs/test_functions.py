"""Authored functions over plain variables: what a declaration may say, what a call means and what a program does."""

from __future__ import annotations

import pytest
import torch

from tests.test_townlet.helpers.functions import World, agent
from townlet.identity import identity
from townlet.vfs.namespace import AGENT_EXPRESSION, TRANSITION_RULE
from townlet.world.expression.ast_nodes import BinaryOp, FunctionCall, walk_nodes
from townlet.world.expression.checked import Expr, ExpressionCheckError, Origin, check_expr
from townlet.world.expression.domain import ExpressionDomainError
from townlet.world.expression.functions import REQUIRES_POSITIONS

SPEED = agent("speed")
STEPS = agent("steps", "int")
DONE = agent("done", "bool")
GUST = agent("gust", "vec2f")
CELL = agent("cell", "vec2i")
PAIR = agent("pair", "vecNf", dims=2)
WIDE = agent("wide", "vec3f")
STATE = (SPEED, STEPS, DONE, GUST, CELL, PAIR, WIDE)


def pure(body: str, *, name: str = "f", parameters: str = "x: scalar", returns: str = "scalar") -> str:
    return f"- {{name: {name}, parameters: {{{parameters}}}, returns: {returns}, writes: [], body: [{body}]}}\n"


def writing(body: str, *, writes: str, name: str = "act", parameters: str = "", returns: str = "null") -> str:
    return f"- {{name: {name}, parameters: {{{parameters}}}, returns: {returns}, writes: [{writes}], body: [{body}]}}\n"


def check(world: World, text: str, context=AGENT_EXPRESSION) -> Expr:
    assert world.refusals == []
    return check_expr(text, Origin.synthetic("caller.yaml", "caller"), context, world.namespace.with_functions(world.library))


def refused(world: World, text: str, context=AGENT_EXPRESSION) -> list[tuple[str | None, str]]:
    with pytest.raises(ExpressionCheckError) as caught:
        check(world, text, context)
    assert caught.value.origin.pointer == "caller"
    return list(caught.value.problems)


def only(refusals: list[tuple[str, str]], code: str, *parts: str) -> None:
    ((found, message),) = refusals
    assert found == code, message
    for part in parts:
        assert part in message


# --- Declarations ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("parameters", "body", "parts"),
    [
        ("speed: scalar", "{return: speed}", ["parameter 'speed'", "the variable 'speed' declared at groups.yaml:speed"]),
        ("tick: scalar", "{return: tick}", ["the reserved name 'tick'"]),
        ("stride: scalar", "{return: stride}", ["the reserved name 'stride'"]),
        ("max: scalar", "{return: '1.0'}", ["the built-in function 'max'"]),
        ("f: scalar", "{return: f}", ["the function 'f'"]),
        ("x: scalar", "{let: x, value: '1.0'}, {return: x}", ["local 'x'", "the parameter 'x' of the same function"]),
        ("x: scalar", "{let: y, value: x}, {let: y, value: x}, {return: y}", ["the local 'y' of the same function"]),
        ("x: scalar", "{let: gust, value: x}, {return: gust}", ["local 'gust'", "the variable 'gust'"]),
        ("if: scalar", "{return: '1.0'}", ["the word 'if'"]),
        ("x: scalar", "{return: x}, {let: y, value: x}", ["returns before its last statement"]),
    ],
)
def test_a_functions_own_names_capture_nothing(parameters: str, body: str, parts: list[str]) -> None:
    refusals = World(pure(body, parameters=parameters), *STATE).refusals
    assert any(code == "FUNCTION-DECLARATION" and all(part in message for part in parts) for code, message in refusals), refusals


def test_a_function_never_takes_a_built_in_name() -> None:
    only(World(pure("{return: x}", name="max")).refusals, "FUNCTION-DECLARATION", "'max'", "built-in function")


@pytest.mark.parametrize(
    ("source", "code", "part"),
    [
        (pure("{let: y, value: x}"), "FUNCTION-DECLARATION", "does not end with a return"),
        (writing("{modify: speed, value: '1.0'}, {return: speed}", writes="speed"), "FUNCTION-DECLARATION", "returns: null but returns"),
        (pure("{let: y, value: x}", returns="null"), "FUNCTION-DECLARATION", "writes nothing and returns nothing"),
        (pure("{return: done}"), "FUNCTION-BODY", "returns a scalar, but this value is a bool"),
        (pure("{return: gust}"), "FUNCTION-BODY", "returns a scalar, but this value is a vector of 2 floats"),
        (pure("{return: wide}", returns="vector"), "FUNCTION-BODY", "returns a vector of 2 floats, but this value is a vector of 3 floats"),
        (pure("{return: cell}", returns="vector"), "FUNCTION-BODY", "a vector of 2 ints"),
        (pure("{return: 'x +'}"), "EXPRESSION-SYNTAX", "does not parse"),
        (pure("{return: missing(x)}"), "FUNCTION-BODY", "Unknown function 'missing'"),
        (pure("{return: x + nowhere}"), "FUNCTION-BODY", "'nowhere' names no variable"),
        (pure("{return: 'normal_dist(0.0, x)'}"), "FUNCTION-BODY", "random"),
        (pure("{call: f(x)}, {return: x}"), "FUNCTION-RECURSION", "f → f"),
        (pure("{call: abs(x)}, {return: x}"), "FUNCTION-BODY", "calls the built-in 'abs', which writes nothing"),
        (pure("{call: x}, {return: x}"), "FUNCTION-BODY", "is not a call"),
        (writing("{modify: speed, value: 'delta(speed)'}", writes="speed"), "FUNCTION-BODY", "history"),
        (writing("{modify: speed, value: 'normal_dist(0.0, 1.0)'}", writes="speed"), "FUNCTION-BODY", "random"),
    ],
)  # fmt: skip
def test_a_body_is_checked_though_nothing_calls_it(source: str, code: str, part: str) -> None:
    only(World(source, *STATE).refusals, code, part)


def test_a_vector_needs_axes() -> None:
    source = pure("{return: x}", parameters="x: vector", returns="vector")
    refusals = World(source, rank=0).refusals
    assert [code for code, _ in refusals] == ["FUNCTION-DECLARATION"] * 2
    assert all("aspatial" in message for _, message in refusals)


def test_recursion_shows_the_cycle() -> None:
    source = pure("{return: lift(x)}", name="drag") + pure("{return: drag(x)}", name="lift") + pure("{return: drag(x)}", name="user")
    only(World(source).refusals, "FUNCTION-RECURSION", "drag → lift → drag")


# --- Writes ---------------------------------------------------------------------------------


def helped(more: str, writes: str) -> str:
    move = {"parameters": "move: vector", "returns": "vector"}
    fall = writing(f"{{modify: speed, value: speed + 1.0}}{more}, {{return: 'move * 1.0'}}", writes=writes, name="fall", **move)
    return fall + writing("{let: falling, value: fall(move)}, {return: falling}", writes="speed", name="my_move", **move)


def test_a_helper_that_starts_writing_is_named_with_the_path_to_the_write() -> None:
    assert World(helped("", "speed"), *STATE).refusals == []
    grown = World(helped(", {modify: steps, value: '1'}", "speed, steps"), *STATE)
    only(grown.refusals, "FUNCTION-WRITES", "'my_move' writes 'steps'", "my_move → fall → steps")


@pytest.mark.parametrize(
    ("body", "writes", "parts"),
    [
        ("{modify: speed, value: '1.0'}", "speed, steps", ["lists 'steps' in writes, but nothing it runs writes it"]),
        ("{modify: speed, value: '1.0'}", "speed, speed", ["lists 'speed' twice"]),
        ("{modify: shared, value: '1.0'}", "shared", ["global scope", "acting agent's"]),
        ("{modify: total, value: '1.0'}", "total", ["computed by 'speed * 2.0'"]),
        ("{modify: fixed, value: '1.0'}", "fixed", ["denies the engine's writes"]),
        ("{modify: nowhere, value: '1.0'}", "nowhere", ["names no variable of the acting agent"]),
        ("{let: y, value: '1.0'}, {modify: y, value: '2.0'}", "y", ["its own parameter or local"]),
        ("{modify: steps, value: '1.5'}", "steps", ["stores a scalar in 'steps', declared int"]),
        ("{modify: done, value: '1'}", "done", ["stores a int in 'done', declared bool"]),
        ("{modify: gust, value: speed}", "gust", ["2 elements", "constant number"]),
        ("{modify: gust, value: wide}", "gust", ["vector of 3 floats", "2 elements"]),
        ("{modify: gust, value: cell}", "gust", ["element type"]),
        ("{modify: other, value: '3'}", "other", ["not provably an entity of this world"]),
    ],
)
def test_a_write_reaches_only_what_the_agent_may_store(body: str, writes: str, parts: list[str]) -> None:
    others = (
        agent("shared", scope="global"),
        agent("total", expression="speed * 2.0"),
        agent("fixed", writable_by=[]),
        agent("other", "agent_ref"),
    )
    world = World(writing(body, writes=writes), *STATE, *others)
    assert any(code == "FUNCTION-WRITES" and all(part in message for part in parts) for code, message in world.refusals), world.refusals


def test_a_writing_function_is_never_part_of_an_expression() -> None:
    source = writing("{modify: speed, value: '1.0'}, {return: speed}", writes="speed", returns="scalar")
    only(refused(World(source, *STATE), "act() > 0.0", TRANSITION_RULE), "FUNCTION-CALL", "calls 'act', which writes speed")
    nested = source + writing("{let: y, value: act() + 1.0}, {modify: speed, value: y}", writes="speed", name="outer")
    only(World(nested, *STATE).refusals, "FUNCTION-CALL", "which writes speed", "whole of a statement")


# --- Pure calls -----------------------------------------------------------------------------

WINDOW = (
    "- name: in_window\n"
    "  parameters: {phase: scalar, start: scalar, length: scalar, period: scalar}\n"
    "  returns: bool\n  writes: []\n"
    "  body: [{let: since, value: (phase - start + period) % period}, {return: since < length}]\n"
)
MATHS = (
    WINDOW
    + pure("{return: x + x}", name="double")
    + pure("{return: 'if done then x else -x'}", name="flip")
    + pure("{return: speed}", name="ignore")
    + pure("{return: x * speed + push(x)}", name="pull")
    + pure("{return: 'v * k + pair'}", name="push2", parameters="v: vector, k: scalar", returns="vector")
    + pure("{return: 'gather(v, n)'}", name="axis", parameters="v: vector, n: int")
    + pure("{return: 'x / 2.0'}", name="push")
)


@pytest.mark.parametrize(
    ("call", "written"),
    [
        ("in_window(speed, 6.0, 4.0, 24.0)", "(speed - 6.0 + 24.0) % 24.0 < 4.0"),
        ("in_window(speed, 22, 4, 24)", "(speed - 22.0 + 24.0) % 24.0 < 4.0"),
        ("double(speed * 3.0)", "speed * 3.0 + speed * 3.0"),
        ("double(double(speed))", "speed + speed + (speed + speed)"),
        ("flip(-2)", "if done then -2.0 else --2.0"),
        ("ignore(3.0) + 1.0", "speed + 1.0"),
        ("pull(speed)", "speed * speed + speed / 2.0"),
        ("push2(gust, 2)", "gust * 2.0 + pair"),
        ("push2(pair, speed)", "pair * speed + pair"),
        ("push2(vector(speed, 1.0), 0.5)", "vector(speed, 1.0) * 0.5 + pair"),
        ("push2(if done then gust else pair, 1.0)", "(if done then gust else pair) * 1.0 + pair"),
        ("axis(gust, 1)", "gather(gust, 1)"),
    ],
)
def test_a_call_is_the_same_expression_written_out(call: str, written: str) -> None:
    world = World(MATHS, *STATE)
    called, by_hand = check(world, call), check(world, written)
    assert (called.type, called.rows, called.reads) == (by_hand.type, by_hand.rows, by_hand.reads)
    assert identity(called) == identity(by_hand)
    assert called.written_as == written and by_hand.written_as is None


@pytest.mark.parametrize(
    ("call", "code", "parts"),
    [
        ("push2(speed, 1.0)", "FUNCTION-CALL", ["'push2'", "vector of 2 floats as 'v'", "got a scalar"]),
        ("push2(wide, 1.0)", "FUNCTION-CALL", ["vector of 2 floats as 'v'", "got a vector of 3 floats"]),
        ("push2(cell, 1.0)", "FUNCTION-CALL", ["vector of 2 floats as 'v'", "a vector of 2 ints"]),
        ("axis(gust, 1.0)", "FUNCTION-CALL", ["takes a int as 'n'", "got a scalar"]),
        ("double(done)", "FUNCTION-CALL", ["takes a scalar as 'x'", "got a bool"]),
        ("double(1.0, 2.0)", "FUNCTION-CALL", ["needs 1 argument(s), got 2", "double(x)"]),
        ("double(nowhere)", None, ["'nowhere' names no variable"]),
        ("ignore(nowhere)", None, ["'nowhere' names no variable"]),
        ("ignore(done + 1)", None, ["numeric"]),
        # The parameter hid the literal from the body's own check. The call shows it.
        ("axis(gust, 2)", "EXPRESSION-INDEX-RANGE", ["in function 'axis' at functions.yaml"]),
    ],
)
def test_a_wrong_call_is_refused_at_the_call(call: str, code: str | None, parts: list[str]) -> None:
    only(refused(World(MATHS, *STATE), call), code, *parts)


def test_a_body_that_needs_what_the_caller_lacks_is_refused_at_that_call() -> None:
    source = pure("{return: 'moving_average(speed, 3) * x'}", name="smooth")
    world = World(source, *STATE)
    check(world, "smooth(2.0)")
    only(refused(world, "smooth(2.0) > 0.0", TRANSITION_RULE), None, "calls 'moving_average'", "in function 'smooth' at functions.yaml")


def test_an_int_argument_is_stored_as_a_scalar() -> None:
    world = World(pure("{return: x + x}", name="double"), *STATE)
    called = check(world, "double(steps)")
    assert called.type == "float"
    assert called.written_as is not None and called.written_as.startswith("expression ")


def test_a_drawn_argument_is_drawn_once() -> None:
    world = World(MATHS, *STATE)
    called = check(world, "double(normal_dist(0.0, 1.0))")
    draws = [node for node in walk_nodes((called.ast,)) if isinstance(node, FunctionCall)]
    assert len(draws) == 1 and draws[0].reuse_count == 1
    # Two draws of equal text are two numbers, so this is another calculation.
    assert identity(called) != identity(check(world, "normal_dist(0.0, 1.0) + normal_dist(0.0, 1.0)"))
    again = check(world, "double(normal_dist(0.0, 1.0)) + double(normal_dist(0.0, 1.0))")
    assert len([node for node in walk_nodes((again.ast,)) if isinstance(node, FunctionCall)]) == 2


def operations(expr: Expr) -> int:
    return sum(isinstance(node, BinaryOp) for node in walk_nodes((expr.ast,)))


def test_nested_doublings_cost_one_operation_each() -> None:
    lets = "{let: d1, value: x + x}, " + "".join(f"{{let: d{n + 1}, value: d{n} + d{n}}}, " for n in range(1, 60))
    world = World(MATHS + pure(lets + "{return: d60}", name="sixty"), *STATE)
    assert operations(check(world, "double(double(double(double(double(double(double(double(speed))))))))")) == 8
    # Writing this one out would take 2^60 reads, so anything that walks the paths never returns.
    sixty = check(world, "sixty(speed) + sixty(speed)")
    assert operations(sixty) == 61
    assert identity(sixty) == identity(check(world, "double(sixty(speed))"))
    assert identity(sixty) != identity(check(world, "sixty(speed + 1.0) + sixty(speed)"))


def test_expansion_depth_is_bounded_before_it_is_built() -> None:
    chain = pure("{return: x + 1.0}", name="f0")
    chain += "".join(pure(f"{{return: f{n}(f{n}(x))}}", name=f"f{n + 1}") for n in range(20))
    refusals = World(chain, *STATE).refusals
    only(refusals, "EXPRESSION-DEPTH", "depth limit")


# --- Programs -------------------------------------------------------------------------------


def test_each_statement_sees_the_writes_before_it() -> None:
    source = writing(
        "{modify: speed, value: speed + 1.0}, {return: 'move + vector(0.0, speed)'}",
        writes="speed", name="fall", parameters="move: vector", returns="vector",
    )  # fmt: skip
    world = World(source, *STATE)
    result = world.run(world.program("fall"), {"speed": torch.tensor([0.0, 4.0])}, [torch.zeros(2, 2)])
    assert result.value.tolist() == [[0.0, 1.0], [0.0, 5.0]]
    assert result.written["speed"].tolist() == [1.0, 5.0]


def test_a_computed_variable_is_worked_out_again_after_a_write() -> None:
    source = writing("{let: old, value: total}, {modify: speed, value: '10.0'}, {return: total - old}", writes="speed", returns="scalar")
    world = World(source, *STATE, agent("total", expression="speed * 2.0"))
    program = world.program("act")
    assert program.reads == {"speed"}
    result = world.run(program, {"speed": torch.tensor([1.0, 2.0])})
    assert result.value.tolist() == [18.0, 16.0]


def test_a_helper_binds_its_arguments_once_at_the_call() -> None:
    source = writing(
        "{modify: speed, value: speed + by}, {modify: speed, value: speed + by}, {return: by}",
        writes="speed", name="raise", parameters="by: scalar", returns="scalar",
    ) + writing("{call: raise(speed)}, {let: by2, value: raise(1)}, {return: by2 + speed}", writes="speed", returns="scalar")  # fmt: skip
    world = World(source, *STATE)
    result = world.run(world.program("act"), {"speed": torch.tensor([2.0, 3.0])})
    # The first call adds the speed it was called with twice, not a speed it has already changed.
    assert result.written["speed"].tolist() == [8.0, 11.0]
    assert result.value.tolist() == [9.0, 12.0]


def test_a_masked_row_keeps_its_state_and_raises_nothing() -> None:
    source = writing(
        "{modify: speed, value: 1.0 / speed}, {modify: gust, value: '7.0'}, {return: speed}", writes="speed, gust", returns="scalar"
    )
    world = World(source, *STATE)
    program = world.program("act")
    state = {"speed": torch.tensor([0.0, 4.0, 0.0]), "gust": torch.zeros(3, 2)}
    before = {name: value.clone() for name, value in state.items()}
    result = world.run(program, state, mask=[False, True, False])
    assert result.written["speed"].tolist() == [0.0, 0.25, 0.0]
    assert result.written["gust"].tolist() == [[0.0, 0.0], [7.0, 7.0], [0.0, 0.0]]
    assert result.value.tolist() == [0.0, 0.25, 0.0]
    assert all(torch.equal(state[name], before[name]) for name in state)
    with pytest.raises(ExpressionDomainError, match=r"functions\[0\]\.body\[0\]\.value at functions\.yaml") as caught:
        world.run(program, state, mask=[False, True, True])
    assert caught.value.worlds == (2,)


def test_an_invalid_local_raises_only_where_it_is_used() -> None:
    source = writing(
        "{let: inverse, value: 1.0 / speed}, {modify: steps, value: steps + 1}, {return: 'if speed > 0.0 then inverse else 0.0'}",
        writes="steps", returns="scalar",
    )  # fmt: skip
    world = World(source, *STATE)
    state = {"speed": torch.tensor([0.0, 2.0]), "steps": torch.tensor([1, 1])}
    result = world.run(world.program("act"), state)
    assert result.value.tolist() == [0.0, 0.5] and result.written["steps"].tolist() == [2, 2]


@pytest.mark.parametrize("value", ["pair", "gust * 2.0", "vector(speed, 1.0)", "if done then pair else gust", "where(done, gust, pair)"])
@pytest.mark.parametrize("target", ["gust", "pair"])
def test_a_live_vector_is_stored_by_width_and_element_type(value: str, target: str) -> None:
    source = writing(f"{{let: v, value: '{value}'}}, {{modify: {target}, value: v}}, {{return: v}}", writes=target, returns="vector")
    world = World(source, *STATE)
    state = {
        "gust": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        "pair": torch.tensor([[5.0, 6.0], [7.0, 8.0]]),
        "speed": torch.tensor([9.0, 10.0]),
        "done": torch.tensor([True, False]),
    }
    result = world.run(world.program("act"), state)
    assert torch.equal(result.written[target], result.value)
    assert result.written[target].shape == (2, 2) and result.written[target].dtype == torch.float32


def test_an_integer_vector_is_stored_exactly() -> None:
    world = World(writing("{modify: cell, value: cell + cell}", writes="cell"), *STATE)
    big = 2**60 + 1
    result = world.run(world.program("act"), {"cell": torch.tensor([[big, 1]])})
    assert result.written["cell"].tolist() == [[2 * big, 2]]


def test_bounds_and_int_storage_are_left_to_one_commit() -> None:
    source = writing(
        "{modify: speed, value: steps}, {modify: speed, value: speed + 5.0}, {modify: speed, value: speed - 4.5}", writes="speed"
    )
    world = World(source, STEPS, agent("speed", bounds=[0.0, 1.0]))
    result = world.run(world.program("act"), {"steps": torch.tensor([1]), "speed": torch.tensor([0.0])})
    assert result.written["speed"].dtype == torch.float32
    assert result.written["speed"].tolist() == [1.5]


def test_a_program_is_its_steps_and_not_its_names() -> None:
    body = "{{let: {a}, value: speed * 2.0}}, {{modify: speed, value: '{a} + {a}'}}, {{return: {a}}}"
    one = World(writing(body.format(a="first"), writes="speed", returns="scalar"), *STATE).program("act")
    two = World(writing(body.format(a="second"), writes="speed", returns="scalar", name="other"), *STATE).program("other")
    three = World(writing(body.format(a="third").replace("2.0", "3.0"), writes="speed", returns="scalar"), *STATE).program("act")
    assert one == two and identity(one) == identity(two)
    assert identity(one) != identity(three)


def test_a_helper_and_the_same_statements_in_place_are_one_program() -> None:
    helped = writing("{modify: speed, value: speed + by * 2.0}", writes="speed", name="push", parameters="by: scalar")
    helped += writing("{call: push(steps * 0.5)}, {return: double(speed)}", writes="speed", returns="scalar")
    helped += pure("{return: x + x}", name="double")
    in_place = writing(
        "{let: by, value: steps * 0.5}, {modify: speed, value: speed + by * 2.0}, {return: speed + speed}", writes="speed", returns="scalar"
    )
    assert identity(World(helped, *STATE).program("act")) == identity(World(in_place, *STATE).program("act"))


def test_a_program_tells_its_caller_what_it_needs() -> None:
    source = pure("{return: move}", name="standard", parameters="move: vector", returns="vector")
    source += writing(
        "{modify: steps, value: 'steps + 1'}, {return: 'move'}", writes="steps", name="count", parameters="move: vector", returns="vector"
    )
    source += writing("{modify: speed, value: 'distance(self.position, vector(0.0, 0.0))'}", writes="speed", name="measure")
    world = World(source, *STATE)
    assert world.refusals == [] or "position" in str(world.refusals)
    standard = world.library.lower("standard", context=AGENT_EXPRESSION, namespace=world.namespace, sources={})
    assert standard.returned_input == 0 and standard.writes == () and standard.reads == frozenset()
    assert REQUIRES_POSITIONS not in standard.requires


def test_adding_an_unused_local_changes_nothing() -> None:
    plain = World(writing("{modify: speed, value: '1.0'}", writes="speed"), *STATE).program("act")
    padded = World(writing("{let: idle, value: 1.0 / speed}, {modify: speed, value: '1.0'}", writes="speed"), *STATE).program("act")
    assert identity(plain) == identity(padded)


def test_the_steps_of_a_program_are_bounded_before_they_are_built() -> None:
    source = writing("{modify: speed, value: speed + 1.0}", writes="speed", name="f0")
    source += "".join(writing(f"{{call: f{n}()}}, {{call: f{n}()}}", writes="speed", name=f"f{n + 1}") for n in range(40))
    world = World(source, SPEED)
    assert len(world.program("f8").steps) == 256
    with pytest.raises(ExpressionCheckError, match="does more than 4096 steps"):
        world.program("f40")


def test_worlds_do_not_affect_each_other_and_scaling_by_one_keeps_every_bit() -> None:
    source = writing(
        "{modify: gust, value: move * 1.0}, {return: move + gust * speed}", writes="gust", parameters="move: vector", returns="vector"
    )
    world = World(source, *STATE)
    program = world.program("act")
    move = torch.tensor([[-0.0, 1e-45], [3.0000002, -7.5], [1.0, 2.0]])
    state = {"gust": torch.zeros(3, 2), "speed": torch.tensor([0.1, 0.2, 0.3])}
    first = world.run(program, state, [move])
    assert first.written["gust"].numpy().tobytes() == move.numpy().tobytes()
    changed = world.run(program, {**state, "speed": torch.tensor([9.0, 0.2, 0.3])}, [torch.cat([move[:1] + 5.0, move[1:]])])
    assert torch.equal(changed.value[1:], first.value[1:]) and not torch.equal(changed.value[0], first.value[0])
    alone = world.run(program, {name: value[1:2] for name, value in state.items()}, [move[1:2]])
    assert torch.equal(alone.value, first.value[1:2])


@pytest.mark.parametrize(("value", "parts"), [("move + wide", ["width"]), ("move * gust", ["vector"]), ("move + 1.0", ["vector"])])
def test_vector_arithmetic_keeps_its_own_refusals_inside_a_body(value: str, parts: list[str]) -> None:
    source = pure(f"{{return: '{value}'}}", parameters="move: vector", returns="vector")
    ((code, message),) = World(source, *STATE).refusals
    assert code.startswith("EXPRESSION-VECTOR-") and all(part in message for part in parts), (code, message)
