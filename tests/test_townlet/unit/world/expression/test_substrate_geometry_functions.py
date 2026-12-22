"""The affordance geometry functions measure with the substrate; the new functions refuse what they cannot read.

`distance_to_affordance`, `in_range` and `direction_to_affordance` take the level
substrate's declared metric and boundary (toroidal on `wrap`, world units on a continuous
substrate). A distance reading may name another metric. `completed`, `interacted` and `fraction` are checked at
compile like every other function. An affordance the level does not deploy has no position,
so `distance_to_affordance` and `direction_to_affordance` need a fallback there, while `in_range`,
`completed` and `interacted` read it as never true; `fraction` of an unbounded value refuses.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from tests.test_townlet.helpers.expression import expression_context
from townlet.substrate.base import combine_metric
from townlet.substrate.continuous import Continuous2DSubstrate
from townlet.substrate.grid2d import Grid2DSubstrate
from townlet.substrate.gridnd import GridNDSubstrate
from townlet.vfs.namespace import AGENT_EXPRESSION, GLOBAL_EXPRESSION, TERMINAL_PREDICATE, Namespace
from townlet.world.affordance_layout import AffordanceLayout
from townlet.world.expression.checked import ExpressionCheckError, Origin, check_expr
from townlet.world.expression.context import ExecutionContext
from townlet.world.expression.domain import ExpressionDomainError
from townlet.world.expression.evaluator import Evaluator
from townlet.world.expression.frame import Frame
from townlet.world.expression.functions import REQUIRES_INTERACTIONS, FunctionFacts
from townlet.world.expression.parser import ExpressionParser

PARSER = ExpressionParser()


def _grid(boundary: str, metric: str) -> Grid2DSubstrate:
    return Grid2DSubstrate(8, 8, (boundary, boundary), metric, "square", False, blocked=())


def _continuous(boundary: str) -> Continuous2DSubstrate:
    return Continuous2DSubstrate(0.0, 10.0, 0.0, 10.0, boundary, 0.5, 0.5, {"num_directions": 8, "num_magnitudes": 1}, "euclidean")


def _evaluate(source: str, substrate, agents: list[list[float]], target: list[float]) -> torch.Tensor:
    positions = torch.tensor(agents, dtype=torch.float32)
    frame = Frame(positions.shape[0], ())
    layout = AffordanceLayout(torch.tensor([target], dtype=torch.float32).expand(positions.shape[0], 1, len(target)).clone(), {"A": 0})
    context = ExecutionContext(
        frame,
        {},
        torch.device("cpu"),
        positions,
        layout,
        None,
        None,
        None,
        substrate=substrate,
        day_length=None,
        variable_bounds=None,
        interactions=None,
        collection_read=None,
    )
    return Evaluator(frame, context).settled(PARSER.parse(source))


def test_distance_wraps_across_the_seam() -> None:
    # (0, 0) and (7, 0) are one cell apart across the seam of an 8-wide wrap axis.
    assert _evaluate('distance_to_affordance("A")', _grid("wrap", "manhattan"), [[0, 0], [6, 0]], [7, 0]).tolist() == [1.0, 1.0]
    assert _evaluate('distance_to_affordance("A")', _grid("clamp", "manhattan"), [[0, 0], [6, 0]], [7, 0]).tolist() == [7.0, 1.0]


def test_sparse_grid_seam_keeps_the_last_cell_distinct() -> None:
    width = 2**24 + 1
    grid = Grid2DSubstrate(width, 2, ("wrap", "clamp"), "manhattan", "square", False, blocked=())
    start = torch.tensor([[0, 0]])
    target = torch.tensor([[width - 1, 0]])
    assert grid.displacement(start, target).tolist() == [[-1, 0]]
    assert grid.compute_distance(start, target).item() == 1


def test_distance_uses_the_declared_metric() -> None:
    agents, target = [[0, 0], [1, 1]], [3, 4]
    assert _evaluate('distance_to_affordance("A")', _grid("clamp", "chebyshev"), agents, target).tolist() == [4.0, 3.0]
    assert _evaluate('distance_to_affordance("A")', _grid("clamp", "manhattan"), agents, target).tolist() == [7.0, 5.0]
    euclidean = _evaluate('distance_to_affordance("A")', _grid("clamp", "euclidean"), agents, target)
    assert torch.equal(euclidean, torch.tensor([5.0, 13.0**0.5]))


def test_distance_on_a_continuous_substrate_is_in_world_units() -> None:
    agents, target = [[0.5, 5.0], [4.0, 1.0]], [9.5, 5.0]
    clamped = _evaluate('distance_to_affordance("A")', _continuous("clamp"), agents, target)
    assert torch.allclose(clamped, torch.tensor([9.0, (5.5**2 + 4.0**2) ** 0.5]))
    wrapped = _evaluate('distance_to_affordance("A")', _continuous("wrap"), agents, target)
    assert torch.allclose(wrapped, torch.tensor([1.0, (4.5**2 + 4.0**2) ** 0.5]))


def test_in_range_and_direction_wrap() -> None:
    wrap, clamp = _grid("wrap", "manhattan"), _grid("clamp", "manhattan")
    agents, target = [[0, 0], [4, 0]], [7, 0]
    assert _evaluate('in_range("A", 1.0)', wrap, agents, target).tolist() == [True, False]
    assert _evaluate('in_range("A", 1.0)', clamp, agents, target).tolist() == [False, False]
    # From (0, 0) the shortest way to (7, 0) is one step backwards across the seam.
    assert _evaluate('direction_to_affordance("A")', wrap, agents, target).tolist() == [[-1.0, 0.0], [1.0, 0.0]]
    assert _evaluate('direction_to_affordance("A")', clamp, agents, target).tolist() == [[1.0, 0.0], [1.0, 0.0]]
    assert _evaluate('direction_to_affordance("A")', wrap, [[7, 0]], target).tolist() == [[0.0, 0.0]]


def test_direction_preserves_every_axis_on_a_hypercube() -> None:
    substrate = GridNDSubstrate([8] * 4, ("clamp",) * 4, "manhattan", "hypercube", blocked=())
    agents, target = [[0, 0, 0, 0], [0, 0, 0, 2]], [0, 0, 0, 1]
    measured = _evaluate('direction_to_affordance("A", one_hot(1, 4))', substrate, agents, target)
    fallback = _evaluate('direction_to_affordance("B", one_hot(1, 4))', substrate, agents, target)
    assert measured.tolist() == [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, -1.0]]
    assert fallback.tolist() == [[0.0, 1.0, 0.0, 0.0]] * 2


def _measurements() -> Evaluator:
    # Deliberately as many worlds as axes. A world scalar must never double as a vector.
    frame = Frame(2, ())
    context = expression_context(
        frame,
        bars={},
        temporal={},
        vfs={"cost": torch.tensor([16777217, -9]), "heading": torch.tensor([[2, 3], [-4, 16777217]]), "i": torch.tensor([0, 2])},
        agent_positions=torch.tensor([[0, 0], [1, 1]]),
        affordance_layout=AffordanceLayout(torch.tensor([[[7, 0]], [[1, 1]]]), {"A": 0}),
        substrate=_grid("wrap", "manhattan"),
        rng=torch.Generator().manual_seed(47),
    )
    return Evaluator(frame, context)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ('distance_to_affordance("B", -5)', [-5.0, -5.0]),
        ('distance_to_affordance("B", cost)', [16777216.0, -9.0]),
        ('direction_to_affordance("B", heading)', [[2.0, 3.0], [-4.0, 16777216.0]]),
        ('direction_to_affordance("B", one_hot(1, 2))', [[0.0, 1.0], [0.0, 1.0]]),
        ('distance_to_affordance("A", gather(heading, i))', [1.0, 0.0]),
        ('direction_to_affordance("A", one_hot(i, 2))', [[-1.0, 0.0], [0.0, 0.0]]),
    ],
)
def test_measurements_select_float32_values_per_world_and_discard_unused_domain_errors(source: str, expected: list) -> None:
    result = _measurements().settled(PARSER.parse(source))
    assert result.dtype == torch.float32
    assert result.tolist() == expected


@pytest.mark.parametrize("source", ['distance_to_affordance("B", gather(heading, i))', 'direction_to_affordance("B", one_hot(i, 2))'])
def test_missing_position_selects_only_its_fallbacks_bad_world(source: str) -> None:
    with pytest.raises(ExpressionDomainError) as exc:
        _measurements().settled(PARSER.parse(source))
    assert exc.value.worlds == (1,)


def test_unselected_fallback_still_draws_once_per_world() -> None:
    evaluator = _measurements()
    reference = torch.Generator().manual_seed(47)
    assert evaluator.settled(PARSER.parse('distance_to_affordance("A", uniform(0.0, 1.0))')).tolist() == [1.0, 0.0]
    torch.rand(2, generator=reference)
    result = evaluator.settled(PARSER.parse('distance_to_affordance("B", uniform(0.0, 1.0))'))
    assert torch.equal(result, torch.rand(2, generator=reference))


@pytest.mark.parametrize("name", ["A", "B"])
def test_dynamic_direction_fallback_width_is_checked_even_when_unselected(name: str) -> None:
    with pytest.raises(ValueError, match="width"):
        _measurements().settled(PARSER.parse(f'direction_to_affordance("{name}", one_hot(0, 3))'))


# --- compile refusals ---------------------------------------------------------------------------

FACTS = FunctionFacts(
    item_bounds={},
    position_rank=2,
    affordances=frozenset({"A", "B"}),
    deployed={"L0": frozenset({"A"})},
    day_lengths={"L0": None},
    bounds={"energy": (0.0, 1.0)},
)


def _namespace(facts: FunctionFacts = FACTS) -> Namespace:
    return Namespace(
        variables=[("score", "agent", "scalar", ()), ("level", "global", "scalar", ()), ("energy", "agent", "scalar", ())],
        item_profiles={},
    ).with_function_facts(facts)


def _refusal(source: str, context=AGENT_EXPRESSION, facts: FunctionFacts = FACTS) -> ExpressionCheckError:
    with pytest.raises(ExpressionCheckError) as exc:
        check_expr(source, Origin.synthetic("variables.yaml", "declarations[0].expression"), context, _namespace(facts))
    return exc.value


@pytest.mark.parametrize(
    "source",
    ['in_range("A", 1.0, "manhattan")', 'direction_to_affordance("A", "chebyshev")'],
)
def test_a_metric_argument_is_refused_at_its_origin(source: str) -> None:
    error = _refusal(source)
    assert all(message.startswith("declarations[0].expression: ") for _, message in error.problems)
    assert any("measures with the substrate's declared distance metric" in message for _, message in error.problems), error


def test_metric_selection_keeps_undeployed_fallback_and_validates_literal() -> None:
    assert "EXPRESSION-AFFORDANCE-UNDEPLOYED" in {code for code, _ in _refusal('distance_to_affordance("B", "euclidean")').problems}
    assert "metric" in str(_refusal('distance_to_affordance("A", "unknown")'))
    assert "fallback" in str(_refusal('distance_to_affordance("B", "euclidean", true)'))
    source = 'distance_to_affordance("B", "euclidean", -1)'
    assert check_expr(source, Origin.synthetic("v", "p"), AGENT_EXPRESSION, _namespace()).type == "float"
    assert _measurements().settled(PARSER.parse(source)).tolist() == [-1, -1]
    assert _evaluate('distance_to_affordance("A", "chebyshev")', _continuous("wrap"), [[0, 0]], [7, 4]).tolist() == [4]


@pytest.mark.parametrize("source", ["fraction(score)", "fraction(0.5)", "fraction(energy + 1.0)"])
def test_fraction_of_anything_but_a_bounded_variable_is_refused(source: str) -> None:
    error = _refusal(source)
    assert "EXPRESSION-FRACTION-UNBOUNDED" in {code for code, _ in error.problems}, error


def test_fraction_of_a_bounded_variable_checks_where_the_variable_is_read() -> None:
    expr = check_expr("fraction(energy)", Origin.synthetic("v", "p"), AGENT_EXPRESSION, _namespace())
    assert expr.type == "float"
    # A meter is agent state: a global expression reading it widens scope, fraction or not.
    with pytest.raises(ExpressionCheckError, match="a global expression cannot widen to per-agent state"):
        check_expr("fraction(energy)", Origin.synthetic("v", "p"), GLOBAL_EXPRESSION, _namespace())


@pytest.mark.parametrize("source", ['distance_to_affordance("B")', 'direction_to_affordance("B")'])
def test_a_measuring_affordance_function_refuses_an_undeployed_affordance(source: str) -> None:
    error = _refusal(source)
    assert "EXPRESSION-AFFORDANCE-UNDEPLOYED" in {code for code, _ in error.problems}, error


@pytest.mark.parametrize(
    "source",
    [
        'distance_to_affordance("B", true)',
        'distance_to_affordance("A", one_hot(0, 2))',
        'direction_to_affordance("A", energy)',
        'direction_to_affordance("B", 0)',
    ],
)
def test_a_fallback_has_to_match_the_measured_quantity(source: str) -> None:
    error = _refusal(source)
    assert any("fallback" in message for _, message in error.problems), error


@pytest.mark.parametrize("name", ["A", "B"])
def test_fallback_width_is_checked_against_the_substrate_and_passed_to_consumers(name: str) -> None:
    facts = replace(FACTS, position_rank=3)
    source = f'direction_to_affordance("{name}", one_hot(0, 3))'
    expr = check_expr(f"gather({source}, 2)", Origin.synthetic("v", "p"), AGENT_EXPRESSION, _namespace(facts))
    assert expr.type == "float"
    error = _refusal(f"gather({source}, 3)", facts=facts)
    assert {code for code, _ in error.problems} == {"EXPRESSION-INDEX-RANGE"}
    error = _refusal(source)
    assert {code for code, _ in error.problems} == {"EXPRESSION-VECTOR-WIDTH"}
    error = _refusal(source, facts=replace(facts, position_rank=0))
    assert {code for code, _ in error.problems} == {"EXPRESSION-POSITION-ASPATIAL"}


def test_direction_width_uses_all_position_axes_and_aspatial_has_no_width() -> None:
    facts = replace(FACTS, position_rank=3)
    source = 'gather(normalize(direction_to_affordance("A")), 2)'
    assert check_expr(source, Origin.synthetic("v", "p"), AGENT_EXPRESSION, _namespace(facts)).type == "float"
    error = _refusal('gather(direction_to_affordance("A"), 3)', facts=facts)
    assert {code for code, _ in error.problems} == {"EXPRESSION-INDEX-RANGE"}
    error = _refusal(source, facts=replace(FACTS, position_rank=0))
    assert {code for code, _ in error.problems} == {"EXPRESSION-POSITION-ASPATIAL"}


@pytest.mark.parametrize("source", ['in_range("B", 1.0)', 'completed("B")', 'interacted("B")'])
def test_a_predicate_affordance_function_accepts_an_undeployed_affordance(source: str) -> None:
    """The level deploys no B, so nothing is in range of it and nobody interacts with it: the call reads false."""
    assert check_expr(source, Origin.synthetic("v", "p"), AGENT_EXPRESSION, _namespace()).type == "bool"


@pytest.mark.parametrize(
    "source",
    [
        'in_range("Z", 1.0)',
        'completed("Z")',
        'interacted("Z")',
        'interaction_progress("Z")',
        'distance_to_affordance("Z")',
        'distance_to_affordance("Z", -1)',
        'direction_to_affordance("Z", one_hot(1, 2))',
    ],
)
def test_each_affordance_function_refuses_an_affordance_the_pack_never_declares(source: str) -> None:
    error = _refusal(source)
    assert "EXPRESSION-AFFORDANCE-UNKNOWN" in {code for code, _ in error.problems}, error


@pytest.mark.parametrize("source", ['completed("B")', 'interacted("B")'])
def test_interaction_functions_accept_an_undeployed_affordance_on_an_aspatial_substrate(source: str) -> None:
    aspatial = FunctionFacts(
        item_bounds={},
        day_lengths=FACTS.day_lengths,
        position_rank=0,
        affordances=FACTS.affordances,
        deployed=FACTS.deployed,
        bounds={},
    )
    assert check_expr(source, Origin.synthetic("v", "p"), AGENT_EXPRESSION, _namespace(aspatial)).type == "bool"
    check_expr('completed("A")', Origin.synthetic("v", "p"), AGENT_EXPRESSION, _namespace(aspatial))
    assert check_expr('interaction_progress("B")', Origin.synthetic("v", "p"), AGENT_EXPRESSION, _namespace(aspatial)).type == "float"


@pytest.mark.parametrize("context", [GLOBAL_EXPRESSION, TERMINAL_PREDICATE])
def test_only_an_agent_expression_reads_this_steps_interactions(context) -> None:
    assert REQUIRES_INTERACTIONS not in context.carries
    error = _refusal('interacted("A")', context=context)
    assert any("this step's interactions on the context" in message for _, message in error.problems), error


@pytest.mark.parametrize("boundary", ["clamp", "wrap"])
@pytest.mark.parametrize("make", [lambda b: _grid(b, "chebyshev"), lambda b: _grid(b, "euclidean"), _continuous])
def test_displacement_measures_to_the_substrate_distance(make, boundary: str) -> None:
    """The direction's displacement and the distance are one geometry: its declared-metric length is the distance."""
    substrate = make(boundary)
    generator = torch.Generator().manual_seed(5)
    origin = torch.randint(0, 8, (32, 2), generator=generator).float()
    target = torch.randint(0, 8, (32, 2), generator=generator).float()
    lengths = combine_metric(substrate.displacement(origin, target).abs(), substrate.distance_metric)
    assert torch.allclose(lengths, substrate.compute_distance(origin, target))
