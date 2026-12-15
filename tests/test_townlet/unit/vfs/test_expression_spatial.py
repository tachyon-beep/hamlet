import pytest
import torch

from tests.test_townlet.helpers.expression import evaluate_profile
from townlet.substrate.grid2d import Grid2DSubstrate
from townlet.vfs.evaluator import VFSEvaluator
from townlet.vfs.namespace import ACTION_PREDICATE, SPAWN_PREDICATE, TERMINAL_PREDICATE, TRANSITION_WRITE
from townlet.vfs.profiles import CompiledGlobalProfile, CompiledVariable
from townlet.world.affordance_layout import AffordanceLayout
from townlet.world.expression import ExpressionParser
from townlet.world.expression.functions import REQUIRES_POSITIONS, unserved_requirement


def _profile(expr: str, name: str = "var", var_type: str = "float") -> CompiledGlobalProfile:
    ast = ExpressionParser().parse(expr)
    var = CompiledVariable(
        bounds=None,
        readable_by=("engine", "agent"),
        writable_by=("engine",),
        name=name,
        lifetime="episode",
        type=var_type,
        exposed_to=("agent",),
        expression=expr,
        ast=ast,
        dims=2 if var_type == "vecNf" else None,
    )
    return CompiledGlobalProfile(variables=[var], dependencies={name: ()})


def _grid(metric: str) -> Grid2DSubstrate:
    return Grid2DSubstrate(8, 8, ("clamp", "clamp"), metric, "square", False, blocked=())


def test_distance_and_in_range_static_affordance():
    profile = _profile('distance_to_affordance("Fridge")', name="dist")
    evaluator = VFSEvaluator(history_spec=None)

    agent_pos = torch.tensor([[0.0, 0.0], [2.0, 0.0]])
    affordances = AffordanceLayout(torch.tensor([[[1.0, 0.0]], [[1.0, 0.0]]]), {"Fridge": 0})

    res = evaluate_profile(
        evaluator,
        profile,
        bars={},
        vfs_state={},
        marks=set(profile.dependencies),
        device=torch.device("cpu"),
        agent_positions=agent_pos,
        affordance_layout=affordances,
        substrate=_grid("manhattan"),
    )

    assert torch.allclose(res["dist"], torch.tensor([1.0, 1.0]))

    profile_range = _profile('in_range("Fridge", 1.0)', name="in_range", var_type="bool")
    res_range = evaluate_profile(
        evaluator,
        profile_range,
        bars={},
        vfs_state={},
        marks=set(profile_range.dependencies),
        device=torch.device("cpu"),
        agent_positions=agent_pos,
        affordance_layout=affordances,
        substrate=_grid("manhattan"),
    )
    assert torch.equal(res_range["in_range"], torch.tensor([True, True]))


def test_direction_and_the_substrate_metric_use_the_world_row():
    profile = _profile('direction_to_affordance("Target")', name="dir", var_type="vecNf")
    evaluator = VFSEvaluator(history_spec=None)

    agent_pos = torch.tensor([[0.0, 0.0], [2.0, 0.0], [1.0, 1.0]])
    affordances = AffordanceLayout(torch.tensor([[[2.0, 0.0]], [[2.0, 2.0]], [[1.0, 1.0]]]), {"Target": 0})

    res = evaluate_profile(
        evaluator,
        profile,
        bars={},
        vfs_state={},
        marks=set(profile.dependencies),
        device=torch.device("cpu"),
        agent_positions=agent_pos,
        affordance_layout=affordances,
        substrate=_grid("manhattan"),
    )

    assert torch.equal(res["dir"], torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]))

    profile_euclid = _profile('distance_to_affordance("Target")', name="dist_e")
    res_e = evaluate_profile(
        evaluator,
        profile_euclid,
        bars={},
        vfs_state={},
        marks=set(profile_euclid.dependencies),
        device=torch.device("cpu"),
        agent_positions=agent_pos,
        affordance_layout=affordances,
        substrate=_grid("euclidean"),
    )
    assert torch.equal(res_e["dist_e"], torch.tensor([2.0, 2.0, 0.0]))


_POSITION_CALLS = (
    ('distance_to_affordance("Fridge")', "float"),
    ('in_range("Fridge", 1.0)', "bool"),
    ('direction_to_affordance("Fridge")', "vecNf"),
)


def _evaluate(expr: str, var_type: str, **spatial):
    profile = _profile(expr, name="probe", var_type=var_type)
    return evaluate_profile(
        VFSEvaluator(history_spec=None),
        profile,
        bars={},
        vfs_state={},
        marks=set(profile.dependencies),
        device=torch.device("cpu"),
        **spatial,
    )


@pytest.mark.parametrize(
    ("expr", "var_type"),
    (*_POSITION_CALLS, ('distance_to_affordance("Fridge", -1)', "float"), ('direction_to_affordance("Fridge", one_hot(1, 2))', "vecNf")),
)
@pytest.mark.parametrize("missing", ["agent_positions", "affordance_layout", "substrate"])
def test_a_position_function_without_its_inputs_raises_naming_the_function(expr: str, var_type: str, missing: str) -> None:
    """No infinity, false or zero vector stands in for a missing input: the compiler admits a
    position function only where its site serves all three, so a miss is an engine defect."""
    spatial = {
        "agent_positions": torch.tensor([[0.0, 0.0]]),
        "affordance_layout": AffordanceLayout(torch.tensor([[[1.0, 0.0]]]), {"Fridge": 0}),
        "substrate": _grid("manhattan"),
    }
    spatial[missing] = None
    label = {"agent_positions": "agent positions", "affordance_layout": "affordance layout", "substrate": "substrate"}[missing]
    function = expr.split("(")[0]
    with pytest.raises(RuntimeError, match=rf"'{function}' was evaluated without the {label}"):
        _evaluate(expr, var_type, **spatial)


@pytest.mark.parametrize(("expr", "var_type"), [call for call in _POSITION_CALLS if not call[0].startswith("in_range")])
def test_an_affordance_outside_the_layout_raises_naming_the_function(expr: str, var_type: str) -> None:
    """The compiler refuses a measure to an affordance the level does not deploy
    (EXPRESSION-AFFORDANCE-UNDEPLOYED, test_substrate_geometry_functions.py); at run time the
    layout holds every deployed one."""
    function = expr.split("(")[0]
    with pytest.raises(RuntimeError, match=rf"'{function}' names affordance 'Fridge', which is not in the level's affordance layout"):
        _evaluate(
            expr,
            var_type,
            agent_positions=torch.tensor([[0.0, 0.0]]),
            affordance_layout=AffordanceLayout(torch.tensor([[[1.0, 0.0]]]), {"Sink": 0}),
            substrate=_grid("manhattan"),
        )


def test_in_range_of_an_affordance_outside_the_layout_reads_false() -> None:
    """The level deploys no Fridge, so no agent is in range of one (the compiler admits the call)."""
    result = _evaluate(
        'in_range("Fridge", 1.0)',
        "bool",
        agent_positions=torch.tensor([[0.0, 0.0], [1.0, 0.0]]),
        affordance_layout=AffordanceLayout(torch.tensor([[[1.0, 0.0]], [[1.0, 0.0]]]), {"Sink": 0}),
        substrate=_grid("manhattan"),
    )
    assert result["probe"].tolist() == [False, False]


@pytest.mark.parametrize("context", [TERMINAL_PREDICATE, ACTION_PREDICATE, SPAWN_PREDICATE, TRANSITION_WRITE])
@pytest.mark.parametrize(("expr", "var_type"), _POSITION_CALLS)
def test_a_site_that_serves_no_positions_refuses_a_position_function(context, expr: str, var_type: str) -> None:
    """The compile half of the same fact: a site whose read context does not carry positions
    refuses the call, so it never reaches the raise above."""
    refusal = unserved_requirement(ExpressionParser().parse(expr), context.carries)
    assert refusal is not None and refusal.startswith(f"'{expr.split('(')[0]}', which needs {REQUIRES_POSITIONS}")
