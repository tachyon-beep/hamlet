import torch

from tests.test_townlet.helpers.expression import evaluate_profile
from townlet.vfs.evaluator import VFSEvaluator
from townlet.vfs.profiles import CompiledGlobalProfile, CompiledVariable
from townlet.world.affordance_layout import AffordanceLayout
from townlet.world.expression import ExpressionParser


def _profile(expr: str, name: str = "var", var_type: str = "float") -> CompiledGlobalProfile:
    ast = ExpressionParser().parse(expr)
    var = CompiledVariable(
        readable_by=("engine", "agent"),
        writable_by=("engine",),
        name=name,
        lifetime="episode",
        type=var_type,
        exposed_to=("agent",),
        expression=expr,
        ast=ast,
    )
    return CompiledGlobalProfile(variables=[var], dependencies={name: ()})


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
    )
    assert torch.equal(res_range["in_range"], torch.tensor([True, True]))


def test_direction_and_metric_euclidean_use_the_world_row():
    profile = _profile('direction_to_affordance("Target")', name="dir")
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
    )

    assert torch.equal(res["dir"], torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]))

    profile_euclid = _profile('distance_to_affordance("Target", "euclidean")', name="dist_e")
    res_e = evaluate_profile(
        evaluator,
        profile_euclid,
        bars={},
        vfs_state={},
        marks=set(profile_euclid.dependencies),
        device=torch.device("cpu"),
        agent_positions=agent_pos,
        affordance_layout=affordances,
    )
    assert torch.equal(res_e["dist_e"], torch.tensor([2.0, 2.0, 0.0]))


def test_empty_affordance_returns_inf_false_zero_dir():
    evaluator = VFSEvaluator(history_spec=None)
    agent_pos = torch.tensor([[0.0, 0.0]])

    dist_profile = _profile('distance_to_affordance("None")', name="dist")
    res_d = evaluate_profile(
        evaluator,
        dist_profile,
        bars={},
        vfs_state={},
        marks=set(dist_profile.dependencies),
        device=torch.device("cpu"),
        agent_positions=agent_pos,
    )
    assert torch.isinf(res_d["dist"]).all()

    dir_profile = _profile('direction_to_affordance("None")', name="dir")
    res_dir = evaluate_profile(
        evaluator,
        dir_profile,
        bars={},
        vfs_state={},
        marks=set(dir_profile.dependencies),
        device=torch.device("cpu"),
        agent_positions=agent_pos,
    )
    assert torch.allclose(res_dir["dir"], torch.zeros_like(agent_pos))


def test_invalid_metric_raises():
    evaluator = VFSEvaluator(history_spec=None)
    agent_pos = torch.tensor([[0.0, 0.0]])
    affordances = AffordanceLayout(torch.tensor([[[0.0, 0.0]]]), {"Fridge": 0})

    profile = _profile('distance_to_affordance("Fridge", "chebyshev")', name="dist")
    try:
        evaluate_profile(
            evaluator,
            profile,
            bars={},
            vfs_state={},
            marks=set(profile.dependencies),
            device=torch.device("cpu"),
            agent_positions=agent_pos,
            affordance_layout=affordances,
        )
    except ValueError:
        return
    assert False, "Expected ValueError for invalid metric"
