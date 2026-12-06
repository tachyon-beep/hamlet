import torch

from tests.test_townlet.helpers.expression import evaluate_profile
from townlet.vfs.evaluator import VFSEvaluator
from townlet.vfs.profiles import CompiledGlobalProfile, CompiledVariable
from townlet.world.expression import ExpressionParser


def _profile(expr: str, name: str = "var") -> CompiledGlobalProfile:
    ast = ExpressionParser().parse(expr)
    var = CompiledVariable(
        readable_by=("engine", "agent"),
        writable_by=("engine",),
        name=name,
        lifetime="episode",
        type="float",
        exposed_to=("agent",),
        expression=expr,
        ast=ast,
    )
    return CompiledGlobalProfile(variables=[var], dependencies={name: ()})


def test_perlin_seed_determinism():
    profile = _profile("perlin_noise(bar.x, bar.y, 42)", name="noise")
    evaluator = VFSEvaluator(history_spec=None)
    bars = {"x": torch.tensor([0.1, 0.5]), "y": torch.tensor([0.2, 0.6])}
    out1 = evaluate_profile(
        evaluator,
        profile,
        bars,
        {},
        marks=set(profile.dependencies),
        device=torch.device("cpu"),
        agent_positions=None,
    )
    out2 = evaluate_profile(
        evaluator,
        profile,
        bars,
        {},
        marks=set(profile.dependencies),
        device=torch.device("cpu"),
        agent_positions=None,
    )
    assert torch.allclose(out1["noise"], out2["noise"])


def test_perlin_smoothness_neighbors_close():
    profile = _profile("perlin_noise(bar.x, bar.y, 0)", name="noise")
    evaluator = VFSEvaluator(history_spec=None)
    base = torch.tensor([0.0, 0.0])
    delta = torch.tensor([0.05, 0.05])
    bars_a = {"x": base[:1], "y": base[:1]}
    bars_b = {"x": delta[:1], "y": delta[:1]}
    n_a = evaluate_profile(
        evaluator,
        profile,
        bars_a,
        {},
        marks=set(profile.dependencies),
        device=torch.device("cpu"),
        agent_positions=None,
    )["noise"]
    n_b = evaluate_profile(
        evaluator,
        profile,
        bars_b,
        {},
        marks=set(profile.dependencies),
        device=torch.device("cpu"),
        agent_positions=None,
    )["noise"]
    assert torch.abs(n_a - n_b) < 0.5


def test_simplex_aliases_perlin():
    perlin_profile = _profile("perlin_noise(bar.x, bar.y, 7)", name="p")
    simplex_profile = _profile("simplex_noise(bar.x, bar.y, 7)", name="s")
    evaluator = VFSEvaluator(history_spec=None)
    bars = {"x": torch.tensor([0.3]), "y": torch.tensor([0.9])}
    p = evaluate_profile(
        evaluator,
        perlin_profile,
        bars,
        {},
        marks=set(perlin_profile.dependencies),
        device=torch.device("cpu"),
        agent_positions=None,
    )["p"]
    s = evaluate_profile(
        evaluator,
        simplex_profile,
        bars,
        {},
        marks=set(simplex_profile.dependencies),
        device=torch.device("cpu"),
        agent_positions=None,
    )["s"]
    assert torch.allclose(p, s)
