import pytest
import torch

from tests.test_townlet.helpers.expression import evaluate_profile
from townlet.vfs.evaluator import VFSEvaluator
from townlet.vfs.profiles import CompiledGlobalProfile, CompiledVariable
from townlet.world.expression import ExpressionParser, TypeChecker, TypeCheckError


def _profile(expr: str, name: str = "var") -> CompiledGlobalProfile:
    ast = ExpressionParser().parse(expr)
    var = CompiledVariable(
        bounds=None,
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
    profile = _profile("perlin_noise(x, y, 42)", name="noise")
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
    profile = _profile("perlin_noise(x, y, 0)", name="noise")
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


def test_simplex_noise_is_not_an_alias():
    with pytest.raises(TypeCheckError, match="Unknown function 'simplex_noise'"):
        TypeChecker({"x": "float", "y": "float"}).check(ExpressionParser().parse("simplex_noise(x, y, 7)"))


@pytest.mark.parametrize(
    "seed, expected",
    [
        (42, [0.336181640625, -0.2947702407836914, -0.336181640625, -0.133090540766716]),
        (-7, [0.064697265625, -0.03871512413024902, 0.461181640625, 0.10939868539571762]),
    ],
)
def test_perlin_seed_hash_preserves_the_low_32_bits_for_signed_large_seeds(seed, expected):
    bars = {"x": torch.tensor([-0.25, 0.125, 0.5, 0.875]), "y": torch.tensor([0.5, -0.25, 0.75, 0.125])}
    for equivalent in (seed, seed + 2**62, seed - 2**62):
        profile = _profile(f"perlin_noise(x, y, {equivalent})", name="noise")
        values = evaluate_profile(VFSEvaluator(history_spec=None), profile, bars, {}, marks={"noise"}, device=torch.device("cpu"))
        assert torch.equal(values["noise"], torch.tensor(expected))
