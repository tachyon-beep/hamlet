"""Every expression function, every operator and every published normalization is row-pure (S1).

``batch_variant_rows`` (``tests/test_townlet/helpers/expression.py``) evaluates each probe row
alone, then inside batches on and off the SIMD widths, at several row positions and storage
offsets, and requires the same bits. Here it runs over:

- one expression per registered function (``CASES`` and ``MIXED_CASES`` of
  ``test_function_registry_agreement.py``, whose coverage test keeps them complete), plus a
  float-argument row for every function whose kernel is transcendental or rounds, since the
  registry rows feed some of them small integers;
- every operator, on int and float operands;
- every normalization kind a token publisher applies (``CompiledValueNormalizer``).

Every input the context carries (meters, variables, positions, temporal history, affordance
layout, this step's interactions, the counter-based draw keys) is a per-row column, so a row
alone and the same row inside a batch read the same inputs.
"""

from __future__ import annotations

import pytest
import torch

from tests.test_townlet.helpers.expression import batch_variant_rows, expression_context
from tests.test_townlet.unit.world.expression.test_function_registry_agreement import CASES, MIXED_CASES, SCHEMA
from townlet.environment.token_publishers import CompiledValueNormalizer
from townlet.substrate.grid2d import Grid2DSubstrate
from townlet.vfs.random_draws import DrawInstant
from townlet.vfs.schema import NormalizationSpec
from townlet.world.affordance_layout import AffordanceLayout
from townlet.world.expression.context import ActionsTaken, InteractionSlots
from townlet.world.expression.evaluator import Evaluator
from townlet.world.expression.frame import Frame
from townlet.world.expression.history import TemporalHistory
from townlet.world.expression.parser import ExpressionParser

DEVICES = [
    pytest.param(torch.device("cpu"), id="cpu"),
    pytest.param(torch.device("cuda"), id="cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")),
]
PROBES = 256
HISTORY_DEPTH = 4


def _columns() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(23)

    def uniform(low: float, high: float, *shape: int) -> torch.Tensor:
        return torch.rand(PROBES, *shape, generator=generator) * (high - low) + low

    def integers(low: int, high: int, *shape: int) -> torch.Tensor:
        return torch.randint(low, high, (PROBES, *shape), generator=generator)

    def flags() -> torch.Tensor:
        return torch.rand(PROBES, generator=generator) < 0.5

    columns = {
        "f": uniform(-3.0, 3.0),
        "g": uniform(-3.0, 3.0),
        "i": integers(1, 4),
        "j": integers(1, 4),
        "b": flags(),
        "pos": uniform(0.0, 8.0, 2),
        "ipos": integers(0, 8, 2),
        "goal": uniform(0.0, 8.0, 2),
        "home": uniform(0.0, 8.0, 2),
        "v3": uniform(-2.0, 2.0, 3),
        "n": uniform(-2.0, 2.0, 5),
        "sites": uniform(0.0, 8.0, 3, 2),
        "started": integers(0, 30),
        "owner": integers(-1, 3),
        "affordance": uniform(0.0, 8.0, 1, 2),
        "completed": integers(-1, 1),
        "interacted": integers(-1, 1),
        "interrupted": integers(-1, 1),
        "acted": integers(-1, 1),
        "draw_key": integers(-(2**62), 2**62),
    }
    for lag in range(1, HISTORY_DEPTH):
        columns[f"f_{lag}"] = uniform(-3.0, 3.0)
        columns[f"i_{lag}"] = integers(1, 4)
        columns[f"b_{lag}"] = flags()
    return columns


def _evaluator(expression: str, device: torch.device, *, marks: bool = False):
    """A batched evaluation of ``expression`` over the per-row columns: its value, or with
    ``marks`` its per-row domain marks. Nothing raises, so a row outside the domain (``**`` of a
    negative base and a fractional exponent is NaN) still has its bits compared.

    History is seeded with the oldest column (``f_3``), then commits ``f_2`` and ``f_1``
    (live in every row), so ``lag(x, n)`` reads ``x_n``; ``ema`` must see its first
    evaluation before any commit, so its history is only seeded.
    """
    ast = ExpressionParser().parse(expression)
    commits = 0 if "ema(" in expression else HISTORY_DEPTH - 2

    def evaluate(columns: dict[str, torch.Tensor]) -> torch.Tensor:
        worlds = columns["f"].shape[0]
        bars = {name: columns[name] for name in ("f", "g", "i", "j", "b")}
        vfs = {name: columns[name] for name in ("pos", "ipos", "goal", "home", "v3", "n", "sites", "started", "owner")}
        history = TemporalHistory({"vfs.f": HISTORY_DEPTH, "vfs.b": HISTORY_DEPTH, "vfs.i": HISTORY_DEPTH}, device)
        oldest = HISTORY_DEPTH - 1
        history.seed({key: columns[f"{key}_{oldest}"] for key in ("f", "i", "b")})
        for lag in range(oldest - 1, oldest - 1 - commits, -1):
            instant = {key: columns[f"{key}_{lag}"] for key in ("f", "i", "b")}
            history.commit(instant, torch.ones(worlds, dtype=torch.bool, device=device))
        draws = DrawInstant(world_keys=tuple(int(key) for key in columns["draw_key"].tolist()), device=device)
        context = expression_context(
            Frame(worlds, ()),
            collection_read=lambda op, path, arg: columns["i" if op in ("count", "capacity") else "b"],
            schema=SCHEMA,
            day_length=24,
            bars=bars,
            vfs=vfs,
            temporal={},
            device=device,
            affordance_layout=AffordanceLayout(columns["affordance"], {"WORK": 0}),
            agent_positions=columns["pos"],
            history=history,
            draws=draws.stream("probe", (worlds,)),
            substrate=Grid2DSubstrate(8, 8, ("clamp", "clamp"), "manhattan", "square", False, blocked=()),
            variable_bounds={"f": (torch.tensor(-4.0, device=device), torch.tensor(4.0, device=device))},
            interactions=InteractionSlots(
                columns["completed"],
                columns["interacted"],
                {"WORK": 0},
                ActionsTaken(columns["acted"], {"WAIT": 0, "WORK": 1}, columns["acted"] == 0),
                interrupted=columns["interrupted"],
                ticks=columns["i"],
                durations={"WORK": 4},
            ),
        )
        result = Evaluator(context.frame, context).evaluate(ast)
        assert isinstance(result.value, torch.Tensor)
        if not marks:
            return context.frame.settle(result.value, result.rank)
        if result.poison is None:
            return torch.zeros(context.frame.shape, dtype=torch.bool, device=device)
        return context.frame.settle(result.poison, 0)

    evaluate.__name__ = f"{expression} (domain marks)" if marks else expression
    return evaluate


# Float arguments over a wide range for every function whose kernel is transcendental or
# rounds (the registry rows feed several of them small integers).
FLOAT_CASES = {
    "abs": "abs(f * 7.0)",
    "clamp01": "clamp01(f)",
    "sigmoid": "sigmoid(f * 7.0)",
    "tanh": "tanh(f * 3.0)",
    "smoothstep": "smoothstep(-2.0, 2.5, f)",
    "threshold": "threshold(f, -1.0, 1.0)",
    "exp": "exp(f * 29.0)",
    "log": "log(abs(f) * 1000.0 + 1e-30)",
    "sqrt": "sqrt(abs(f) * 1000.0)",
    "sin": "sin(f * 1000.0)",
    "cos": "cos(f * 1000.0)",
    "floor": "floor(f * 7.0)",
    "ceil": "ceil(f * 7.0)",
    "round": "round(f * 7.0)",
    "sign": "sign(f)",
    "lerp": "lerp(f, g, f * 3.0)",
    "step": "step(g, f)",
    "mean": "mean(f, g, 0.3)",
    "variance": "variance(f, g, 0.7)",
    "sum": "sum(f, g, 0.1)",
    "product": "product(f, g, 1.7)",
    "normal_dist": "normal_dist(f, 2.0)",
    "uniform": "uniform(f, g + 7.0)",
    "perlin_noise": "perlin_noise(f * 9.0, g * 9.0)",
    "time_in_window": "time_in_window(f * 30.0, 22.5, 3.25)",
    "phase_sin": "phase_sin(f * 40.0, 24.0)",
    "phase_cos": "phase_cos(f * 40.0, 7.0)",
    "moving_average": "moving_average(f, 3)",
    "ema": "ema(f, 0.3)",
    "rate_of_change": "rate_of_change(f, 3)",
    "distance": "distance(pos, goal)",
    "manhattan_distance": "manhattan_distance(pos, goal)",
    "within_radius": "within_radius(pos, goal, 2.5)",
    "normalize": "normalize(goal)",
    "vector": "vector(f, g * 0.1, i)",
    "distance_to_affordance": 'distance_to_affordance("WORK")',
    "direction_to_affordance": 'direction_to_affordance("WORK")',
    "distance_draw": 'distance_to_affordance("REST", uniform(-3.0, -1.0))',
    "distance_unused": 'distance_to_affordance("WORK", sqrt(f))',
    "direction_fallback": 'direction_to_affordance("REST", ipos)',
    "direction_unused": 'direction_to_affordance("WORK", one_hot(i, 2))',
}

OPERATOR_CASES = [
    "f + g",
    "f - g",
    "f * g",
    "f / g",
    "f % g",
    "f ** g",
    "f ** 2.0",
    "2.718281828 ** f",
    "i + j",
    "i - j",
    "i * j",
    "i / j",
    "i % j",
    "i ** j",
    "i + f",
    "-f",
    "-i",
    "not b",
    "f < g",
    "f <= g",
    "f > g",
    "f >= g",
    "f == g",
    "i != j",
    "b and f > 0.0",
    "b or g > 0.0",
    "if b then f else g",
    "pos + goal",
    "pos - ipos",
    "f * goal",
    "goal / g",
    "ipos * i",
    "-goal",
    "-ipos",
    "round(goal * f)",
    "if b then goal / g else pos",
]

EXPRESSIONS = sorted({*CASES.values(), *MIXED_CASES.values(), *FLOAT_CASES.values(), *OPERATOR_CASES})


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("expression", EXPRESSIONS)
def test_every_expression_is_row_pure(expression: str, device: torch.device) -> None:
    columns = _columns()
    failures = [
        *batch_variant_rows(_evaluator(expression, device), columns, device=device),
        *batch_variant_rows(_evaluator(expression, device, marks=True), columns, device=device),
    ]
    assert not failures, f"{len(failures)} batch-variant rows, first: {failures[:3]}"


NORMALIZATIONS = {
    "minmax": (NormalizationSpec(kind="minmax", min=-2.0, max=5.0, clip=True), (-4.0, 7.0)),
    "log_scaled": (NormalizationSpec(kind="log_scaled", min=0.0, max=1000.0, clip=True), (-5.0, 1200.0)),
    "cyclical_sin_cos": (NormalizationSpec(kind="cyclical_sin_cos", period=24.0), (-100.0, 100.0)),
    "binary": (NormalizationSpec(kind="binary", threshold=0.25), (-1.0, 1.0)),
}


def test_the_sweep_covers_every_published_normalization_kind() -> None:
    """The publisher's normalizer admits exactly these kinds; a new one needs a row here."""
    normalizer = CompiledValueNormalizer([(kind, spec, 0, 1) for kind, (spec, _) in NORMALIZATIONS.items()], torch.device("cpu"))
    assert set(normalizer._masks) == set(NORMALIZATIONS)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", sorted(NORMALIZATIONS))
def test_every_published_normalization_is_row_pure(kind: str, device: torch.device) -> None:
    spec, (low, high) = NORMALIZATIONS[kind]
    normalizer = CompiledValueNormalizer([(kind, spec, 0, 1)], device)
    values = torch.rand(PROBES, generator=torch.Generator().manual_seed(29)) * (high - low) + low

    def normalize(columns: dict[str, torch.Tensor]) -> torch.Tensor:
        return normalizer.apply(columns["value"].unsqueeze(-1))

    normalize.__name__ = f"normalization {kind}"
    failures = batch_variant_rows(normalize, {"value": values}, device=device)
    assert not failures, f"{len(failures)} batch-variant rows, first: {failures[:3]}"
