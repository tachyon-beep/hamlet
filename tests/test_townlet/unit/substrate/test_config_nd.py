"""Rank bands and explicit movement declarations for ND substrate kinds."""

import pytest
import torch
from pydantic import ValidationError

from tests.test_townlet.unit.substrate.test_continuous import make_cont2d
from townlet.config.stratum_config import BASE_POSITION_WIDTH, ActionDiscretizationConfig, GridNDConfig, SubstrateConfig


@pytest.mark.parametrize("rank", [4, 5, 6, 7, BASE_POSITION_WIDTH, 9, 100, 101])
def test_gridnd_requires_an_explicit_rank(rank):
    kind = GridNDConfig.model_validate({"rank": rank, "distance_metric": "manhattan", "topology": "hypercube"})
    assert kind.rank == rank


@pytest.mark.parametrize("rank", [None, 0, 3])
def test_gridnd_rank_outside_token_contract_refuses(rank):
    with pytest.raises(ValidationError, match="rank"):
        GridNDConfig.model_validate({"rank": rank, "distance_metric": "manhattan", "topology": "hypercube"})


@pytest.mark.parametrize(
    ("family", "rank"),
    [
        ("continuous", 1),
        ("continuous", 2),
        ("continuous", 3),
        ("continuousnd", 4),
        ("continuousnd", 8),
        ("continuousnd", 9),
        ("continuousnd", 101),
    ],
)
def test_continuous_kind_rank_and_movement(family, rank):
    movement = {"dimensions": rank, "movement_delta": 0.5, "interaction_radius": 1.0, "distance_metric": "chebyshev"}
    if rank == 2:
        movement["action_discretization"] = {"num_directions": 8, "num_magnitudes": 3}
    assert SubstrateConfig.model_validate({"type": family, "continuous": movement}).rank == rank


@pytest.mark.parametrize(("family", "rank"), [("continuous", 0), ("continuous", 4), ("continuousnd", 3)])
def test_continuous_family_refuses_wrong_rank(family, rank):
    movement = {"dimensions": rank, "movement_delta": 0.5, "interaction_radius": 1.0, "distance_metric": "euclidean"}
    with pytest.raises(ValidationError):
        SubstrateConfig.model_validate({"type": family, "continuous": movement})


@pytest.mark.parametrize(
    ("rank", "discretization"),
    [
        (2, None),
        (1, {"num_directions": 8, "num_magnitudes": 3}),
        (2, {"num_directions": 0, "num_magnitudes": 3}),
        (2, {"num_directions": 8, "num_magnitudes": 1}),
    ],
)
def test_polar_movement_requires_valid_bins_only_for_2d(rank, discretization):
    movement = {
        "dimensions": rank,
        "movement_delta": 0.5,
        "interaction_radius": 1.0,
        "distance_metric": "euclidean",
        "action_discretization": discretization,
    }
    with pytest.raises(ValidationError, match="action_discretization"):
        SubstrateConfig.model_validate({"type": "continuous", "continuous": movement})


def test_one_magnitude_is_refused_because_it_only_stands_still():
    with pytest.raises(ValidationError, match="stationary speed 0.0"):
        ActionDiscretizationConfig(num_directions=4, num_magnitudes=1)


@pytest.mark.parametrize(
    ("directions", "magnitudes", "expected"),
    [
        (1, 2, [(1, 0)]),
        (2, 2, [(1, 0), (-1, 0)]),
        (4, 2, [(1, 0), (0, 1), (-1, 0), (0, -1)]),
        (1, 3, [(0.5, 0), (1, 0)]),
    ],
)
def test_few_directions_and_speeds_give_the_moves_they_name(directions, magnitudes, expected):
    polar = ActionDiscretizationConfig(num_directions=directions, num_magnitudes=magnitudes)
    substrate = make_cont2d(action_discretization=polar.model_dump())
    moves = [action.delta for action in substrate.get_default_actions() if action.delta is not None]
    torch.testing.assert_close(torch.tensor(moves, dtype=torch.float32), torch.tensor(expected, dtype=torch.float32))
