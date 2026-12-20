"""Rank bands and explicit movement declarations for ND substrate kinds."""

import pytest
from pydantic import ValidationError

from townlet.config.stratum_config import BASE_POSITION_WIDTH, GridNDConfig, SubstrateConfig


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
        (2, {"num_directions": 4, "num_magnitudes": 3}),
        (2, {"num_directions": 8, "num_magnitudes": 2}),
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
