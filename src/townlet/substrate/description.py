"""JSON-native descriptions of substrate geometry, independent of runtime classes."""

from typing import Annotated, Literal

from pydantic import BeforeValidator, ConfigDict, with_config
from typing_extensions import TypedDict

from townlet.config.arena_config import Boundary

DistanceMetric = Literal["manhattan", "euclidean", "chebyshev"]
GridTopology = Literal["square", "cubic", "hypercube"]

_DESCRIPTION_CONFIG = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


@with_config(_DESCRIPTION_CONFIG)
class GridDescription(TypedDict):
    kind: Literal["grid"]
    rank: int
    sizes: list[int]
    boundaries: list[Boundary]
    distance_metric: DistanceMetric
    topology: GridTopology
    diagonals: bool
    blocked: list[list[int]]


@with_config(_DESCRIPTION_CONFIG)
class ActionDiscretizationDescription(TypedDict):
    num_directions: int
    num_magnitudes: int


@with_config(_DESCRIPTION_CONFIG)
class ContinuousDescription(TypedDict):
    kind: Literal["continuous"]
    rank: int
    bounds: list[list[float]]
    boundary: Boundary
    distance_metric: DistanceMetric
    movement_delta: float
    interaction_radius: float
    action_discretization: ActionDiscretizationDescription | None


def _require_int_zero(value: object) -> Literal[0]:
    if type(value) is not int or value != 0:
        raise ValueError("Aspatial rank must be integer 0")
    return 0


@with_config(_DESCRIPTION_CONFIG)
class AspatialDescription(TypedDict):
    kind: Literal["aspatial"]
    rank: Annotated[Literal[0], BeforeValidator(_require_int_zero)]


SubstrateDescription = GridDescription | ContinuousDescription | AspatialDescription


def describe_continuous(
    bounds: list[tuple[float, float]],
    boundary: Boundary,
    distance_metric: DistanceMetric,
    movement_delta: float,
    interaction_radius: float,
    *,
    action_discretization: ActionDiscretizationDescription | None,
) -> ContinuousDescription:
    return {
        "kind": "continuous",
        "rank": len(bounds),
        "bounds": [list(axis) for axis in bounds],
        "boundary": boundary,
        "distance_metric": distance_metric,
        "movement_delta": movement_delta,
        "interaction_radius": interaction_radius,
        "action_discretization": action_discretization,
    }
