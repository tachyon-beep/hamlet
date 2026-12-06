"""Descriptions publish geometry by value, without exposing engine state."""

import ast
import inspect
import json

import pytest

from townlet.demo import live_inference
from townlet.substrate.aspatial import AspatialSubstrate
from townlet.substrate.continuous import Continuous2DSubstrate
from townlet.substrate.continuousnd import ContinuousNDSubstrate
from townlet.substrate.grid2d import Grid2DSubstrate
from townlet.substrate.grid3d import Grid3DSubstrate
from townlet.substrate.gridnd import GridNDSubstrate


def _assert_description(build, expected):
    substrate = build()
    description = substrate.describe()
    assert description == expected == build().describe()
    assert json.loads(json.dumps(description, allow_nan=False)) == description


@pytest.mark.parametrize("rank", [2, 3, 4])
def test_grid_description_includes_walls_at_each_rank(rank):
    sizes = [3, 4, 5, 6][:rank]
    boundaries = ("wrap", "clamp", "sticky", "bounce")[:rank]
    blocked = (tuple(size - 1 for size in sizes), (0,) * rank)
    topology = {2: "square", 3: "cubic", 4: "hypercube"}[rank]

    def build():
        common = dict(boundaries=boundaries, distance_metric="manhattan", topology=topology, blocked=blocked)
        if rank == 2:
            return Grid2DSubstrate(width=sizes[0], height=sizes[1], enable_diagonals=True, **common)
        if rank == 3:
            return Grid3DSubstrate(width=sizes[0], height=sizes[1], depth=sizes[2], enable_diagonals=True, **common)
        return GridNDSubstrate(dimension_sizes=sizes, **common)

    _assert_description(
        build,
        {
            "kind": "grid",
            "rank": rank,
            "sizes": sizes,
            "boundaries": list(boundaries),
            "distance_metric": "manhattan",
            "topology": topology,
            "diagonals": rank < 4,
            "blocked": [[0] * rank, [size - 1 for size in sizes]],
        },
    )


@pytest.mark.parametrize("rank", [2, 4])
def test_continuous_description_includes_bounds(rank):
    bounds = [(-1.0, 3.0)] * rank

    def build():
        common = dict(bounds=bounds, boundary="wrap", distance_metric="euclidean", movement_delta=0.5, interaction_radius=0.75)
        if rank == 2:
            del common["bounds"]
            return Continuous2DSubstrate(
                min_x=-1.0,
                max_x=3.0,
                min_y=-1.0,
                max_y=3.0,
                action_discretization={"num_directions": 8, "num_magnitudes": 3},
                **common,
            )
        return ContinuousNDSubstrate(**common)

    _assert_description(
        build,
        {
            "kind": "continuous",
            "rank": rank,
            "bounds": [[-1.0, 3.0]] * rank,
            "boundary": "wrap",
            "distance_metric": "euclidean",
            "movement_delta": 0.5,
            "interaction_radius": 0.75,
            "action_discretization": {"num_directions": 8, "num_magnitudes": 3} if rank == 2 else None,
        },
    )


def test_aspatial_description_has_no_geometry():
    _assert_description(AspatialSubstrate, {"kind": "aspatial", "rank": 0})


def test_viewer_does_not_infer_substrate_shape_from_classes():
    tree = ast.parse(inspect.getsource(live_inference))
    class_checks = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and len(node.args) == 2
        and isinstance(node.func, ast.Name)
        and node.func.id == "isinstance"
        and any(isinstance(arg, ast.Name) and arg.id.endswith("Substrate") for arg in ast.walk(node.args[1]))
    ]
    class_names = [
        node for node in ast.walk(tree) if isinstance(node, ast.Attribute) and node.attr == "__name__" and isinstance(node.value, ast.Call)
    ]
    assert not (class_checks or class_names)


@pytest.mark.parametrize(
    "change",
    [
        {"min_x": -2.0},
        {"max_x": 4.0},
        {"min_y": -2.0},
        {"max_y": 4.0},
        {"boundary": "clamp"},
        {"distance_metric": "manhattan"},
        {"movement_delta": 0.25},
        {"interaction_radius": 0.5},
        {"action_discretization": {"num_directions": 16, "num_magnitudes": 3}},
        {"action_discretization": {"num_directions": 8, "num_magnitudes": 5}},
    ],
)
def test_each_continuous_2d_parameter_changes_the_description(change):
    params = dict(
        min_x=-1.0,
        max_x=3.0,
        min_y=-1.0,
        max_y=3.0,
        boundary="wrap",
        distance_metric="euclidean",
        movement_delta=0.5,
        interaction_radius=0.75,
        action_discretization={"num_directions": 8, "num_magnitudes": 3},
    )
    assert Continuous2DSubstrate(**params).describe() != Continuous2DSubstrate(**(params | change)).describe()


@pytest.mark.parametrize(
    "change",
    [
        {"width": 4},
        {"height": 4},
        {"boundaries": ("clamp", "wrap")},
        {"distance_metric": "euclidean"},
        {"enable_diagonals": True},
        {"blocked": ((0, 0),)},
    ],
)
def test_each_grid_parameter_changes_the_description(change):
    params = dict(
        width=3,
        height=3,
        boundaries=("clamp", "clamp"),
        distance_metric="manhattan",
        topology="square",
        enable_diagonals=False,
        blocked=(),
    )
    assert Grid2DSubstrate(**params).describe() != Grid2DSubstrate(**(params | change)).describe()
