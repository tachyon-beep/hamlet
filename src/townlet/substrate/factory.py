"""Build a level's substrate from its two space declarations."""

from townlet.config.arena_config import ArenaConfig, ContinuousArena, GridArena
from townlet.config.stratum_config import SubstrateConfig
from townlet.substrate.aspatial import AspatialSubstrate
from townlet.substrate.base import SpatialSubstrate
from townlet.substrate.continuous import Continuous1DSubstrate, Continuous2DSubstrate, Continuous3DSubstrate
from townlet.substrate.continuousnd import ContinuousNDSubstrate
from townlet.substrate.grid2d import Grid2DSubstrate
from townlet.substrate.grid3d import Grid3DSubstrate
from townlet.substrate.gridnd import GridNDSubstrate


class SubstrateFactory:
    @staticmethod
    def build(config: SubstrateConfig, declaration: ArenaConfig | None) -> SpatialSubstrate:
        """Instantiate the device-independent geometry once, before running a level."""
        if config.type == "aspatial":
            if declaration is not None:
                raise ValueError("An arena is not allowed on an aspatial pack.")
            return AspatialSubstrate()
        if declaration is None:
            raise ValueError("An arena declaration is required for a spatial level.")
        arena = declaration.arena
        if config.type in {"grid", "gridnd"}:
            if not isinstance(arena, GridArena):
                raise ValueError("A grid arena must declare axes, not continuous bounds.")
            if len(arena.axes) != config.rank:
                raise ValueError(f"The arena must declare {config.rank} axes for this stratum, got {len(arena.axes)}.")
            boundaries = tuple(axis.boundary for axis in arena.axes)
            if config.gridnd is not None:
                return GridNDSubstrate(
                    dimension_sizes=list(arena.sizes),
                    boundaries=boundaries,
                    distance_metric=config.gridnd.distance_metric,
                    topology=config.gridnd.topology,
                    blocked=arena.blocked,
                )
            assert config.grid is not None
            sizes = arena.sizes
            if config.grid.topology == "square":
                return Grid2DSubstrate(
                    width=sizes[0],
                    height=sizes[1],
                    boundaries=boundaries,
                    distance_metric=config.grid.distance_metric,
                    topology=config.grid.topology,
                    enable_diagonals=config.grid.diagonals,
                    blocked=arena.blocked,
                )
            return Grid3DSubstrate(
                width=sizes[0],
                height=sizes[1],
                depth=sizes[2],
                boundaries=boundaries,
                distance_metric=config.grid.distance_metric,
                topology=config.grid.topology,
                enable_diagonals=config.grid.diagonals,
                blocked=arena.blocked,
            )

        if not isinstance(arena, ContinuousArena):
            raise ValueError("A continuous arena must declare bounds and boundary, not grid axes.")
        if len(arena.bounds) != config.rank:
            raise ValueError(f"The arena must declare {config.rank} bounds for this stratum, got {len(arena.bounds)}.")
        assert config.continuous is not None
        movement = config.continuous
        min_x, max_x = arena.bounds[0]
        if config.rank == 1:
            return Continuous1DSubstrate(
                min_x=min_x,
                max_x=max_x,
                boundary=arena.boundary,
                movement_delta=movement.movement_delta,
                interaction_radius=movement.interaction_radius,
                distance_metric=movement.distance_metric,
            )
        min_y, max_y = arena.bounds[1]
        if config.rank == 2:
            assert movement.action_discretization is not None
            return Continuous2DSubstrate(
                min_x=min_x,
                max_x=max_x,
                min_y=min_y,
                max_y=max_y,
                boundary=arena.boundary,
                movement_delta=movement.movement_delta,
                interaction_radius=movement.interaction_radius,
                distance_metric=movement.distance_metric,
                action_discretization=movement.action_discretization.model_dump(),
            )
        if config.rank == 3:
            min_z, max_z = arena.bounds[2]
            return Continuous3DSubstrate(
                min_x=min_x,
                max_x=max_x,
                min_y=min_y,
                max_y=max_y,
                min_z=min_z,
                max_z=max_z,
                boundary=arena.boundary,
                movement_delta=movement.movement_delta,
                interaction_radius=movement.interaction_radius,
                distance_metric=movement.distance_metric,
            )
        return ContinuousNDSubstrate(
            bounds=list(arena.bounds),
            boundary=arena.boundary,
            movement_delta=movement.movement_delta,
            interaction_radius=movement.interaction_radius,
            distance_metric=movement.distance_metric,
        )
