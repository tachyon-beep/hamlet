"""A small registry whose meters are registry state, for unit fixtures that used a bars dict.

Meters are bounded agent scalars in the VFS registry. A fixture that once handed managers a
``{name: tensor}`` bars dict builds a registry here instead and keeps reading its meters
through the returned views: each is a live column of ``registry.agent_state()``, so a write
through the registry shows in it and a write into it is a write to the registry.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from townlet.vfs.registry import VariableRegistry
from townlet.vfs.schema import VariableDef


def meter_def(name: str, *, initial: float = 0.0, bounds: tuple[float, float] = (0.0, 1.0)) -> VariableDef:
    """A meter as the compiler registers it: an agent scalar carrying its bounds."""
    return VariableDef(
        computed=False,
        id=name,
        scope="agent",
        type="scalar",
        lifetime="episode",
        default=float(initial),
        readable_by=["agent", "engine"],
        writable_by=["engine"],
        exposed_to=[],
        bounds=(float(bounds[0]), float(bounds[1])),
        description=None,
    )


def agent_ref_def(name: str) -> VariableDef:
    """An engine-only reference that starts null in every world."""
    return VariableDef(
        computed=False,
        id=name,
        scope="agent",
        type="agent_ref",
        lifetime="episode",
        default=-1,
        readable_by=["engine"],
        writable_by=["engine"],
        exposed_to=[],
        bounds=None,
        description=None,
    )


def meter_registry(
    values: Mapping[str, torch.Tensor],
    *,
    variables: Sequence[VariableDef] = (),
    bounds: Mapping[str, tuple[float, float]] | None = None,
    device: torch.device | None = None,
    **registry_kwargs,
) -> tuple[VariableRegistry, dict[str, torch.Tensor]]:
    """A registry holding ``values`` as meters (in the given order) plus ``variables``.

    Returns the registry and ``{name: live view}`` of each meter's row in it. Bounds default to
    ``(0, 1)`` per meter, or widen to cover the seeded values.
    """
    columns = {name: torch.as_tensor(value, dtype=torch.float32) for name, value in values.items()}
    num_agents = len(next(iter(columns.values())))
    if device is None:
        device = next(iter(columns.values())).device
    declared = bounds or {}
    meters = []
    for name, value in columns.items():
        low, high = declared.get(name, (min(0.0, float(value.min())), max(1.0, float(value.max()))))
        meters.append(meter_def(name, bounds=(low, high)))
    registry = VariableRegistry(variables=[*meters, *variables], num_agents=num_agents, device=device, **registry_kwargs)
    state = registry.agent_state()
    views = {name: state[:, registry.agent_state_names.index(name)] for name in columns}
    for name, value in columns.items():
        views[name].copy_(value.to(device))
    return registry, views


def env_field(env, name: str) -> torch.Tensor:
    """An env's physical tensor by name; ``meters`` is the registry's live agent state view."""
    if name == "meters":
        return env.vfs_registry.agent_state()
    return getattr(env, name)
