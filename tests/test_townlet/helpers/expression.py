"""Construct declared expression reads for small synthetic tensor fixtures."""

import torch

from townlet.vfs.namespace import GLOBAL_EXPRESSION, Namespace, Symbol, SymbolKind
from townlet.vfs.schema import VariableScope
from townlet.world.expression.context import ExecutionContext
from townlet.world.expression.frame import Frame


def fixture_kind(value, rank):
    scalar = "bool" if value.dtype == torch.bool else "float" if value.is_floating_point() else "int"
    if rank == 1:
        return "vecNf" if scalar == "float" else "vecNi"
    return f"tensor{rank}d" if rank > 1 else scalar


def expression_context(
    frame,
    *,
    bars,
    vfs,
    temporal,
    item_state=None,
    agent_positions=None,
    affordance_layout=None,
    history=None,
    rng=None,
    draws=None,
    device=torch.device("cpu"),
    schema=None,
    substrate=None,
    meter_bounds=None,
    interactions=None,
):
    values = vfs | {f"bar.{k}": v for k, v in bars.items()} | {f"temporal.{k}": v for k, v in temporal.items()}
    values |= {f"item.{k}": v for k, v in (item_state or {}).items()}
    reads = {}
    for name, value in values.items():
        if value.ndim == 0:
            value = value.reshape(1)
        rank = max(0, value.ndim - frame.lead)
        kind = (schema or {}).get(name, fixture_kind(value, rank))
        reads[name] = Symbol(SymbolKind.VARIABLE, name, kind, VariableScope.GLOBAL, True, rank), value
    return ExecutionContext(
        frame,
        reads,
        device,
        agent_positions,
        affordance_layout,
        history,
        rng,
        draws,
        substrate=substrate,
        meter_bounds=meter_bounds,
        interactions=interactions,
    )


def evaluate_profile(evaluator, profile, bars, vfs_state, *args, **kwargs):
    """Assign fixture inputs the types used by the runtime; keep the profile API explicit.

    A fixture that reads no affordance geometry, meter bounds or interactions passes none.
    """
    for served in ("substrate", "meter_bounds", "interactions"):
        kwargs.setdefault(served, None)
    draws = kwargs.get("draws")
    positions = kwargs.get("agent_positions")
    worlds = next(
        (v.shape[0] for v in list(bars.values()) + list(vfs_state.values())),
        positions.shape[0] if positions is not None else 1 if draws is None else draws.worlds,
    )
    declared = dict.fromkeys((v.name for v in profile.variables), ("float", ()))
    for v in profile.variables:
        declared[v.name] = (v.type, tuple(v.shape or ()))
    for name, value in vfs_state.items():
        declared.setdefault(name, (fixture_kind(value, value.ndim - 1), tuple(value.shape[1:])))
    namespace = Namespace(
        variables=[(name, VariableScope.GLOBAL, kind, shape) for name, (kind, shape) in declared.items()],
        meters=bars,
        item_profiles={},
    )
    return evaluator.evaluate_global_profile(
        profile, bars, vfs_state, *args, frame=Frame(worlds, ()), namespace=namespace, read_context=GLOBAL_EXPRESSION, **kwargs
    )
