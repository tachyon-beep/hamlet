"""Construct declared expression reads for small synthetic tensor fixtures."""

import functools
from collections.abc import Callable

import torch

from townlet.vfs.namespace import GLOBAL_EXPRESSION, Namespace, Symbol, SymbolKind
from townlet.vfs.schema import VariableScope
from townlet.vfs.storage_dtype import storage_dtype
from townlet.world.expression.context import ExecutionContext
from townlet.world.expression.evaluator import Evaluator
from townlet.world.expression.frame import Frame
from townlet.world.expression.parser import ExpressionParser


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
    variable_bounds=None,
    day_length=None,
    interactions=None,
    collection_read=None,
):
    # A meter is a variable read by its bare id, like any other.
    values = vfs | dict(bars) | dict(temporal)
    values |= {f"item.{k}": v for k, v in (item_state or {}).items()}
    reads = {}
    for name, value in values.items():
        if value.ndim == 0:
            value = value.reshape(1)
        rank = max(0, value.ndim - frame.lead)
        kind = (schema or {}).get(name, fixture_kind(value, rank))
        reads[name] = Symbol(SymbolKind.VARIABLE, name, kind, VariableScope.GLOBAL, True, rank, False), value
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
        variable_bounds=variable_bounds,
        day_length=day_length,
        interactions=interactions,
        collection_read=collection_read,
    )


def evaluate_profile(evaluator, profile, bars, vfs_state, *args, **kwargs):
    """Assign fixture inputs the types used by the runtime; keep the profile API explicit.

    A fixture that reads no positions, affordance geometry, meter bounds, interactions or clock passes none.
    """
    for served in ("agent_positions", "affordance_layout", "substrate", "variable_bounds", "interactions", "day_length", "collection_read"):
        kwargs.setdefault(served, None)
    draws = kwargs.get("draws")
    positions = kwargs.get("agent_positions")
    worlds = next(
        (v.shape[0] for v in list(bars.values()) + list(vfs_state.values())),
        positions.shape[0] if positions is not None else 1 if draws is None else draws.worlds,
    )
    # A fixture evaluates every world as live unless it passes the done worlds' mask.
    kwargs.setdefault("live", torch.ones(worlds, dtype=torch.bool, device=kwargs.get("device", torch.device("cpu"))))
    # A running world's state holds every variable's current value (the registry's), and the
    # evaluator requires it of each expression variable: a fixture that names none starts them at 0.
    current = {
        v.name: torch.zeros(
            worlds,
            *((v.dims,) if v.dims is not None else tuple(v.shape or ())),
            dtype=torch.float32 if v.type == "float" else storage_dtype(v.type),
            device=kwargs.get("device", torch.device("cpu")),
        )
        for v in profile.variables
        if v.ast is not None and v.name not in vfs_state and v.name not in bars
    }
    vfs_state = {**current, **vfs_state}
    declared = dict.fromkeys((v.name for v in profile.variables), ("float", ()))
    for v in profile.variables:
        declared[v.name] = (v.type, tuple(v.shape or ()))
    for name, value in vfs_state.items():
        declared.setdefault(name, (fixture_kind(value, value.ndim - 1), tuple(value.shape[1:])))
    for name, value in bars.items():
        declared.setdefault(name, (fixture_kind(value, value.ndim - 1), tuple(value.shape[1:])))
    namespace = Namespace(
        variables=[(name, VariableScope.GLOBAL, kind, shape) for name, (kind, shape) in declared.items()],
        item_profiles={},
    )
    return evaluator.evaluate_global_profile(
        profile, {**vfs_state, **bars}, *args, frame=Frame(worlds, ()), namespace=namespace, read_context=GLOBAL_EXPRESSION, **kwargs
    )


# Batch sizes on and off the CPU SIMD widths (4, 8 and 16 lanes): a size off the width
# leaves a scalar tail, and a kernel whose vectorised body and scalar tail round differently
# gives a row a value that depends on where the tail falls.
BATCH_SIZES = (1, 4, 7, 33, 64, 67, 1024)
ROW_SHIFTS = (0, 1, 3)
# Each batch is also evaluated as a view at a non-zero offset inside a larger tensor, so the
# rows start off the allocation's alignment.
STORAGE_OFFSETS = (0, 5)
_BIT_VIEWS = {torch.float16: torch.int16, torch.bfloat16: torch.int16, torch.float32: torch.int32, torch.float64: torch.int64}


@functools.cache
def _parse(expression: str):
    return ExpressionParser().parse(expression)


def evaluate_marked_rows(expression: str, columns: dict[str, torch.Tensor], *, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate ``expression`` once over a batch whose row ``i`` reads ``columns[name][i]``.

    Returns the value of every row and, per row, whether it is outside the expression's
    domain (a marked row raises at a site only when it is live). Nothing raises here, so a
    probe can feed the special values (infinities, NaN) and still compare the kernel's bits.
    """
    worlds = next(iter(columns.values())).shape[0]
    context = expression_context(Frame(worlds, ()), bars={}, vfs={k: v.to(device) for k, v in columns.items()}, temporal={}, device=device)
    result = Evaluator(context.frame, context).evaluate(_parse(expression))
    assert isinstance(result.value, torch.Tensor)
    value = context.frame.settle(result.value, result.rank)
    if result.poison is None:
        return value, torch.zeros(context.frame.shape, dtype=torch.bool, device=value.device)
    return value, context.frame.settle(result.poison, 0)


def evaluate_rows(expression: str, columns: dict[str, torch.Tensor], *, device: torch.device) -> torch.Tensor:
    """The value of every row of ``expression`` (``evaluate_marked_rows`` without the marks)."""
    return evaluate_marked_rows(expression, columns, device=device)[0]


def _bits(value: torch.Tensor) -> torch.Tensor:
    view = _BIT_VIEWS.get(value.dtype)
    return value.view(view) if view is not None else value


def _at_offset(rows: torch.Tensor, offset: int) -> torch.Tensor:
    """``rows`` as a view starting ``offset`` rows into a larger tensor (filled with copies of row 0)."""
    if offset == 0:
        return rows
    storage = rows[:1].expand(offset + rows.shape[0], *rows.shape[1:]).clone()
    storage[offset:] = rows
    return storage[offset:]


def batch_variant_rows(
    evaluate: str | Callable[[dict[str, torch.Tensor]], torch.Tensor], columns: dict[str, torch.Tensor], *, device: torch.device
) -> list[str]:
    """Every row whose result depends on its batch, not only on its own inputs (S1).

    ``evaluate`` is an expression (its values and its per-row domain marks, by
    ``evaluate_marked_rows``, are each checked) or any batched function of the columns
    returning one result row per input row. Each probe row (row ``i`` of every
    column) is evaluated alone (batch 1), then inside batches of every larger size in
    ``BATCH_SIZES``, at several row positions (``ROW_SHIFTS`` rotate which probe lands in
    which slot) and as views at each of ``STORAGE_OFFSETS``. A row must match its lone
    evaluation bit for bit: an S1 world's value may not change with how many worlds share
    its batch or where it sits. Floats compare as bit patterns, so ``-0.0`` against ``0.0``
    and a NaN payload count. Returns one line per differing row; empty means invariant.
    """
    if isinstance(evaluate, str):
        expression = evaluate

        def values(batch: dict[str, torch.Tensor]) -> torch.Tensor:
            return evaluate_marked_rows(expression, batch, device=device)[0]

        def marks(batch: dict[str, torch.Tensor]) -> torch.Tensor:
            return evaluate_marked_rows(expression, batch, device=device)[1]

        values.__name__, marks.__name__ = expression, f"{expression} (domain marks)"
        return batch_variant_rows(values, columns, device=device) + batch_variant_rows(marks, columns, device=device)
    run, label = evaluate, getattr(evaluate, "__name__", repr(evaluate))
    columns = {name: column.to(device) for name, column in columns.items()}
    probes = next(iter(columns.values())).shape[0]
    alone = torch.cat([run({k: v[i : i + 1] for k, v in columns.items()}) for i in range(probes)])
    failures: list[str] = []
    for size in BATCH_SIZES[1:]:
        for shift in ROW_SHIFTS:
            for offset in STORAGE_OFFSETS:
                for start in range(0, probes, size):
                    index = ((torch.arange(size) + start + shift) % probes).to(device)
                    batched = run({k: _at_offset(v[index], offset) for k, v in columns.items()})
                    expected = alone[index]
                    differ = (_bits(batched) != _bits(expected)).reshape(size, -1).any(dim=1).nonzero().flatten().tolist()
                    failures.extend(
                        f"{label}: batch {size}, offset {offset}, row {row}, probe {int(index[row])}: "
                        f"{batched[row].tolist()!r} alone {expected[row].tolist()!r}"
                        for row in differ
                    )
    return failures
