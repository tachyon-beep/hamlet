"""Sound upper bounds on the experience that can reach a scheduled update."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from townlet.config.learner_config import LearnerConfig
from townlet.training.per_sampling import SUCCESSIVE
from townlet.world.expression.ast_nodes import ASTNode, BinaryOp, Constant, OperatorType, UnaryOp, Variable

type Bounds = Mapping[str, tuple[float, float]]


def _range(node: ASTNode, bounds: Bounds) -> tuple[float, float] | None:
    """Keep integer thresholds exact and compare floating inputs as stored in the runtime."""
    if isinstance(node, Variable) and node.name in bounds:
        lo, hi = bounds[node.name]
        return float(np.float32(lo)), float(np.float32(hi))
    if isinstance(node, Constant) and type(node.value) is int:
        return node.value, node.value
    if isinstance(node, Constant) and type(node.value) is float:
        value = float(np.float32(node.value))
        return value, value
    if isinstance(node, UnaryOp) and node.op == OperatorType.SUB:
        interval = _range(node.operand, bounds)
        if interval is not None:
            return -interval[1], -interval[0]
    return None


def forced_by_bounds(node: ASTNode, bounds: Bounds) -> bool:
    """Prove simple comparisons and their combinations, without assuming any particular trajectory."""
    return _forced(node, bounds, {})


def _forced(node: ASTNode, bounds: Bounds, proved: dict[int, bool]) -> bool:
    if id(node) not in proved:
        proved[id(node)] = _prove_forced(node, bounds, proved)
    return proved[id(node)]


def _prove_forced(node: ASTNode, bounds: Bounds, proved: dict[int, bool]) -> bool:
    if isinstance(node, Constant):
        return node.value is True
    if not isinstance(node, BinaryOp):
        return False
    if node.op == OperatorType.AND:
        return _forced(node.left, bounds, proved) and _forced(node.right, bounds, proved)
    if node.op == OperatorType.OR:
        return _forced(node.left, bounds, proved) or _forced(node.right, bounds, proved)
    if not isinstance(node.left, Variable) and not isinstance(node.right, Variable):
        return False  # An integer-only comparison need not use float32.
    left, right = _range(node.left, bounds), _range(node.right, bounds)
    if left is None or right is None:
        return False
    match node.op:
        case OperatorType.GT:
            return left[0] > right[1]
        case OperatorType.GTE:
            return left[0] >= right[1]
        case OperatorType.LT:
            return left[1] < right[0]
        case OperatorType.LTE:
            return left[1] <= right[0]
        case OperatorType.NEQ:
            return left[1] < right[0] or left[0] > right[1]
        case _:
            return False


@dataclass(frozen=True)
class TrainingOpportunity:
    """All maxima are optimistic. Early endings, eviction and partial windows can reduce them."""

    remaining_episodes: int
    remaining_budget: int | None
    first_tick_cost: int
    max_additional_ticks: int
    max_additional_transitions: int
    last_update_tick: int | None
    max_retained_at_update: int
    max_eligible_at_update: int
    max_units_at_update: int
    minimum_rows: int
    minimum_units: int
    limiting_factors: tuple[str, ...]


def training_opportunity(
    learner: LearnerConfig,
    *,
    worlds: int,
    episodes: int,
    limit: int,
    ticks: int,
    retained: int,
    budget: int | None,
) -> TrainingOpportunity:
    """Intersect remaining whole steps with the lifetime cadence and replay admission order.

    ``retained`` counts every retained row, whichever practice stage collected it. A later stage change can
    make any of them eligible again, so counting only those eligible now would not bound the opportunity.
    """
    update, replay = learner.update, learner.replay
    sequential = replay.type in ("sequential_uniform", "sequential_prioritized")
    successive = replay.type == "uniform"
    if replay.type in ("prioritized", "sequential_prioritized"):
        successive = replay.sampling_mode == SUCCESSIVE
    if successive:
        required_units = replay.batch_size
    else:
        # Sampling with replacement can fill a batch from a single eligible unit.
        required_units = 1
    more_ticks = episodes * limit
    if budget is not None:
        # Every episode starts with every world. Each later tick costs at least one row.
        batches, tail = divmod(budget, worlds + limit - 1)
        more_ticks = min(more_ticks, batches * limit + max(0, tail - worlds + 1))
    more_rows = worlds * more_ticks
    if budget is not None:
        more_rows = min(more_rows, budget)
    last = ticks + more_ticks
    last -= last % update.train_frequency
    through = max(0, last - ticks)
    admitted = through * worlds
    if sequential and through:
        # On the last update tick, completed lanes enter replay only after learning.
        prior = through - 1
        earlier = min(prior, (episodes - 1) * limit)
        admitted = earlier * worlds + (prior - earlier) * (worlds - 1)
    rows = min(retained + min(admitted, more_rows), replay.capacity)
    eligible, units = rows, rows
    if replay.type == "sequential_uniform" or replay.type == "sequential_prioritized":
        window = update.sequence_length
        if window is not None and replay.sequence_mode == "fixed_full":
            # No fragment can cross an episode. Fill long fragments first to maximise windows.
            length = limit
            if not retained:
                length = min(limit, max(0, through - 1))
            if length < window:
                eligible = units = 0
            else:
                eligible = min(rows, (rows // window) * length)
                full, tail = divmod(rows, length)
                units = full * (length - window + 1) + max(0, tail - window + 1)
    factors = []
    if not episodes:
        factors.append("episode_limit")
    if budget is not None and budget < worlds:
        factors.append("whole_tick")
    if not through:
        factors.append("cadence")
    if eligible < replay.min_size:
        factors.append("warmup")
    if units < required_units:
        factors.append("batch_unavailable" if units else "no_sampleable_units")
    return TrainingOpportunity(
        episodes,
        budget,
        worlds,
        more_ticks,
        more_rows,
        last if through else None,
        rows,
        eligible,
        units,
        replay.min_size,
        required_units,
        tuple(factors),
    )
