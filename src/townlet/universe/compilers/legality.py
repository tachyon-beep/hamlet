"""Lower checked legality predicates once and serve world-batched boolean masks."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal

import torch

from townlet.config.arena_config import FixedPlacement, GridArena, RandomSpawn
from townlet.substrate.base import SpatialSubstrate
from townlet.substrate.grid_geometry import DiscreteGridSubstrate
from townlet.universe.ast_codec import encode_ast
from townlet.universe.dto.action_metadata import RuntimeActionSpace
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError, CompilationMessage
from townlet.universe.parsed_pack import ParsedLevel
from townlet.universe.source_map import SourceMap, locate
from townlet.universe.stages import CompilationStage
from townlet.vfs.namespace import Symbol
from townlet.vfs.random_draws import DrawInstant
from townlet.vfs.registry import VariableRegistry
from townlet.vfs.vtc import expression_uses_draws
from townlet.world.affordance_layout import AffordanceLayout
from townlet.world.expression.ast_nodes import Constant
from townlet.world.expression.checked import Expr
from townlet.world.expression.context import CollectionRead, ExecutionContext
from townlet.world.expression.domain import ExpressionDomainError
from townlet.world.expression.evaluator import Evaluator, FoldedEvaluator
from townlet.world.expression.frame import Frame


@dataclass(frozen=True)
class Predicate:
    expression: Expr
    site: str
    uses_draws: bool
    #: The slot of the affordance whose ``available_when`` or ``requires`` this is (None for
    #: an action's ``when``): an affordance-scope read is that affordance's row.
    affordance_row: int | None

    def evaluate(
        self,
        *,
        live: torch.Tensor,
        registry: VariableRegistry,
        positions: torch.Tensor,
        layout: AffordanceLayout,
        substrate: SpatialSubstrate,
        draws: Callable[[], DrawInstant],
        collection_read: CollectionRead | None,
    ) -> torch.Tensor:
        expr = self.expression
        frame = Frame(live.shape[0], ())
        reads = {read.spelling: (read, self._read(read, registry)) for read in expr.reads}
        context = ExecutionContext(
            frame,
            reads,
            live.device,
            positions,
            layout,
            None,
            None,
            draws().stream(self.site, frame.shape) if self.uses_draws else None,
            substrate=substrate,
            variable_bounds=registry.variable_bounds,
            day_length=registry.day_length,
            interactions=None,
            collection_read=collection_read,
        )
        return FoldedEvaluator(frame, context, registry.program_literals).settled_live(expr.ast, site=self.site, live=live)

    def _read(self, read: Symbol, registry: VariableRegistry) -> torch.Tensor:
        """A registry variable, read by name (a meter is one)."""
        value = registry.get(read.name, reader="engine")
        if read.own_row:
            assert self.affordance_row is not None
            return value[:, self.affordance_row]
        return value


Gate = Predicate | Literal[False]


@dataclass(frozen=True)
class CompiledLegality:
    """Missing entries are literal true. Literal false needs no evaluator either.

    ``affordances`` gate availability (each affordance's ``available_when``), which masks
    INTERACT; ``requirements`` are each affordance's ``requires``, checked only when an
    interaction resolves and never part of the mask.
    """

    actions: tuple[tuple[int, Gate], ...]
    affordances: tuple[tuple[str, Gate], ...]
    requirements: tuple[tuple[str, Gate], ...]

    def to_plain(self) -> dict[str, object]:
        def encode(gate: Gate) -> object:
            return False if gate is False else encode_ast(gate.expression.ast)

        return {
            "actions": {str(k): encode(v) for k, v in self.actions},
            "affordances": {k: encode(v) for k, v in self.affordances},
            "requirements": {k: encode(v) for k, v in self.requirements},
        }


def lower_legality(
    level: ParsedLevel,
    runtime_actions: RuntimeActionSpace,
    checked: Mapping[str, Expr],
    *,
    source_map: SourceMap | None,
    substrate: SpatialSubstrate,
) -> CompiledLegality:
    def fold(expr: Expr, site: str, affordance_row: int | None) -> Gate | None:
        if isinstance(expr.ast, Constant):
            return None if expr.ast.value is True else False
        uses_draws = expression_uses_draws(expr.ast)
        if not expr.reads and not uses_draws and expr.rows == "scalar":
            # Position and collection reads have agent rows. Legality predicates
            # cannot read history, so a read-free scalar here is constant.
            frame = Frame(1, ())
            context = ExecutionContext(
                frame,
                {},
                torch.device("cpu"),
                None,
                None,
                None,
                None,
                None,
                substrate=None,
                variable_bounds=None,
                interactions=None,
                collection_read=None,
                day_length=level.settings.day_length,
            )
            try:
                value = Evaluator(frame, context).settled(expr.ast)
            except ExpressionDomainError:
                pass  # An undefined value is not a proof of either truth value.
            else:
                return None if bool(value.item()) else False
        return Predicate(expr, site, uses_draws, affordance_row)

    actions: dict[int, Gate] = {}
    for action in runtime_actions.actions:
        if action.enabled and action.source == "custom":
            site = f"actions:{action.name}:when"
            gate = fold(checked[site], site, None)
            if gate is not None:
                actions[action.id] = gate

    affordances: dict[str, Gate] = {}
    requirements: dict[str, Gate] = {}
    deployed = set(level.settings.enabled_affordances)
    for index, affordance in enumerate(level.affordances.affordances):
        if affordance.name in deployed:
            for field, gates in (("available_when", affordances), ("requires", requirements)):
                gate = fold(
                    checked[f"levels/{level.name}/affordances:affordances[{index}].{field}"],
                    f"affordances:{affordance.name}:{field}",
                    index,
                )
                if gate is not None:
                    gates[affordance.name] = gate

    grid = None
    if level.arena is not None and isinstance(level.arena.arena, GridArena):
        grid = level.arena.arena

    def can_interact_on_entry(name: str) -> bool:
        if affordances.get(name) is False:
            return False
        if grid is None:
            return True
        if isinstance(grid.spawn, RandomSpawn):
            return not grid.spawn.avoid_affordances
        target = grid.placement.affordances[name]
        if isinstance(target, FixedPlacement):
            return grid.spawn.at == target.at
        if target.zone is None:
            return True
        from townlet.universe.validation.grid_routes import isolated_placement

        spawn = tuple(int(c) for c in grid.spawn.at)
        return isolated_placement(((spawn, spawn),), grid, target) is not None

    def potentially_legal() -> bool:
        item_index = 0
        for action in runtime_actions.actions:
            if action.source == "item":
                # Item predicates bind one candidate at runtime. Only use constant
                # folding here, keeping disabled declarations in the source order.
                site = f"items:actions[{item_index}].where"
                item_index += 1
                if action.enabled and fold(checked[site], site, None) is not False:
                    return True
                continue
            if not action.enabled or actions.get(action.id) is False:
                continue
            if action.name == "INTERACT":
                if any(can_interact_on_entry(name) for name in deployed):
                    return True
            elif action.delta is None or not isinstance(substrate, DiscreteGridSubstrate):
                return True
            elif grid is not None and isinstance(grid.spawn, FixedPlacement):
                legal = torch.ones((1, 1), dtype=torch.bool, device="cpu")
                position = torch.tensor([grid.spawn.at], dtype=torch.long, device="cpu")
                delta = torch.tensor([action.delta], dtype=torch.long, device="cpu")
                substrate.mask_blocked_moves(legal, position, delta)
                if legal.item():
                    return True
            elif substrate.movement_is_possible(action.delta):
                return True
        return False

    if not potentially_legal():
        raise CompilationError(
            CompilationStage.LEVELS.label,
            [
                CompilationMessage(
                    code=ErrorCode.NO_LEGAL_ACTION,
                    message="No enabled action can be legal on this level at spawn. Enable a usable action or change its predicate.",
                    location=locate(source_map, f"levels/{level.name}/level:enabled_actions"),
                )
            ],
        )
    for name, baseline in level.evaluation.baselines.items():
        if baseline.kind != "constant":
            continue
        if not any(action.enabled and action.name == baseline.action for action in runtime_actions.actions):
            key = f"evaluation:baselines.{name}.action"
            raise CompilationError(
                CompilationStage.LEVELS.label,
                [
                    CompilationMessage(
                        code=ErrorCode.EVALUATION_BASELINE_ACTION,
                        message=f"Baseline {name!r} requires an enabled canonical action on {level.name!r}, got {baseline.action!r}.",
                        location=locate(source_map, f"levels/{level.name}/{key}", locate(source_map, key)),
                    )
                ],
            )
    return CompiledLegality(tuple(actions.items()), tuple(affordances.items()), tuple(requirements.items()))
