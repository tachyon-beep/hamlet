"""Lower a level's drive to a compiled reward program and evaluate it per world.

The drive supplies the extrinsic and shaping terms. The learner supplies
``intrinsic.weight`` and the discount for potential shaping. The compiler checks
each expression at its own origin and lowers the program once per level. The
artifact carries the program and re-lowers it on load. The runtime evaluates it.

Per world, on one transition (S1: every operation is per row):

- a ``step`` term pays as declared, on all live or only continuing transitions;
- a ``terminal`` term pays on the transition its terminal wins;
- a ``potential`` term pays ``gamma * Phi(s') - Phi(s)`` on every transition of a world live on
  entry, with ``Phi(s') := 0`` when a terminal fired.

The final expression consumes ``combined = (extrinsic + intrinsic) + shaping`` and its operands.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import torch

from townlet.config.drive_config import DriveConfig, DriveTerm, PotentialTerm, StepTerm, TerminalTerm
from townlet.config.intrinsic_config import IntrinsicStrategyConfig
from townlet.environment.reward_ledger import NonFiniteRewardError, composition_tensor
from townlet.universe.ast_codec import encode_ast
from townlet.universe.compilers.expressions import level_namespace
from townlet.universe.compilers.terminals import CompiledTerminals
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError, CompilationMessage
from townlet.universe.parsed_pack import ParsedPack
from townlet.universe.source_map import SourceMap
from townlet.universe.stages import CompilationStage
from townlet.vfs.namespace import REWARD_POTENTIAL, REWARD_TERM, Namespace, ReadContext, Symbol, SymbolKind
from townlet.vfs.random_draws import DrawInstant
from townlet.vfs.vtc import expression_uses_draws
from townlet.world.expression.ast_nodes import ASTNode, Constant, FunctionCall, Variable, walk_nodes
from townlet.world.expression.checked import Expr, ExpressionCheckError, Origin, check_expr
from townlet.world.expression.context import ExecutionContext
from townlet.world.expression.domain import ExpressionDomainError, expression_source
from townlet.world.expression.evaluator import BoundLiterals, Evaluator, FoldedEvaluator, same_device
from townlet.world.expression.frame import Frame
from townlet.world.expression.functions import FUNCTION_SPECS, REQUIRES_DAY_LENGTH, REQUIRES_POSITIONS

Ledger = Literal["extrinsic", "shaping"]
TermKind = Literal["step", "terminal", "potential"]
Eligibility = Literal["live", "continuing", "selected"]
DELIVERY = replace(
    REWARD_TERM,
    label="the delivered reward",
    variable_scopes=frozenset(),
    locals=dict.fromkeys(("combined", "extrinsic", "intrinsic", "shaping"), "float"),
    carries=frozenset(),
)


@dataclass(frozen=True)
class RewardTerm:
    id: str
    ledger: Ledger
    kind: TermKind
    eligibility: Eligibility
    terminal_index: int | None
    """Index into the level's ``CompiledTerminals.entries``; set exactly for a terminal term."""
    when: Expr | None
    """None: unconditional. A potential has no gate."""
    value: Expr
    weight: Expr | None
    """Folded unit weight, including the fixed potential coefficient, is represented by None."""
    uses_draws: bool

    @property
    def expressions(self) -> tuple[Expr, ...]:
        """What the term works out, in evaluation order. A folded part has no expression."""
        return tuple(expr for expr in (self.when, self.value, self.weight) if expr is not None)


@dataclass(frozen=True)
class CompiledRewards:
    level: str
    reward_id: str
    delivery: Expr
    novelty: Literal["live", "continuing"]
    terms: tuple[RewardTerm, ...]
    """The extrinsic terms, then the shaping terms, each in declared order."""
    gamma: float | None
    """The level learner's ``learner.algorithm.gamma``, bound at lowering; set exactly when a potential
    term exists. The drive never names it, so ``drive_hash`` does not cover it: the learner's does."""
    intrinsic: Literal["none", "curiosity"]
    base_weight: float | None
    """The curiosity base weight; None without curiosity."""
    weight: Expr | None
    """The intrinsic weight; None without curiosity or when it is the literal 1.0."""
    written_as: Mapping[str, str]
    """What each authored expression that calls a function stands for, by its pointer. The drive's
    and the learner's identities cover their text, folded terms included, so they take this instead."""

    @property
    def identity_delivery(self) -> bool:
        return isinstance(self.delivery.ast, Variable) and self.delivery.ast.name == "combined"

    @property
    def potentials(self) -> tuple[RewardTerm, ...]:
        return tuple(term for term in self.terms if term.kind == "potential")

    @property
    def reads(self) -> frozenset[Symbol]:
        """Every symbol the successor evaluation reads, bound once per evaluation point."""
        return frozenset(read for expr in self._exprs() for read in expr.reads)

    @property
    def potential_reads(self) -> frozenset[Symbol]:
        return frozenset(read for term in self.potentials for read in term.value.reads)

    @property
    def uses_day_length(self) -> bool:
        """Whether any payout expression depends on the resolved day length."""
        return any(REQUIRES_DAY_LENGTH in _requirements(expr.ast) for expr in self._exprs())

    def uses_positions(self, *, potentials_only: bool) -> bool:
        if potentials_only:
            exprs = [term.value for term in self.potentials]
        else:
            exprs = list(self._exprs())
        return any(REQUIRES_POSITIONS in _requirements(expr.ast) for expr in exprs)

    @property
    def world_expressions(self) -> tuple[Expr, ...]:
        """Each expression that can read the world, with its declaration's pointer as its origin. Delivery reads payments alone."""
        return tuple(self._exprs())

    def _exprs(self) -> Iterator[Expr]:
        for term in self.terms:
            yield from term.expressions
        if self.weight is not None:
            yield self.weight

    def to_plain(self) -> dict[str, object]:
        return {
            "reward_id": self.reward_id,
            "delivery": encode_ast(self.delivery.ast),
            "novelty": self.novelty,
            "terms": [
                {
                    "id": term.id,
                    "ledger": term.ledger,
                    "kind": term.kind,
                    "eligibility": term.eligibility,
                    "weight": None if term.weight is None else encode_ast(term.weight.ast),
                    "terminal_index": term.terminal_index,
                    "when": None if term.when is None else encode_ast(term.when.ast),
                    "value": encode_ast(term.value.ast),
                    "uses_draws": term.uses_draws,
                }
                for term in self.terms
            ],
            "gamma": self.gamma,
            "intrinsic": self.intrinsic,
            "base_weight": self.base_weight,
            "weight": None if self.weight is None else encode_ast(self.weight.ast),
        }

    def bind(self, *, worlds: int, device: torch.device) -> RewardRuntime:
        return RewardRuntime(self, worlds=worlds, device=device)


def _requirements(ast: ASTNode) -> frozenset[str]:
    found: set[str] = set()
    for node in walk_nodes((ast,)):
        if isinstance(node, FunctionCall):
            found.update(FUNCTION_SPECS[node.function_name].requires)
    return frozenset(found)


# -- runtime -------------------------------------------------------------------------------


@dataclass(frozen=True)
class RewardStep:
    delivered: torch.Tensor
    """float32 [N]: payment after the authored delivery calculation."""
    intrinsic_weight: torch.Tensor
    """float32 [N]: the authored intrinsic weight at the successor, ones without curiosity."""
    components: dict[str, torch.Tensor]
    terms: torch.Tensor
    """float32 [T, N], fresh: each authored term's paid contribution, in program term order."""
    values: torch.Tensor
    """float32 [T, N]: eligible values before weights, including zero-weight rows."""
    weights: torch.Tensor
    """float32 [T, N]: realised coefficients, in the same order."""
    fired: torch.Tensor
    """bool [T, N], fresh: where each term paid (its eligibility and ``when``; a potential, every active world)."""
    potentials: torch.Tensor
    """float32 [P, N], fresh: each potential term's entry Phi(s), in potential order."""


class RewardRuntime:
    """A level's reward program bound to a world batch and a device, with its literals folded."""

    def __init__(self, program: CompiledRewards, *, worlds: int, device: torch.device) -> None:
        self.program = program
        self.worlds = worlds
        self.device = torch.device(device)
        self.reads = program.reads
        self.potential_reads = program.potential_reads
        self.uses_positions = program.uses_positions(potentials_only=False)
        self.potential_uses_positions = program.uses_positions(potentials_only=True)
        self.has_potential = bool(program.potentials)
        self.active_ledgers: frozenset[str] = frozenset(term.ledger for term in program.terms)
        if program.intrinsic != "none":
            self.active_ledgers |= {"intrinsic"}
        self.uses_draws = any(expression_uses_draws(expr.ast) for expr in program._exprs())
        self._zero = torch.zeros(worlds, dtype=torch.float32, device=self.device)
        self._one = torch.ones_like(self._zero)
        expressions = (*program._exprs(), program.delivery)
        self._literals: dict[int, torch.Tensor] = {
            id(expr): torch.full((worlds,), float(expr.ast.value), dtype=torch.float32, device=self.device)
            for expr in expressions
            if isinstance(expr.ast, Constant) and not isinstance(expr.ast.value, bool | str)
        }
        # Every literal inside an expression, as ``Evaluator.visit_constant`` would make it each step.
        self._constants = BoundLiterals((expr.ast for expr in expressions), device=self.device)

    # Evaluation ---------------------------------------------------------------------------

    def _evaluate(
        self,
        context: ExecutionContext,
        evaluator: Evaluator,
        expr: Expr,
        *,
        site: str,
        term: str,
        live: torch.Tensor,
        draws: DrawInstant | None,
    ) -> torch.Tensor:
        literal = self._literals.get(id(expr))
        if literal is not None:
            return literal
        if draws is not None and expression_uses_draws(expr.ast):
            stream_context = replace(context, draws=draws.stream(site, context.frame.shape))
            evaluator = FoldedEvaluator(stream_context.frame, stream_context, self._constants)
        try:
            value = evaluator.settled_live(expr.ast, site=site, live=live)
        except ExpressionDomainError as exc:
            lane = exc.worlds[0]
            operands: dict[str, object] = {read.spelling: context.get(read.spelling)[lane].tolist() for read in expr.reads}
            raise NonFiniteRewardError.at_site(
                f"Level {self.program.level!r} drive term {term!r} lane {lane}: "
                f"{site} is outside its domain, so its value is undefined. {exc}",
                site=site,
                lane=lane,
                operands=operands,
            ) from exc
        if value.dtype == torch.bool:
            return value
        return value.to(dtype=torch.float32)

    def potential(self, context: ExecutionContext, *, active: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Each potential term's Phi over the context's state, float32 [N], in term order."""
        evaluator = FoldedEvaluator(context.frame, context, self._constants)
        return tuple(
            self._evaluate(context, evaluator, term.value, site=f"drive:{term.id}:value", term=term.id, live=active, draws=None)
            for term in self.program.potentials
        )

    def apply(
        self,
        context: ExecutionContext,
        *,
        draws: Callable[[], DrawInstant],
        winner: torch.Tensor,
        active: torch.Tensor,
        phi_entry: tuple[torch.Tensor, ...] | None,
        intrinsic_raw: torch.Tensor,
        runtime_intrinsic_scale: torch.Tensor,
    ) -> RewardStep:
        """One transition's reward for every world, evaluated over the successor in ``context``."""
        runtime_scale = runtime_intrinsic_scale
        if not isinstance(runtime_scale, torch.Tensor):
            raise TypeError("runtime_intrinsic_scale must be a torch.Tensor")
        if runtime_scale.shape != (self.worlds,):
            raise ValueError(f"runtime_intrinsic_scale must have shape ({self.worlds},), got {tuple(runtime_scale.shape)}")
        if runtime_scale.dtype != torch.float32:
            raise TypeError("runtime_intrinsic_scale must have dtype torch.float32")
        if not same_device(intrinsic_raw.device, self.device):
            raise RuntimeError(f"Intrinsic tensor on {intrinsic_raw.device} but the reward program on {self.device}")
        if not same_device(runtime_scale.device, self.device):
            raise RuntimeError(f"runtime_intrinsic_scale on {runtime_scale.device} but the reward program on {self.device}")
        if self.has_potential and phi_entry is None:
            raise ValueError("A reward program with potential terms needs the entry potentials")

        program = self.program
        instant: DrawInstant | None = None
        if self.uses_draws:
            instant = draws()
        evaluator = FoldedEvaluator(context.frame, context, self._constants)
        done_now = winner >= 0
        stepping = active & ~done_now
        ledgers: dict[str, torch.Tensor] = {}
        paid: list[torch.Tensor] = []
        values: list[torch.Tensor] = []
        weights: list[torch.Tensor] = []
        fired: list[torch.Tensor] = []
        potentials = iter(phi_entry or ())
        potential_inputs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for term in program.terms:
            coefficient = self._one
            if term.kind == "potential":
                assert program.gamma is not None
                successor = self._evaluate(
                    context, evaluator, term.value, site=f"drive:{term.id}:value", term=term.id, live=stepping, draws=None
                )
                live = active
                successor = torch.where(done_now, self._zero, successor)
                entry = next(potentials)
                potential_inputs[term.id] = (entry, successor)
                base = torch.where(live, program.gamma * successor - entry, self._zero)
            else:
                if term.eligibility == "selected":
                    live = active & (winner == term.terminal_index)
                elif term.eligibility == "live":
                    live = active
                else:
                    live = stepping
                if term.when is not None:
                    gate = self._evaluate(
                        context, evaluator, term.when, site=f"drive:{term.id}:when", term=term.id, live=live, draws=instant
                    )
                    live = live & gate
                value = self._evaluate(
                    context, evaluator, term.value, site=f"drive:{term.id}:value", term=term.id, live=live, draws=instant
                )
                base = torch.where(live, value, self._zero)
                if term.weight is not None:
                    weight = self._evaluate(
                        context, evaluator, term.weight, site=f"drive:{term.id}:weight", term=term.id, live=live, draws=instant
                    )
                    coefficient = torch.where(live, weight, self._zero)
            contribution = base
            if term.weight is not None:
                contribution = base * coefficient
            values.append(base)
            weights.append(coefficient)
            paid.append(contribution)
            fired.append(live)
            # The first contribution stands as itself. Adding a leading zero can change its sign bit.
            if term.ledger in ledgers:
                ledgers[term.ledger] = ledgers[term.ledger] + contribution
            else:
                ledgers[term.ledger] = contribution
        for ledger in ("extrinsic", "shaping"):
            if ledger not in ledgers:
                ledgers[ledger] = self._zero
        extrinsic, shaping = ledgers["extrinsic"], ledgers["shaping"]

        raw = intrinsic_raw.clone()
        scale = runtime_scale.clone()
        if program.novelty == "live":
            novelty_live = active
        else:
            novelty_live = stepping
        if program.intrinsic == "none":
            novelty_live = torch.zeros_like(active)
            intrinsic = torch.zeros_like(raw)
            weight = torch.ones_like(raw)
            intrinsic_raw_weighted = torch.zeros_like(raw)
        else:
            assert program.base_weight is not None
            intrinsic = raw * scale * program.base_weight
            if program.weight is None:
                weight = torch.ones_like(raw)
            else:
                weight = self._evaluate(
                    context, evaluator, program.weight, site="learner:intrinsic.weight", term="intrinsic", live=novelty_live, draws=instant
                )
                # Keep finite diagnostic weights, but never publish a bad operand outside the gate.
                weight = torch.where(novelty_live | weight.isfinite(), weight, self._zero)
                intrinsic = intrinsic * weight
            intrinsic = torch.where(novelty_live, intrinsic, self._zero)
            intrinsic_raw_weighted = raw * program.base_weight

        # A nonfinite addend or intermediate float32 sum cannot become finite by further addition.
        # Check before a delivery cap or a constant could hide one. Cross the device only once here.
        ordinary = extrinsic + intrinsic
        subtotal = ordinary + shaping
        finite = subtotal.isfinite() & raw.isfinite() & scale.isfinite() & intrinsic_raw_weighted.isfinite()
        if bool((~finite | (scale < 0)).any()):
            invalid = (~finite).nonzero().flatten()
            if invalid.numel():
                self._refuse(
                    int(invalid[0]), values, weights, paid, potential_inputs, subtotal, extrinsic, intrinsic, shaping, raw, scale, weight
                )
            raise ValueError("runtime_intrinsic_scale must contain only finite nonnegative values")

        if program.identity_delivery:
            delivered = subtotal
        else:
            inputs = {"combined": subtotal, "extrinsic": extrinsic, "intrinsic": intrinsic, "shaping": shaping}
            bound = {symbol.name: (symbol, inputs[symbol.name]) for symbol in program.delivery.reads}
            delivery_context = replace(context, reads=bound)
            amount = self._evaluate(
                delivery_context,
                FoldedEvaluator(context.frame, delivery_context, self._constants),
                program.delivery,
                site="drive:delivery",
                term="delivery",
                live=active,
                draws=None,
            )
            delivered = torch.where(active, amount, self._zero)
            if not bool(delivered.isfinite().all()):
                lane = int((~delivered.isfinite()).nonzero()[0, 0])
                error = NonFiniteRewardError.at_site(
                    f"Level {program.level!r} drive:delivery lane {lane}: non-finite delivered reward",
                    lane=lane,
                    site="drive:delivery",
                    operands={key: float(value[lane]) for key, value in inputs.items()},
                )
                error.add_note(f"operation deliver{expression_source(program.delivery.ast)}")
                raise error

        extrinsic_ledger, intrinsic_ledger, shaping_ledger = extrinsic.double(), intrinsic.double(), shaping.double()
        adjustment = delivered.double() - subtotal.double()
        residual = composition_tensor(
            delivered,
            extrinsic_ledger,
            intrinsic_ledger,
            shaping_ledger,
            adjustment,
            ordinary=ordinary,
            subtotal=subtotal,
            active_ledgers=self.active_ledgers,
            identity_delivery=program.identity_delivery,
        )
        components = {
            "extrinsic": extrinsic_ledger,
            "intrinsic": intrinsic_ledger,
            "intrinsic_raw": intrinsic_raw_weighted,
            "provider_intrinsic_raw": raw,
            "runtime_intrinsic_scale": scale,
            "intrinsic_fired": novelty_live.clone(),
            "shaping": shaping_ledger,
            "subtotal": subtotal.clone(),
            "adjustment": adjustment,
            "composition": residual,
        }
        empty = torch.zeros((0, self.worlds), device=self.device)
        return RewardStep(
            delivered,
            weight,
            components,
            terms=torch.stack(paid) if paid else empty,
            values=torch.stack(values) if values else empty,
            weights=torch.stack(weights) if weights else empty,
            fired=torch.stack(fired) if fired else empty.bool(),
            potentials=torch.stack(phi_entry) if phi_entry else empty,
        )

    def _refuse(
        self,
        lane: int,
        values: Sequence[torch.Tensor],
        weights: Sequence[torch.Tensor],
        paid: Sequence[torch.Tensor],
        potential_inputs: dict[str, tuple[torch.Tensor, torch.Tensor]],
        subtotal: torch.Tensor,
        extrinsic: torch.Tensor,
        intrinsic: torch.Tensor,
        shaping: torch.Tensor,
        raw: torch.Tensor,
        scale: torch.Tensor,
        weight: torch.Tensor,
    ) -> None:
        """Locate the first bad operation on refusal, using only already realised operands."""
        culprit = "the delivered sum"
        site = "drive:combined"
        operation = "(extrinsic + intrinsic) + shaping"
        expressions: tuple[Expr | None, ...]
        source_fields: tuple[str, ...] = ()
        operands: dict[str, object] = {
            "extrinsic": float(extrinsic[lane]),
            "intrinsic": float(intrinsic[lane]),
            "shaping": float(shaping[lane]),
            "provider_raw": float(raw[lane]),
            "runtime_intrinsic_scale": float(scale[lane]),
        }
        value = float(subtotal[lane])
        partial: dict[str, torch.Tensor] = {}
        for term, base, coefficient, contribution in zip(self.program.terms, values, weights, paid, strict=True):
            if not bool(torch.isfinite(contribution[lane])):
                site = f"drive:{term.id}:contribution"
                culprit, value = f"term {term.id!r}", float(contribution[lane])
                operands.update(value=float(base[lane]), weight=float(coefficient[lane]))
                expressions = term.value, term.weight
                if term.kind == "potential":
                    operation = "gamma * successor - entry"
                    source_fields = ("learner:algorithm.gamma",)
                    entry, successor = potential_inputs[term.id]
                    operands.update(gamma=self.program.gamma, entry=float(entry[lane]), successor=float(successor[lane]))
                else:
                    operation = "value * weight"
                break
            if term.ledger in partial:
                previous = partial[term.ledger]
            else:
                previous = self._zero[lane]
            partial[term.ledger] = previous + contribution[lane]
            if not bool(torch.isfinite(partial[term.ledger])):
                site = f"drive:{term.ledger}:{term.id}"
                culprit, value = f"{term.ledger} sum at term {term.id!r}", float(partial[term.ledger])
                operands.update(previous=float(previous), contribution=float(contribution[lane]))
                operation = "previous + contribution"
                expressions = term.value, term.weight
                break
        else:
            if not all(bool(x[lane].isfinite()) for x in (intrinsic, raw, scale)) or (
                self.program.base_weight is not None and not bool((raw[lane] * self.program.base_weight).isfinite())
            ):
                site, culprit = "learner:intrinsic", "term 'intrinsic'"
                operands.update(weight=float(weight[lane]), base_weight=self.program.base_weight)
                operation = "provider_raw * runtime_intrinsic_scale * base_weight * weight"
                expressions = (self.program.weight,)
                source_fields = ("learner:intrinsic.base_weight",)
            else:
                # The combined sum failed before delivery. Locate its actual
                # contributors, including when a delivery cap would hide it.
                expressions = tuple(
                    expr
                    for term, amount in zip(self.program.terms, paid, strict=True)
                    if bool(amount[lane])
                    for expr in (term.value, term.weight)
                )
                if bool(intrinsic[lane]):
                    expressions += (self.program.weight,)
                    source_fields = ("learner:intrinsic.base_weight",)
        detail = ", ".join(f"{key}={item!r}" for key, item in operands.items())
        error = NonFiniteRewardError.at_site(
            f"Level {self.program.level!r} drive {culprit} lane {lane}: non-finite reward {value!r} ({detail})",
            site=site,
            lane=lane,
            operands=operands,
        )
        error.add_note(f"operation {operation}")
        error.source_fields = source_fields
        for expr in expressions:
            if expr is not None:
                error.add_note(f"operand{expression_source(expr.ast)}")
        raise error


# -- lowering ------------------------------------------------------------------------------
#
# Each authored term is checked at its own origin (``levels/<L>/drive:<list>[i].<field>``) in the
# level's namespace, and every refusal of the drive is collected before the level refuses.


class _Folded:
    """A ``when`` that is literal true: the term is unconditional."""


_UNCONDITIONAL = _Folded()


class _Lowering:
    def __init__(
        self, level: str, namespace: Namespace, experiment_dir: Path, source_map: SourceMap | None, terminals: CompiledTerminals
    ) -> None:
        self.namespace = namespace
        self.term_context = replace(REWARD_TERM, locals=dict.fromkeys(terminals.bindings, "bool"))
        self.experiment_dir = experiment_dir
        self.source_map = source_map
        self.prefix = f"levels/{level}/drive:"
        self.day_length: int | None = None
        if namespace.function_facts is not None:
            self.day_length = namespace.function_facts.day_lengths[level]
        self.problems: list[CompilationMessage] = []
        self.written_as: dict[str, str] = {}

    def locate(self, key: str) -> tuple[Origin, str]:
        """The authored origin of ``key`` (its pointer kept as the key) and its ``path:line``."""
        origin = Origin(self.experiment_dir, 1, 1, key)
        location = key
        if self.source_map is not None:
            found = self.source_map.lookup_origin(key)
            if found is not None:
                origin = replace(found, pointer=key)
            location = origin.location
        return origin, location

    def refuse(self, message: str, key: str, code: ErrorCode = ErrorCode.DRIVE_TERM) -> None:
        self.problems.append(CompilationMessage(code=code, message=f"{key}: {message}", location=self.locate(key)[1]))

    def check(self, text: str, key: str, context: ReadContext, expected: Literal["numeric", "bool"]) -> Expr | None:
        origin, location = self.locate(key)
        try:
            expr = check_expr(text, origin, context, self.namespace)
        except ExpressionCheckError as exc:
            for code, message in exc.problems:
                # A syntax or indexing problem is a malformed term; a named refusal keeps its own code.
                if code is None or code in {ErrorCode.EXPRESSION_SYNTAX, ErrorCode.EXPRESSION_INDEX}:
                    code = ErrorCode.DRIVE_TERM
                self.problems.append(CompilationMessage(code=code, message=message, location=location))
            return None
        if context is DELIVERY and any(read.kind != SymbolKind.LOCAL for read in expr.reads):
            message = f"{key}: delivery can read only combined, extrinsic, intrinsic and shaping."
        elif expr.rows not in {"scalar", "agent"}:
            message = f"{key}: {context.label} does not admit {expr.rows}-shaped values."
        elif (expr.type not in {"int", "float"}) if expected == "numeric" else (expr.type != "bool"):
            message = f"{key}: expression {text!r} is {expr.type}, not {expected}."
        else:
            if expr.written_as is not None:
                self.written_as[key] = expr.written_as
            # Diagnostics above locate the authored line. The product keeps only the field's
            # pointer: the source map is not in the artifact, and load must re-lower identically.
            return replace(expr, origin=Origin(self.experiment_dir, None, None, key))
        self.problems.append(CompilationMessage(code=ErrorCode.DRIVE_TERM, message=message, location=location))
        return None

    def gate(self, term: StepTerm | TerminalTerm, key: str) -> Expr | _Folded | None:
        """The checked ``when``: literal true folds to unconditional; literal false refuses."""
        when = self.check(term.when, key, self.term_context, "bool")
        if when is None:
            return None
        truth = _constant_truth(when, day_length=self.day_length)
        if truth is True:
            return _UNCONDITIONAL
        if truth is False:
            self.refuse(f"term {term.id!r} is gated by {term.when!r}, which is always false, so it can never pay. Remove the term.", key)
            return None
        return when

    def term(self, term: DriveTerm, ledger: Ledger, index: int, terminal_index: int | None) -> RewardTerm | None:
        key = f"{self.prefix}{ledger}[{index}]"
        if isinstance(term, PotentialTerm):
            # Phi is evaluated over the entry state and over the successor: no draw, no interaction.
            phi = self.check(term.value, f"{key}.value", REWARD_POTENTIAL, "numeric")
            if phi is None:
                return None
            return RewardTerm(term.id, ledger, term.kind, "live", None, None, phi, None, False)
        when = self.gate(term, f"{key}.when")
        value = self.check(term.value, f"{key}.value", self.term_context, "numeric")
        weight = self.check(term.weight, f"{key}.weight", self.term_context, "numeric")
        if when is None or value is None or weight is None:
            return None
        gate = None if isinstance(when, _Folded) else when
        uses_draws = any(expression_uses_draws(expr.ast) for expr in (gate, value, weight) if expr is not None)
        if isinstance(weight.ast, Constant) and weight.ast.value == 1:
            weight = None
        eligibility: Eligibility
        if isinstance(term, StepTerm):
            eligibility = term.eligibility
        else:
            eligibility = "selected"
        return RewardTerm(term.id, ledger, term.kind, eligibility, terminal_index, gate, value, weight, uses_draws)

    def terminal_index(self, term: TerminalTerm, key: str, terminals: CompiledTerminals) -> int | None:
        authored = {terminals.entries[index].id: index for index in terminals.stops}
        if term.terminal in authored:
            return authored[term.terminal]
        if not authored:
            message = (
                f"term {term.id!r} names terminal {term.terminal!r}, but this level authors no terminals: a terminal term "
                "pays only on the transition an authored terminal wins."
            )
        else:
            message = f"term {term.id!r} names unknown terminal {term.terminal!r} (this level's authored terminals: {sorted(authored)})."
        self.refuse(message, key, ErrorCode.TERMINAL_REWARD)
        return None


def _constant_truth(expr: Expr, *, day_length: int | None) -> bool | None:
    """The value of a gate that reads nothing and draws nothing, or None when it depends on the world."""
    if isinstance(expr.ast, Constant):
        return bool(expr.ast.value)
    if expr.reads or expression_uses_draws(expr.ast) or expr.rows != "scalar":
        return None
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
        day_length=day_length,
    )
    try:
        value = Evaluator(frame, context).settled(expr.ast)
    except ExpressionDomainError:
        return None  # An undefined value is not a proof of either truth value.
    return bool(value.item())


def lower_rewards(raw: ParsedPack, level_name: str, terminals: CompiledTerminals, *, source_map: SourceMap | None) -> CompiledRewards:
    """The level's drive as a reward program, every term checked at its authored origin.

    A potential term's discount is the level learner's: both families are level families, in
    scope here, and both gate resume."""
    level = raw.levels[level_name]
    brain = raw.brain_for_level(level)
    if brain.reward != level.drive.id:
        key = f"levels/{level_name}/brain:reward"
        origin = None
        if source_map is not None:
            origin = source_map.lookup_origin(key)
        raise CompilationError(
            CompilationStage.LEVELS.label,
            [
                CompilationMessage(
                    code=ErrorCode.DRIVE_TERM,
                    message=f"{key}: unknown reward {brain.reward!r}. This level declares drive.id {level.drive.id!r}.",
                    location=origin.location if origin else key,
                )
            ],
        )
    return lower_drive(
        level.drive,
        curiosity=level.learner.intrinsic,
        level=level_name,
        namespace=level_namespace(raw, level_name),
        terminals=terminals,
        gamma=level.learner.algorithm.gamma,
        experiment_dir=raw.experiment_dir,
        source_map=source_map,
    )


def lower_drive(
    drive: DriveConfig,
    *,
    curiosity: IntrinsicStrategyConfig,
    level: str,
    namespace: Namespace,
    terminals: CompiledTerminals,
    gamma: float,
    experiment_dir: Path,
    source_map: SourceMap | None,
) -> CompiledRewards:
    """Lower one drive declaration in ``level``'s namespace (``lower_rewards`` supplies it from the pack).

    ``gamma`` is the level learner's discount. The program carries it only when a potential term
    exists, so a drive without one lowers identically under any learner."""
    lowering = _Lowering(level, namespace, experiment_dir, source_map, terminals)
    prefix = lowering.prefix
    terms: list[RewardTerm] = []
    first_key: dict[str, str] = {}
    ledgers: tuple[tuple[Ledger, Sequence[DriveTerm]], ...] = (("extrinsic", drive.extrinsic), ("shaping", drive.shaping))
    for ledger, authored_terms in ledgers:
        for index, authored_term in enumerate(authored_terms):
            key = f"{prefix}{ledger}[{index}]"
            if authored_term.id in first_key:
                lowering.refuse(f"duplicate term id {authored_term.id!r}, first declared at {first_key[authored_term.id]}.", f"{key}.id")
            else:
                first_key[authored_term.id] = key
            terminal_index: int | None = None
            if isinstance(authored_term, TerminalTerm):
                terminal_index = lowering.terminal_index(authored_term, f"{key}.terminal", terminals)
                if terminal_index is None:
                    continue
            lowered = lowering.term(authored_term, ledger, index, terminal_index)
            if lowered is not None:
                terms.append(lowered)
    delivery = lowering.check(drive.delivery, f"{prefix}delivery", DELIVERY, "numeric")

    intrinsic: Literal["none", "curiosity"] = "none"
    base_weight: float | None = None
    weight: Expr | None = None
    if curiosity.strategy != "none":
        intrinsic = "curiosity"
        base_weight = float(curiosity.base_weight)
        weight = lowering.check(curiosity.weight, f"levels/{level}/learner:intrinsic.weight", lowering.term_context, "numeric")
        if weight is not None and isinstance(weight.ast, Constant) and weight.ast.value == 1:
            weight = None  # literal 1.0: the published weight is ones and the intrinsic term is unscaled

    if lowering.problems:
        raise CompilationError(CompilationStage.LEVELS.label, lowering.problems)
    # The discount is a product of the program only where a potential pays it.
    bound_gamma: float | None = None
    if any(term.kind == "potential" for term in terms):
        bound_gamma = gamma
    assert delivery is not None
    return CompiledRewards(
        level=level,
        reward_id=drive.id,
        delivery=delivery,
        novelty=drive.novelty,
        terms=tuple(terms),
        gamma=bound_gamma,
        intrinsic=intrinsic,
        base_weight=base_weight,
        weight=weight,
        written_as=lowering.written_as,
    )
