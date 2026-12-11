"""Lower a level's drive to a compiled reward program and evaluate it per world.

The program is a list of checked terms, each booked to the extrinsic or the shaping ledger
column, plus the intrinsic weight. The compiler lowers it once per level from the drive
declaration's authored terms, checking each expression at its own origin; the artifact carries
it and re-lowers it on load; the runtime evaluates it and compiles nothing.

Per world, on one transition (S1: every operation is per row):

- a ``step`` term pays on a world live on entry where no terminal fired;
- a ``terminal`` term pays on the transition its terminal wins;
- a ``potential`` term pays ``gamma * Phi(s') - Phi(s)`` on every transition of a world live on
  entry, with ``Phi(s') := 0`` when a terminal fired.

``delivered = (extrinsic + intrinsic) + shaping``, the association the ledger has always used.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, Literal

import torch

from townlet.config.drive_config import DriveConfig, DriveTerm, PotentialTerm, StepTerm, TerminalTerm
from townlet.environment.reward_ledger import NonFiniteRewardError
from townlet.universe.ast_codec import encode_ast
from townlet.universe.compilers.expressions import level_namespace
from townlet.universe.compilers.terminals import AuthoredTerminal, CompiledTerminals, LoweredTerminal
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError, CompilationMessage
from townlet.universe.raw_configs_v21 import RawConfigsV21
from townlet.universe.source_map import SourceMap
from townlet.universe.stages import CompilationStage
from townlet.vfs.namespace import REWARD_POTENTIAL, REWARD_TERM, Namespace, ReadContext, Symbol
from townlet.vfs.random_draws import DrawInstant
from townlet.vfs.vtc import expression_uses_draws
from townlet.world.expression.ast_nodes import ASTNode, Constant, FunctionCall
from townlet.world.expression.checked import Expr, ExpressionCheckError, Origin, check_expr
from townlet.world.expression.context import ExecutionContext
from townlet.world.expression.domain import ExpressionDomainError, Typed
from townlet.world.expression.evaluator import Evaluator
from townlet.world.expression.frame import Frame
from townlet.world.expression.functions import FUNCTION_SPECS, REQUIRES_POSITIONS

Ledger = Literal["extrinsic", "shaping"]
TermKind = Literal["step", "terminal", "potential"]


@dataclass(frozen=True)
class RewardTerm:
    id: str
    ledger: Ledger
    kind: TermKind
    terminal_index: int | None
    """Index into the level's ``CompiledTerminals.entries``; set exactly for a terminal term."""
    when: Expr | None
    """None: unconditional. A potential has no gate."""
    value: Expr
    uses_draws: bool


@dataclass(frozen=True)
class CompiledRewards:
    level: str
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

    def uses_positions(self, *, potentials_only: bool) -> bool:
        if potentials_only:
            exprs = [term.value for term in self.potentials]
        else:
            exprs = list(self._exprs())
        return any(REQUIRES_POSITIONS in _requirements(expr.ast) for expr in exprs)

    def _exprs(self) -> Iterator[Expr]:
        for term in self.terms:
            if term.when is not None:
                yield term.when
            yield term.value
        if self.weight is not None:
            yield self.weight

    def to_plain(self) -> dict[str, object]:
        return {
            "terms": [
                {
                    "id": term.id,
                    "ledger": term.ledger,
                    "kind": term.kind,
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
    pending: list[Any] = [ast]
    while pending:
        value = pending.pop()
        if isinstance(value, FunctionCall):
            spec = FUNCTION_SPECS.get(value.function_name)
            if spec is not None:
                found.update(spec.requires)
        if isinstance(value, ASTNode):
            pending.extend(getattr(value, field.name) for field in fields(value))
        elif isinstance(value, list | tuple):
            pending.extend(value)
    return frozenset(found)


# -- runtime -------------------------------------------------------------------------------


@dataclass(frozen=True)
class RewardStep:
    delivered: torch.Tensor
    """float32 [N]: ``(extrinsic + intrinsic) + shaping``."""
    intrinsic_weight: torch.Tensor
    """float32 [N]: the authored intrinsic weight at the successor, ones without curiosity."""
    components: dict[str, torch.Tensor]
    terms: torch.Tensor
    """float32 [T, N], fresh: each authored term's paid contribution, in program term order."""
    fired: torch.Tensor
    """bool [T, N], fresh: where each term paid (its eligibility and ``when``; a potential, every active world)."""
    potentials: torch.Tensor
    """float32 [P, N], fresh: each potential term's entry Phi(s), in potential order."""


class _FoldedEvaluator(Evaluator):
    """An evaluator serving the program's numeric literals from tensors made once at bind."""

    def __init__(self, frame: Frame, context: ExecutionContext, literals: dict[int, Typed]) -> None:
        super().__init__(frame, context)
        self._folded = literals

    def visit_constant(self, node: Constant) -> Typed:
        folded = self._folded.get(id(node))
        if folded is None:
            return super().visit_constant(node)
        return folded


def _constants(ast: ASTNode) -> Iterator[Constant]:
    pending: list[Any] = [ast]
    while pending:
        value = pending.pop()
        if isinstance(value, Constant):
            yield value
        elif isinstance(value, ASTNode):
            pending.extend(getattr(value, field.name) for field in fields(value))
        elif isinstance(value, list | tuple):
            pending.extend(value)


def _same_device(a: torch.device, b: torch.device) -> bool:
    if a.type != b.type:
        return False
    if a.type == "cuda":
        return (a.index if a.index is not None else 0) == (b.index if b.index is not None else 0)
    return True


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
        self.uses_draws = any(expression_uses_draws(expr.ast) for expr in program._exprs())
        self._zero = torch.zeros(worlds, dtype=torch.float32, device=self.device)
        self._literals: dict[int, torch.Tensor] = {
            id(expr): torch.full((worlds,), float(expr.ast.value), dtype=torch.float32, device=self.device)
            for expr in program._exprs()
            if isinstance(expr.ast, Constant) and not isinstance(expr.ast.value, bool | str)
        }
        # Every literal inside an expression, as ``Evaluator.visit_constant`` would make it each step.
        lead = (1,) * Frame(worlds, ()).lead
        self._constants: dict[int, Typed] = {
            id(node): Typed(torch.tensor(node.value, device=self.device).reshape(lead), type(node.value).__name__, 0, None)
            for expr in program._exprs()
            for node in _constants(expr.ast)
            if not isinstance(node.value, str)
        }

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
            evaluator = _FoldedEvaluator(stream_context.frame, stream_context, self._constants)
        try:
            value = evaluator.settled_live(expr.ast, site=site, live=live)
        except ExpressionDomainError as exc:
            lane = exc.worlds[0]
            raise NonFiniteRewardError(
                f"Level {self.program.level!r} drive term {term!r} lane {lane}: {site} is outside its domain, so its value is undefined"
            ) from exc
        if value.dtype == torch.bool:
            return value
        return value.to(dtype=torch.float32)

    def potential(self, context: ExecutionContext, *, active: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Each potential term's Phi over the context's state, float32 [N], in term order."""
        evaluator = _FoldedEvaluator(context.frame, context, self._constants)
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
        if not _same_device(intrinsic_raw.device, self.device):
            raise RuntimeError(f"Intrinsic tensor on {intrinsic_raw.device} but the reward program on {self.device}")
        if not _same_device(runtime_scale.device, self.device):
            raise RuntimeError(f"runtime_intrinsic_scale on {runtime_scale.device} but the reward program on {self.device}")
        if self.has_potential and phi_entry is None:
            raise ValueError("A reward program with potential terms needs the entry potentials")

        program = self.program
        instant: DrawInstant | None = None
        if self.uses_draws:
            instant = draws()
        evaluator = _FoldedEvaluator(context.frame, context, self._constants)
        done_now = winner >= 0
        stepping = active & ~done_now
        ledgers: dict[str, torch.Tensor] = {}
        paid: list[tuple[str, torch.Tensor]] = []
        fired: list[torch.Tensor] = []
        potentials = iter(phi_entry or ())
        for term in program.terms:
            if term.kind == "potential":
                assert program.gamma is not None
                # Phi(s') := 0 on the transition a terminal wins, so only a stepping world's
                # successor potential is ever read: a terminating world's is outside the live mask.
                successor = self._evaluate(
                    context, evaluator, term.value, site=f"drive:{term.id}:value", term=term.id, live=stepping, draws=None
                )
                contribution = torch.where(
                    active, program.gamma * torch.where(done_now, self._zero, successor) - next(potentials), self._zero
                )
                fired.append(active)
            else:
                if term.kind == "step":
                    eligible = stepping
                else:
                    eligible = active & (winner == term.terminal_index)
                live = eligible
                if term.when is not None:
                    gate = self._evaluate(
                        context, evaluator, term.when, site=f"drive:{term.id}:when", term=term.id, live=eligible, draws=instant
                    )
                    live = eligible & gate
                value = self._evaluate(
                    context, evaluator, term.value, site=f"drive:{term.id}:value", term=term.id, live=live, draws=instant
                )
                contribution = torch.where(live, value, self._zero)
                fired.append(live)
            paid.append((term.id, contribution))
            # A ledger's first contribution stands as itself: ``0.0 + x`` would turn a -0.0 into +0.0.
            if term.ledger in ledgers:
                ledgers[term.ledger] = ledgers[term.ledger] + contribution
            else:
                ledgers[term.ledger] = contribution
        for ledger in ("extrinsic", "shaping"):
            if ledger not in ledgers:
                ledgers[ledger] = torch.zeros_like(self._zero)
        extrinsic, shaping = ledgers["extrinsic"], ledgers["shaping"]

        raw = intrinsic_raw.clone()
        scale = runtime_scale.clone()
        if program.intrinsic == "none":
            intrinsic = torch.zeros_like(raw)
            weight = torch.ones(self.worlds, device=self.device)
            intrinsic_raw_weighted = torch.zeros_like(raw)
        else:
            assert program.base_weight is not None
            intrinsic = raw * scale * program.base_weight
            if program.weight is None:
                weight = torch.ones(self.worlds, device=self.device)
            else:
                weight = self._evaluate(
                    context, evaluator, program.weight, site="drive:intrinsic.weight", term="intrinsic", live=stepping, draws=instant
                )
                intrinsic = intrinsic * weight
                if id(program.weight) in self._literals:
                    weight = weight.clone()  # never publish the folded literal itself
            intrinsic = torch.where(stepping, intrinsic, torch.zeros_like(intrinsic))
            intrinsic_raw_weighted = raw * program.base_weight

        delivered = extrinsic + intrinsic + shaping
        # Account from the individual contributors, not the rounded float32 sum the policy
        # receives. Keep the subtraction and its consumers in float64.
        extrinsic_ledger, intrinsic_ledger, shaping_ledger = extrinsic.double(), intrinsic.double(), shaping.double()
        residual = delivered.double() - (extrinsic_ledger + intrinsic_ledger + shaping_ledger)
        # A float32 sum is finite only if every addend is, and a float64 sum of finite float32
        # values is finite: a finite delivered reward vouches for the ledgers and the residual.
        finite = torch.isfinite(delivered) & torch.isfinite(raw) & torch.isfinite(scale)
        # One host check per step, shared with the runtime-scale validation. Inspect lanes only on refusal.
        if bool((~finite | (scale < 0)).any()):
            invalid = (~finite).nonzero().flatten()
            if invalid.numel():
                self._refuse(int(invalid[0]), paid, delivered, extrinsic, intrinsic, shaping, raw, scale)
            raise ValueError("runtime_intrinsic_scale must contain only finite nonnegative values")
        components = {
            "extrinsic": extrinsic_ledger,
            "intrinsic": intrinsic_ledger,
            "intrinsic_raw": intrinsic_raw_weighted,  # after the base weight, before the weight and the runtime scale
            "provider_intrinsic_raw": raw,
            "runtime_intrinsic_scale": scale,
            "shaping": shaping_ledger,
            # The float32 rounding of the delivered reward.
            "composition": residual,
        }
        # Telemetry copies: stacking makes fresh tensors, so no alias of a mask or of the caller's Phi escapes.
        empty = torch.zeros((0, self.worlds), device=self.device)
        return RewardStep(
            delivered,
            weight,
            components,
            terms=torch.stack([contribution for _, contribution in paid]) if paid else empty,
            fired=torch.stack(fired) if fired else empty.bool(),
            potentials=torch.stack(phi_entry) if phi_entry else empty,
        )

    def _refuse(
        self,
        lane: int,
        paid: Sequence[tuple[str, torch.Tensor]],
        delivered: torch.Tensor,
        extrinsic: torch.Tensor,
        intrinsic: torch.Tensor,
        shaping: torch.Tensor,
        raw: torch.Tensor,
        scale: torch.Tensor,
    ) -> None:
        culprit = "the delivered sum"
        value = float(delivered[lane])
        for term_id, contribution in paid:
            if not bool(torch.isfinite(contribution[lane])):
                culprit, value = f"term {term_id!r}", float(contribution[lane])
                break
        else:
            if not bool(torch.isfinite(intrinsic[lane] + raw[lane] + scale[lane])):
                culprit, value = "term 'intrinsic'", float(intrinsic[lane])
        raise NonFiniteRewardError(
            f"Level {self.program.level!r} drive {culprit} lane {lane}: non-finite reward {value!r} "
            f"(delivered={float(delivered[lane])!r}, extrinsic={float(extrinsic[lane])!r}, intrinsic={float(intrinsic[lane])!r}, "
            f"shaping={float(shaping[lane])!r}, provider_raw={float(raw[lane])!r}, runtime_intrinsic_scale={float(scale[lane])!r})"
        )


# -- lowering ------------------------------------------------------------------------------
#
# Each authored term is checked at its own origin (``levels/<L>/drive:<list>[i].<field>``) in the
# level's namespace, and every refusal of the drive is collected before the level refuses.


class _Folded:
    """A ``when`` that is literal true: the term is unconditional."""


_UNCONDITIONAL = _Folded()


class _Lowering:
    def __init__(self, level: str, namespace: Namespace, experiment_dir: Path, source_map: SourceMap | None) -> None:
        self.namespace = namespace
        self.experiment_dir = experiment_dir
        self.source_map = source_map
        self.prefix = f"levels/{level}/drive:"
        self.problems: list[CompilationMessage] = []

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
        if expr.rows not in {"scalar", "agent"}:
            message = f"{key}: {context.label} does not admit {expr.rows}-shaped values."
        elif (expr.type not in {"int", "float"}) if expected == "numeric" else (expr.type != "bool"):
            message = f"{key}: expression {text!r} is {expr.type}, not {expected}."
        else:
            # Diagnostics above locate the authored line. The product keeps only the field's
            # pointer: the source map is not in the artifact, and load must re-lower identically.
            return replace(expr, origin=Origin(self.experiment_dir, None, None, key))
        self.problems.append(CompilationMessage(code=ErrorCode.DRIVE_TERM, message=message, location=location))
        return None

    def gate(self, term: StepTerm | TerminalTerm, key: str) -> Expr | _Folded | None:
        """The checked ``when``: literal true folds to unconditional; literal false refuses."""
        when = self.check(term.when, key, REWARD_TERM, "bool")
        if when is None:
            return None
        truth = _constant_truth(when)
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
            return RewardTerm(term.id, ledger, term.kind, None, None, phi, False)
        when = self.gate(term, f"{key}.when")
        value = self.check(term.value, f"{key}.value", REWARD_TERM, "numeric")
        if when is None or value is None:
            return None
        gate = None if isinstance(when, _Folded) else when
        uses_draws = any(expression_uses_draws(expr.ast) for expr in (gate, value) if expr is not None)
        return RewardTerm(term.id, ledger, term.kind, terminal_index, gate, value, uses_draws)

    def terminal_index(self, term: TerminalTerm, key: str, terminals: CompiledTerminals) -> int | None:
        authored = {entry.id: index for index, entry in enumerate(terminals.entries) if isinstance(entry, AuthoredTerminal)}
        lowered = {entry.id: entry.bound for entry in terminals.entries if isinstance(entry, LoweredTerminal)}
        if term.terminal in authored:
            return authored[term.terminal]
        if (bound := lowered.get(term.terminal)) is not None:
            message = (
                f"term {term.id!r} names {term.terminal!r}, a lowered lethal flag, which ends the episode with reward 0; "
                f'to pay at this bound, author the terminal (when: "{bound.meter} {bound.operator} {bound.threshold}") '
                "and clear the flag."
            )
        elif not authored:
            message = (
                f"term {term.id!r} names terminal {term.terminal!r}, but this level authors no terminals: a terminal term "
                "pays only on the transition an authored terminal wins."
            )
        else:
            message = f"term {term.id!r} names unknown terminal {term.terminal!r} (this level's authored terminals: {sorted(authored)})."
        self.refuse(message, key, ErrorCode.TERMINAL_REWARD)
        return None


def _constant_truth(expr: Expr) -> bool | None:
    """The value of a gate that reads nothing and draws nothing, or None when it depends on the world."""
    if isinstance(expr.ast, Constant):
        return bool(expr.ast.value)
    if expr.reads or expression_uses_draws(expr.ast) or expr.rows != "scalar":
        return None
    frame = Frame(1, ())
    context = ExecutionContext(
        frame, {}, torch.device("cpu"), None, None, None, None, None, substrate=None, variable_bounds=None, interactions=None
    )
    try:
        value = Evaluator(frame, context).settled(expr.ast)
    except ExpressionDomainError:
        return None  # An undefined value is not a proof of either truth value.
    return bool(value.item())


def lower_rewards(raw: RawConfigsV21, level_name: str, terminals: CompiledTerminals, *, source_map: SourceMap | None) -> CompiledRewards:
    """The level's drive as a reward program, every term checked at its authored origin.

    A potential term's discount is the level learner's: both families are level families, in
    scope here, and both gate resume."""
    level = raw.levels[level_name]
    return lower_drive(
        level.drive,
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
    lowering = _Lowering(level, namespace, experiment_dir, source_map)
    prefix = lowering.prefix
    terms: list[RewardTerm] = []
    first_key: dict[str, str] = {}
    paid_terminals: set[str] = set()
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
                paid_terminals.add(authored_term.terminal)
                terminal_index = lowering.terminal_index(authored_term, f"{key}.terminal", terminals)
                if terminal_index is None:
                    continue
            lowered = lowering.term(authored_term, ledger, index, terminal_index)
            if lowered is not None:
                terms.append(lowered)
    authored = [entry.id for entry in terminals.entries if isinstance(entry, AuthoredTerminal)]
    if missing := [name for name in authored if name not in paid_terminals]:
        lowering.refuse(
            f"authored terminal(s) {missing} have no `kind: terminal` term. What an episode end pays is an authored "
            'choice: add one per terminal (for example {id: <terminal>_reward, kind: terminal, terminal: <terminal>, when: "true", '
            'value: "0.0"}).',
            f"{prefix}extrinsic",
            ErrorCode.TERMINAL_REWARD,
        )

    intrinsic: Literal["none", "curiosity"] = "none"
    base_weight: float | None = None
    weight: Expr | None = None
    if drive.intrinsic.strategy != "none":
        intrinsic = "curiosity"
        base_weight = float(drive.intrinsic.base_weight)
        weight = lowering.check(drive.intrinsic.weight, f"{prefix}intrinsic.weight", REWARD_TERM, "numeric")
        if weight is not None and isinstance(weight.ast, Constant) and weight.ast.value == 1:
            weight = None  # literal 1.0: the published weight is ones and the intrinsic term is unscaled

    if lowering.problems:
        raise CompilationError(CompilationStage.LEVELS.label, lowering.problems)
    # The discount is a product of the program only where a potential pays it.
    bound_gamma: float | None = None
    if any(term.kind == "potential" for term in terms):
        bound_gamma = gamma
    return CompiledRewards(level=level, terms=tuple(terms), gamma=bound_gamma, intrinsic=intrinsic, base_weight=base_weight, weight=weight)
