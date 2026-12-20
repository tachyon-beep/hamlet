"""Lower a drive authored in Python into a compiled reward program, exactly as the compiler does.

``lower_level_drive`` lowers it in a compiled level's own namespace (its pack's variables, meters
and deployed affordances); ``install_drive`` also binds it into a live environment's reward point.
``synthetic_program`` lowers it in a hand-built namespace, and ``synthetic_context`` serves that
program its reads, for tests that exercise the program without a pack.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from townlet.config.drive_config import DriveConfig, PotentialTerm, StepTerm, TerminalTerm
from townlet.config.intrinsic_config import INTRINSIC_CONFIG_ADAPTER, IntrinsicStrategyConfig
from townlet.substrate.base import SpatialSubstrate
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compilers.rewards import CompiledRewards, lower_drive, lower_rewards
from townlet.universe.compilers.terminals import AuthoredTerminal, CompiledTerminals
from townlet.universe.declarations import DeclarationStore
from townlet.universe.parsed_pack import ParsedPack
from townlet.vfs.namespace import TERMINAL_PREDICATE, Namespace
from townlet.world.affordance_layout import AffordanceLayout
from townlet.world.expression.context import ExecutionContext, InteractionSlots
from townlet.world.expression.frame import Frame
from townlet.world.expression.functions import FunctionFacts
from townlet.world.expression.parser import ExpressionParser


def step_term(term_id: str, value: str, when: str = "true") -> StepTerm:
    return StepTerm(kind="step", eligibility="continuing", weight="1.0", id=term_id, when=when, value=value)


def terminal_term(term_id: str, terminal: str, value: str, when: str = "true") -> TerminalTerm:
    return TerminalTerm(kind="terminal", weight="1.0", id=term_id, terminal=terminal, when=when, value=value)


def potential_term(term_id: str, value: str) -> PotentialTerm:
    return PotentialTerm(kind="potential", id=term_id, value=value)


def lethal_terminal(meter: str, low: float = 0.0) -> AuthoredTerminal:
    """The terminal a pack authors to end a world at ``meter``'s low bound (``<meter>_lethal_min``)."""
    namespace = Namespace(variables=[(meter, "agent", "scalar", ())], item_profiles={})
    reads = frozenset([namespace.entries(TERMINAL_PREDICATE)[meter]])
    return AuthoredTerminal(f"{meter}_lethal_min", ExpressionParser().parse(f"{meter} <= {low!r}"), reads)


@dataclass(frozen=True)
class RewardInputs:
    drive: DriveConfig
    intrinsic: IntrinsicStrategyConfig


def pay_every_terminal(inputs: RewardInputs, terminals: CompiledTerminals, value: str = "0.0") -> RewardInputs:
    """Append explicit payments for the fixture's remaining selected stops."""
    drive = inputs.drive
    paid = {term.terminal for term in [*drive.extrinsic, *drive.shaping] if isinstance(term, TerminalTerm)}
    stops = (terminals.entries[index] for index in terminals.stops)
    extra = [terminal_term(f"{entry.id}_pay", entry.id, value) for entry in stops if entry.id not in paid]
    return replace(inputs, drive=drive.model_copy(update={"extrinsic": [*drive.extrinsic, *extra]}))


def authored_drive(
    *,
    extrinsic: Sequence[StepTerm | TerminalTerm] = (),
    shaping: Sequence[StepTerm | TerminalTerm | PotentialTerm] = (),
    intrinsic: IntrinsicStrategyConfig | None = None,
) -> RewardInputs:
    """A drive of the given terms; no curiosity unless ``intrinsic`` says otherwise."""
    return RewardInputs(
        drive=DriveConfig(id="reward", novelty="continuing", delivery="combined", extrinsic=list(extrinsic), shaping=list(shaping)),
        intrinsic=INTRINSIC_CONFIG_ADAPTER.validate_python({"strategy": "none"}) if intrinsic is None else intrinsic,
    )


def lower_level_drive(universe: CompiledUniverse, level: str, drive: RewardInputs) -> CompiledRewards:
    """``drive`` lowered as if ``level`` of the universe's pack declared it."""
    assert universe.experiment_dir is not None
    raw = ParsedPack.from_declarations(DeclarationStore.discover(Path(universe.experiment_dir)))
    declared = raw.levels[level]
    learner = declared.learner.model_copy(update={"intrinsic": drive.intrinsic})
    raw.levels[level] = replace(declared, family_values={**declared.family_values, "drive": drive.drive, "learner": learner})
    return lower_rewards(raw, level, universe.get_level(level).terminal_program, source_map=None)


def install_drive(env, drive: RewardInputs) -> CompiledRewards:
    """Serve ``drive`` at ``env``'s reward point in place of the level's compiled program."""
    program = lower_level_drive(env.universe, env.level_name, drive)
    env._reward_calculator.install(program)
    return program


def synthetic_program(
    drive: RewardInputs,
    *,
    meters: Sequence[str],
    affordances: Sequence[str] = (),
    variables: Sequence[tuple[str, str, str]] = (),
    terminals: CompiledTerminals = CompiledTerminals((), ()),
    gamma: float,
    level: str = "test",
    bounds: Mapping[str, tuple[float, float]] | None = None,
) -> CompiledRewards:
    """``drive`` lowered over the given meters, deployed affordances and ``(id, scope, type)`` registry
    variables, under a learner discounting by ``gamma``."""
    facts = FunctionFacts(
        item_bounds={},
        position_rank=2,
        affordances=frozenset(affordances),
        deployed={level: frozenset(affordances)},
        day_lengths={level: None},
        bounds=dict(bounds or {}),
    )
    declared_variables = [(name, scope, declared, ()) for name, scope, declared in variables]
    # A meter is an agent-scope scalar variable.
    declared_variables = [(name, "agent", "scalar", ()) for name in meters] + declared_variables
    namespace = Namespace(variables=declared_variables, item_profiles={}).with_function_facts(facts)
    return lower_drive(
        drive.drive,
        curiosity=drive.intrinsic,
        level=level,
        namespace=namespace,
        terminals=terminals,
        gamma=gamma,
        experiment_dir=Path("."),
        source_map=None,
    )


def synthetic_context(
    program: CompiledRewards,
    *,
    worlds: int,
    meters: Mapping[str, torch.Tensor] = {},
    variables: Mapping[str, torch.Tensor] = {},
    completed: Mapping[str, Sequence[bool]] = {},
    variable_bounds: Mapping[str, tuple[float, float]] = {},
    positions: torch.Tensor | None = None,
    layout: AffordanceLayout | None = None,
    substrate: SpatialSubstrate | None = None,
) -> ExecutionContext:
    """An execution context serving ``program``'s reads; ``completed`` names, per affordance, the worlds that completed it."""
    frame = Frame(worlds, ())
    reads = {}
    for symbol in program.reads:
        value = meters[symbol.name] if symbol.name in meters else variables[symbol.name]
        reads[symbol.spelling] = (symbol, frame.place(value, "world", symbol.element_rank))
    slots = {name: index for index, name in enumerate(completed)}
    hits = torch.full((worlds,), -1, dtype=torch.long)
    for name, lanes in completed.items():
        hits = torch.where(torch.tensor(lanes), slots[name], hits)
    bounds = {
        name: (torch.tensor(low, dtype=torch.float32), torch.tensor(high, dtype=torch.float32))
        for name, (low, high) in variable_bounds.items()
    }
    return ExecutionContext(
        frame,
        reads,
        torch.device("cpu"),
        positions,
        layout,
        None,
        None,
        None,
        substrate=substrate,
        day_length=None,
        variable_bounds=bounds,
        interactions=InteractionSlots(
            hits, hits.clone(), slots, None, interrupted=torch.full_like(hits, -1), ticks=torch.zeros_like(hits), durations={}
        ),
        collection_read=None,
    )
