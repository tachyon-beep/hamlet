"""Compiled VTC transition schedule and generic runtime executor."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from townlet.config.rules_config import TransitionRuleConfig, effective_rule_sources
from townlet.vfs.bounds import clamp_where
from townlet.vfs.movement import MovementProgram
from townlet.vfs.profiles import CompiledGlobalProfile
from townlet.vfs.random_draws import DrawInstant
from townlet.vfs.schema import VariableDef
from townlet.vfs.transition_graph import TransitionPhaseGraph
from townlet.vfs.vtc import (
    STORING_COMPOSITIONS,
    PhaseWrite,
    VTCActionWriteProgram,
    VTCBoundsClampProgram,
    VTCInteractionProgressProgram,
    VTCTransitionRuleProgram,
    commit_phase_writes,
    compile_vtc_bounds_clamps_with_phase_graph,
    compile_vtc_interaction_progress_with_phase_graph,
    lower_vtc_affordance_occupancy,
    lower_vtc_transition_rules,
    refuse_unknown_acted_actions,
    vtc_write_targets,
)
from townlet.world.expression.checked import Expr
from townlet.world.expression.context import InteractionSlots, VariableBounds
from townlet.world.expression.domain import ExpressionDomainError
from townlet.world.expression.evaluator import same_device


@dataclass(frozen=True)
class VTCTransitionSchedule:
    """Runtime-ready VTC programs bound to a transition phase graph."""

    phase_graph: TransitionPhaseGraph
    action_write_program: VTCActionWriteProgram
    interaction_progress_program: VTCInteractionProgressProgram
    transition_rule_program: VTCTransitionRuleProgram
    bounds_clamp_program: VTCBoundsClampProgram
    #: What each action's move becomes. None where there is no space to move in.
    movement_program: MovementProgram | None


@dataclass(frozen=True)
class VTCTransitionContext:
    """Snapshot supplied to one or more generic transition phases."""

    #: The registry state by variable id.
    vfs_state: Mapping[str, torch.Tensor]
    active_mask: torch.Tensor
    device: torch.device
    # The instant's counter-based draws (S1; ``townlet.vfs.random_draws``): what a sampling
    # call in a write or rule draws from, each write from its own sites.
    draws: DrawInstant
    # This step's actions and interactions, for a rule's ``acted()``, ``interacted()`` and
    # ``completed()``.
    interactions: InteractionSlots | None
    # The registry's declared bounds by variable id (``VariableRegistry.variable_bounds``): what
    # a ``fraction()`` in a write or rule scales by.
    variable_bounds: VariableBounds
    day_length: int | None
    actions: torch.Tensor | None = None


@dataclass(frozen=True)
class VTCTransitionState:
    """Updated state returned by the generic transition runner.

    ``written_targets`` is what the caller commits: every target an action write or rule
    fired on, and every bounded variable when the bounds phase ran (its clamps write them
    unconditionally).
    """

    vfs_state: dict[str, torch.Tensor]
    written_targets: frozenset[str]


class VTCTransitionRunner:
    """Execute compiled transition programs by configured phase name."""

    def __init__(self, schedule: VTCTransitionSchedule, *, device: torch.device) -> None:
        self.schedule = schedule
        self.device = torch.device(device)
        # Each bounded variable's declared bounds, from its clamp_and_validate rule (one per
        # bounded variable the engine writes). An action write or transition rule that targets
        # one is held to them when its phase commits; an effect's write, when the effects tick
        # that opens after_effects commits (``VariableRegistry.commit_worlds``).
        self._bounds: dict[str, tuple[float, float]] = {}
        for rule in schedule.bounds_clamp_program.rules:
            assert rule.clamp is not None, rule.telemetry_label
            self._bounds[rule.variable_id] = rule.clamp
        # Made once on the runner's device: a bounded variable is a float32 scalar (``VariableDef``
        # admits bounds on nothing else), and a phase commit clamps with these every step.
        self._bound_tensors: dict[str, tuple[torch.Tensor, torch.Tensor, tuple[int, int]]] = {}
        for name, (low, high) in self._bounds.items():
            low_t = torch.tensor(low, dtype=torch.float32, device=self.device)
            high_t = torch.tensor(high, dtype=torch.float32, device=self.device)
            self._bound_tensors[name] = (low_t, high_t, (low_t._version, high_t._version))
        self._action_literals = schedule.action_write_program.bind_literals(self.device)
        self._rule_literals = schedule.transition_rule_program.bind_literals(self.device)
        # A diagnostic seam (`check`): called with every write of a phase before it commits.
        # It observes; it never changes a write, and the step runs the same without it.
        self.write_observer: Callable[[PhaseWrite], None] | None = None

    def phases_after(self, phase: str) -> tuple[str, ...]:
        graph = self.schedule.phase_graph
        return graph.ordered_phases[graph.sort_key(phase) + 1 :]

    def run_phases(self, phases: Sequence[str], context: VTCTransitionContext) -> VTCTransitionState:
        """Run compiled transition programs for the supplied phases in order."""
        state = {name: value.to(device=context.device).clone() for name, value in context.vfs_state.items()}

        attempted: set[str] = set()
        for phase in phases:
            self.schedule.phase_graph.sort_key(phase)
            try:
                state, written = self._commit_unit(phase, context, state)
            except ExpressionDomainError as error:
                error.add_note(f"VFS phase={phase}")
                raise
            attempted.update(written)
            state, clamped = self._run_bounds_clamps(phase, context, state)
            attempted.update(clamped)

        return VTCTransitionState(vfs_state=state, written_targets=frozenset(attempted))

    def _commit_unit(
        self,
        phase: str,
        context: VTCTransitionContext,
        state: dict[str, torch.Tensor],
    ) -> tuple[dict[str, torch.Tensor], frozenset[str]]:
        """One phase's declared writes as one unit: action writes and rules read the phase-entry
        snapshot, compose (``commit_phase_writes``), and each bounded target's written cells are
        clamped once."""
        snapshot = dict(state)
        writes: list[PhaseWrite] = []
        attempted: set[str] = set()
        written: dict[str, torch.Tensor] = {}
        if any(write.phase == phase for write in self.schedule.action_write_program.writes):
            if context.actions is None:
                # The compiler admits action writes only at phase_graph.action_phases, which
                # step() runs with the tick's actions; reaching here is an engine defect.
                raise AssertionError(f"Transition phase '{phase}' ran without actions but schedules VTC action writes")
            action_writes, action_targets, action_cells = self.schedule.action_write_program.phase_writes(
                phase=phase,
                actions=context.actions,
                phase_snapshot=snapshot,
                active_mask=context.active_mask,
                device=context.device,
                draws=context.draws,
                variable_bounds=context.variable_bounds,
                day_length=context.day_length,
                literals=self._action_literals,
            )
            writes.extend(action_writes)
            attempted.update(action_targets)
            _merge_cells(written, action_cells)
        rule_writes, rule_targets, rule_cells = self.schedule.transition_rule_program.phase_writes(
            phase=phase,
            phase_snapshot=snapshot,
            active_mask=context.active_mask,
            device=context.device,
            draws=context.draws,
            interactions=context.interactions,
            variable_bounds=context.variable_bounds,
            day_length=context.day_length,
            literals=self._rule_literals,
        )
        writes.extend(rule_writes)
        attempted.update(rule_targets)
        _merge_cells(written, rule_cells)
        if self.write_observer is not None:
            for write in writes:
                self.write_observer(write)
        if not writes:
            return state, frozenset()
        committed = self._same_state(commit_phase_writes(snapshot, writes), state)
        return self.clamp_written_rows(committed, written), frozenset(attempted)

    @staticmethod
    def _same_state(updated: Mapping[str, torch.Tensor], state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if updated.keys() != state.keys():
            raise KeyError(f"VTC transition produced unknown state variable(s) {sorted(set(updated) - set(state))}")
        return dict(updated)

    def clamp_written_rows(self, state: dict[str, torch.Tensor], written: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Hold each bounded variable's rows a phase's writes fired in to its declared bounds, at the phase commit.

        The writes of one phase compose first (each reads the phase-entry snapshot; additive
        deltas fold by value), then the committed variable is clamped once, so the next reader (a
        later phase, an effect) never sees a written value outside its bounds. Only the worlds whose write fired are clamped: a
        world that did not write keeps its value, whatever another world wrote (S1). An
        unbounded target is not clamped.
        """
        for name, cells in written.items():
            if name not in self._bounds:
                continue
            value = state[name]
            assert cells.shape == value.shape, (name, tuple(cells.shape), tuple(value.shape))
            state[name] = clamp_where(value, cells, *self._bound_tensors_for(name, value))
        return state

    def _bound_tensors_for(self, name: str, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``name``'s declared bounds as made at construction, refused where they no longer fit ``value``."""
        low, high, versions = self._bound_tensors[name]
        if value.dtype != torch.float32:
            raise TypeError(f"Bounded variable '{name}' is {value.dtype}; its bounds are float32")
        if not same_device(value.device, self.device):
            raise RuntimeError(f"Bounded variable '{name}' is on {value.device}, the transition runner on {self.device}")
        if (low._version, high._version) != versions:
            raise RuntimeError(f"The bounds of '{name}' were written in place after the transition runner made them")
        return low, high

    def _run_bounds_clamps(
        self,
        phase: str,
        context: VTCTransitionContext,
        state: dict[str, torch.Tensor],
    ) -> tuple[dict[str, torch.Tensor], frozenset[str]]:
        rules = tuple(rule for rule in self.schedule.bounds_clamp_program.rules if rule.phase == phase)
        if not rules:
            return state, frozenset()
        clamped = VTCBoundsClampProgram(rules).apply(
            state=state,
            device=context.device,
        )
        return clamped, frozenset(rule.variable_id for rule in rules)


def _merge_cells(written: dict[str, torch.Tensor], cells: Mapping[str, torch.Tensor]) -> None:
    """OR each target's fired cells into ``written``."""
    for name, rows in cells.items():
        if name in written:
            rows = written[name] | rows
        written[name] = rows


def lower_transition_schedule(
    *,
    runtime_action_space: Any,
    level: Any,
    level_name: str,
    vfs_variables: Sequence[VariableDef],
    expression_profiles: Sequence[CompiledGlobalProfile | None],
    checked: Mapping[str, Expr] | None,
    movement: MovementProgram | None,
) -> VTCTransitionSchedule:
    """Compile all VTC rule families into one runtime transition schedule.

     ``level`` supplies the level's effective declarations (its ``rules`` and affordances);
     ``level_name`` keys the rules' checked expressions and source locations.

     ``expression_profiles`` are the compiled global and agent profiles, in evaluation
     order: writes and rules that read an expression variable inline its expression
    , on the fresh-compile and the cache-load path alike.
    """
    phase_graph = TransitionPhaseGraph.default()
    # The occupancy-aware compiler is a superset of the plain action-writes
    # compiler: actions without a source_affordance compile identically, and
    # actions WITH one get their reads and writes bound to the affordance's registry
    # row. The id order below is the registry's affordance-scope row order
    # (build_affordance_metadata enumerates the same sequence).
    affordance_ids = tuple(aff.name for aff in level.affordances.affordances)
    targets = vtc_write_targets(vfs_variables, expression_profiles)
    action_writes = lower_vtc_affordance_occupancy(
        runtime_action_space.actions,
        targets,
        affordance_ids,
        phase_graph,
        checked,
        day_length=level.settings.day_length,
    )
    interaction_progress = compile_vtc_interaction_progress_with_phase_graph(level.affordances.affordances, phase_graph)
    rule_program = lower_vtc_transition_rules(
        effective_rule_sources(level.rules),
        targets,
        phase_graph,
        checked,
        scope_key=f"levels/{level_name}/rules",
        day_length=level.settings.day_length,
    )
    refuse_unknown_acted_actions(
        rule_program, tuple(action.name for action in runtime_action_space.actions), scope_key=f"levels/{level_name}/rules"
    )
    # Every bounded variable the engine writes is clamped at the bounds phase, in declaration
    # order. One nothing writes keeps its initial value, which lies inside its bounds.
    bounded = [
        (variable.id, variable.bounds) for variable in vfs_variables if variable.bounds is not None and "engine" in variable.writable_by
    ]
    bounds_clamps = compile_vtc_bounds_clamps_with_phase_graph(bounded, phase_graph)
    return VTCTransitionSchedule(
        phase_graph=phase_graph,
        action_write_program=action_writes,
        interaction_progress_program=interaction_progress,
        transition_rule_program=rule_program,
        bounds_clamp_program=bounds_clamps,
        movement_program=movement,
    )


@dataclass(frozen=True)
class WriteOrderRefusal:
    """Two writes of one phase on one target whose committed result would depend on their order,
    or (``composition == "clamp"``) an authored ``clamp:`` on an ``additive_delta`` that shares
    its target and phase with another write.

    ``first`` and ``second`` describe the writes; ``first_ref`` and ``second_ref`` locate them:
    ``("action", name, write index)`` or ``("rule", rule index, write index)``, which the
    compiler resolves through its source map.
    """

    phase: str
    target: str
    first: str
    first_ref: tuple[str, str | int, int]
    second: str
    second_ref: tuple[str, str | int, int]
    composition: str


#: One write as the order check sees it: (description, location ref, composition, the action
#: it belongs to or None for a rule, whether it authors priority, whether it carries a clamp).
_OrderEntry = tuple[str, tuple[str, str | int, int], str, str | None, bool, bool]


def write_order_refusals(
    schedule: VTCTransitionSchedule,
    *,
    rule_sources: Sequence[TransitionRuleConfig],
) -> list[WriteOrderRefusal]:
    """The writes one commit unit cannot compose without an authored order.

    Every write of a phase reads the phase-entry snapshot, so two writes on one target that can
    both fire in one world commit a result that depends on which composes first, unless both
    are ``additive_delta`` (their sum is folded by value, ``commit_phase_writes``). Such a pair
    is refused unless each write authors ``priority``: an action write always does, and a rule
    write does when its rule or the write declares a numeric value. Two writes of different actions never
    both fire (one action per world per step). An authored ``clamp:`` is refused on an
    ``additive_delta`` that shares its target and phase with any other write: the commit clamps
    the declared bounds once, and a clamp between writes would make the result depend on their
    order.
    """
    entries: dict[tuple[str, str], list[_OrderEntry]] = {}
    for action_write in schedule.action_write_program.writes:
        group = (action_write.phase, action_write.variable_id)
        if group not in entries:
            entries[group] = []
        entries[group].append(
            (
                f"action `{action_write.action_name}` write `{action_write.telemetry_label}`",
                ("action", action_write.action_name, action_write.write_index),
                action_write.composition,
                action_write.action_name,
                True,
                action_write.clamp is not None,
            )
        )
    for rule in schedule.transition_rule_program.rules:
        group = (rule.phase, rule.variable_id)
        if group not in entries:
            entries[group] = []
        rule_index, write_index = rule.source_index
        source = rule_sources[rule_index]
        entries[group].append(
            (
                f"rule `{rule.rule_id}`",
                ("rule", rule_index, write_index),
                rule.composition,
                None,
                source.priority is not None or source.writes[write_index].priority is not None,
                rule.clamp is not None,
            )
        )
    refusals: list[WriteOrderRefusal] = []
    for (phase, target), group_entries in entries.items():
        for entry in group_entries:
            if entry[2] == "additive_delta" and entry[5] and len(group_entries) > 1:
                other = next(candidate for candidate in group_entries if candidate is not entry)
                refusals.append(WriteOrderRefusal(phase, target, entry[0], entry[1], other[0], other[1], "clamp"))
        for first_index, first in enumerate(group_entries):
            for second in group_entries[first_index + 1 :]:
                if first[3] is not None and second[3] is not None and first[3] != second[3]:
                    continue
                if first[2] == second[2] == "additive_delta":
                    continue
                if first[4] and second[4]:
                    continue
                # A storing write (overwrite and its kin) replaces whatever composed before it.
                composition = second[2]
                if first[2] in STORING_COMPOSITIONS or second[2] in STORING_COMPOSITIONS:
                    composition = "overwrite"
                refusals.append(WriteOrderRefusal(phase, target, first[0], first[1], second[0], second[1], composition))
    return refusals
