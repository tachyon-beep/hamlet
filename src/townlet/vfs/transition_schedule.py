"""Compiled VTC transition schedule and generic runtime executor."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch

from townlet.config.rules_config import effective_rule_sources
from townlet.vfs.profiles import CompiledGlobalProfile
from townlet.vfs.random_draws import DrawInstant
from townlet.vfs.schema import VariableDef
from townlet.vfs.transition_graph import TransitionPhaseGraph
from townlet.vfs.vtc import (
    VTCActionWriteProgram,
    VTCAffordanceGateProgram,
    VTCBoundsClampProgram,
    VTCInteractionProgressProgram,
    VTCModulationProgram,
    VTCPassiveDepletionProgram,
    VTCThresholdCascadeProgram,
    VTCTransitionRuleProgram,
    compile_vtc_affordance_gates_with_phase_graph,
    compile_vtc_bounds_clamps_with_phase_graph,
    compile_vtc_interaction_progress_with_phase_graph,
    compile_vtc_modulations_with_phase_graph,
    compile_vtc_passive_depletions_with_phase_graph,
    compile_vtc_threshold_cascades_with_phase_graph,
    lower_vtc_affordance_occupancy,
    lower_vtc_transition_rules,
    refuse_unknown_acted_actions,
    vtc_write_targets,
)
from townlet.world.expression.checked import Expr
from townlet.world.expression.context import InteractionSlots


@dataclass(frozen=True)
class VTCTransitionSchedule:
    """Runtime-ready VTC programs bound to a transition phase graph."""

    phase_graph: TransitionPhaseGraph
    action_write_program: VTCActionWriteProgram
    affordance_gate_program: VTCAffordanceGateProgram
    interaction_progress_program: VTCInteractionProgressProgram
    passive_depletion_program: VTCPassiveDepletionProgram
    modulation_program: VTCModulationProgram
    threshold_cascade_program: VTCThresholdCascadeProgram
    transition_rule_program: VTCTransitionRuleProgram
    bounds_clamp_program: VTCBoundsClampProgram


@dataclass(frozen=True)
class VTCTransitionContext:
    """Snapshot supplied to one or more generic transition phases."""

    vfs_state: Mapping[str, torch.Tensor]
    bars_state: Mapping[str, torch.Tensor]
    active_mask: torch.Tensor
    device: torch.device
    # The instant's counter-based draws (S1; ``townlet.vfs.random_draws``): what a sampling
    # call in a write or rule draws from, each write from its own sites.
    draws: DrawInstant
    # This step's actions and interactions, for a rule's ``acted()``, ``interacted()`` and
    # ``completed()``.
    interactions: InteractionSlots | None
    actions: torch.Tensor | None = None


@dataclass(frozen=True)
class VTCTransitionState:
    """Updated state returned by the generic transition runner."""

    vfs_state: dict[str, torch.Tensor]
    bars_state: dict[str, torch.Tensor]
    attempted_vfs_targets: frozenset[str]


class VTCTransitionRunner:
    """Execute compiled transition programs by configured phase name."""

    def __init__(self, schedule: VTCTransitionSchedule) -> None:
        self.schedule = schedule
        # Each meter's declared bounds, from its clamp_and_validate rule (one per meter).
        # An action write or transition rule that targets `bar.<m>` is held to them when its
        # phase commits, as passive depletion and cascades clamp their own writes: no later
        # phase, cascade or effect reads an out-of-bounds meter.
        self._meter_bounds: dict[str, tuple[float, float]] = {}
        for rule in schedule.bounds_clamp_program.rules:
            assert rule.clamp is not None, rule.telemetry_label
            self._meter_bounds[rule.variable_id] = rule.clamp

    def phases_after(self, phase: str) -> tuple[str, ...]:
        graph = self.schedule.phase_graph
        return graph.ordered_phases[graph.sort_key(phase) + 1 :]

    def run_phases(self, phases: Sequence[str], context: VTCTransitionContext) -> VTCTransitionState:
        """Run compiled transition programs for the supplied phases in order."""
        vfs_state = {name: value.to(device=context.device).clone() for name, value in context.vfs_state.items()}
        bars_state = {name: value.to(device=context.device).clone() for name, value in context.bars_state.items()}

        attempted_vfs_targets: set[str] = set()
        for phase in phases:
            self.schedule.phase_graph.sort_key(phase)
            vfs_state, bars_state, action_targets = self._run_action_writes(phase, context, vfs_state, bars_state)
            attempted_vfs_targets.update(action_targets)
            bars_state = self._run_passive_depletions(phase, context, bars_state)
            bars_state = self._run_threshold_cascades(phase, context, bars_state)
            vfs_state, bars_state, rule_targets = self._run_transition_rules(phase, context, vfs_state, bars_state)
            attempted_vfs_targets.update(rule_targets)
            bars_state = self._run_bounds_clamps(phase, context, bars_state)

        return VTCTransitionState(vfs_state=vfs_state, bars_state=bars_state, attempted_vfs_targets=frozenset(attempted_vfs_targets))

    def _run_action_writes(
        self,
        phase: str,
        context: VTCTransitionContext,
        vfs_state: dict[str, torch.Tensor],
        bars_state: dict[str, torch.Tensor],
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], frozenset[str]]:
        writes = tuple(write for write in self.schedule.action_write_program.writes if write.phase == phase)
        if not writes:
            return vfs_state, bars_state, frozenset()
        if context.actions is None:
            # The compiler admits action writes only at phase_graph.action_phases, which
            # step() runs with the tick's actions; reaching here is an engine defect.
            raise AssertionError(f"Transition phase '{phase}' ran without actions but schedules VTC action writes")

        updated = replace(self.schedule.action_write_program, writes=writes).apply(
            actions=context.actions,
            vfs_state=vfs_state,
            bars_state=bars_state,
            active_mask=context.active_mask,
            device=context.device,
            draws=context.draws,
        )
        next_vfs, next_bars = _split_vfs_and_bars(updated.values, vfs_state.keys(), bars_state.keys())
        next_bars = self._clamp_written_meters(next_bars, updated.written_meter_rows)
        return next_vfs, next_bars, updated.attempted_targets.intersection(vfs_state)

    def _run_passive_depletions(
        self,
        phase: str,
        context: VTCTransitionContext,
        bars_state: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        rules = tuple(rule for rule in self.schedule.passive_depletion_program.rules if rule.phase == phase)
        if not rules:
            return bars_state
        return VTCPassiveDepletionProgram(rules).apply(
            bars_state=bars_state,
            active_mask=context.active_mask,
            device=context.device,
        )

    def _run_threshold_cascades(
        self,
        phase: str,
        context: VTCTransitionContext,
        bars_state: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        rules = tuple(rule for rule in self.schedule.threshold_cascade_program.rules if rule.phase == phase)
        if not rules:
            return bars_state
        return VTCThresholdCascadeProgram(rules).apply(
            bars_state=bars_state,
            active_mask=context.active_mask,
            device=context.device,
        )

    def _run_transition_rules(
        self,
        phase: str,
        context: VTCTransitionContext,
        vfs_state: dict[str, torch.Tensor],
        bars_state: dict[str, torch.Tensor],
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], frozenset[str]]:
        rules = tuple(rule for rule in self.schedule.transition_rule_program.rules if rule.phase == phase)
        if not rules:
            return vfs_state, bars_state, frozenset()
        result = replace(self.schedule.transition_rule_program, rules=rules).apply(
            vfs_state=vfs_state,
            active_mask=context.active_mask,
            device=context.device,
            draws=context.draws,
            interactions=context.interactions,
            bars_state=bars_state,
        )
        # A rule on a meter commits through bars_state, as an action write's does, held to
        # the meter's bounds; only VFS targets are authorized against the registry's policy.
        next_vfs, next_bars = _split_vfs_and_bars(result.values, vfs_state.keys(), bars_state.keys())
        next_bars = self._clamp_written_meters(next_bars, result.written_meter_rows)
        return next_vfs, next_bars, result.attempted_targets.intersection(vfs_state)

    def _clamp_written_meters(self, bars_state: dict[str, torch.Tensor], written: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Hold each meter row a phase's writes fired in to the meter's declared bounds, at the phase commit.

        The writes of one phase compose first (each reads the phase-entry snapshot; additive
        deltas commute), then the committed meter is clamped once, so the next reader (a rule
        in the same phase after the action writes, a cascade, an effect) never sees a written
        value outside the meter's bounds. Only the worlds whose write fired are clamped: a
        world that did not write keeps its value, whatever another world wrote (S1).
        """
        for name, rows in written.items():
            low, high = self._meter_bounds[name]
            meter = bars_state[name]
            bars_state[name] = torch.where(rows, torch.clamp(meter, min=low, max=high), meter)
        return bars_state

    def _run_bounds_clamps(
        self,
        phase: str,
        context: VTCTransitionContext,
        bars_state: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        rules = tuple(rule for rule in self.schedule.bounds_clamp_program.rules if rule.phase == phase)
        if not rules:
            return bars_state
        return VTCBoundsClampProgram(rules).apply(
            bars_state=bars_state,
            device=context.device,
        )


def lower_transition_schedule(
    *,
    runtime_action_space: Any,
    level: Any,
    level_name: str,
    vfs_variables: Sequence[VariableDef],
    expression_profiles: Sequence[CompiledGlobalProfile | None],
    checked: Mapping[str, Expr] | None,
) -> VTCTransitionSchedule:
    """Compile all VTC rule families into one runtime transition schedule.

    ``level`` supplies the level's effective declarations (its ``rules``, affordances and
    bars); ``level_name`` keys the rules' checked expressions and source locations.

    ``expression_profiles`` are the compiled global and agent profiles, in evaluation
    order: writes and rules that read an expression variable inline its expression
    (VFS round-2 S4), on the fresh-compile and the cache-load path alike.
    """
    phase_graph = TransitionPhaseGraph.default()
    # The occupancy-aware compiler is a superset of the plain action-writes
    # compiler: actions without a source_affordance compile identically, and
    # actions WITH one get their claim writes bound to the affordance's registry
    # row. The id order below is the registry's affordance-scope row order
    # (build_affordance_metadata enumerates the same sequence).
    affordance_ids = tuple(aff.name for aff in level.affordances.affordances)
    targets = vtc_write_targets(vfs_variables, (meter.name for meter in level.bars.meters), expression_profiles)
    action_writes = lower_vtc_affordance_occupancy(
        runtime_action_space.actions,
        targets,
        affordance_ids,
        phase_graph,
        checked,
    )
    affordance_gates = compile_vtc_affordance_gates_with_phase_graph(level.affordances.affordances, phase_graph)
    interaction_progress = compile_vtc_interaction_progress_with_phase_graph(level.affordances.affordances, phase_graph)
    passive_depletions = compile_vtc_passive_depletions_with_phase_graph(level.bars.meters, phase_graph)
    modulations = compile_vtc_modulations_with_phase_graph(level.affordances.modulations, phase_graph)
    threshold_cascades = compile_vtc_threshold_cascades_with_phase_graph(level.bars.cascades, level.bars.meters, phase_graph)
    rule_program = lower_vtc_transition_rules(
        effective_rule_sources(level.rules), targets, phase_graph, checked, scope_key=f"levels/{level_name}/rules"
    )
    refuse_unknown_acted_actions(
        rule_program, tuple(action.name for action in runtime_action_space.actions), scope_key=f"levels/{level_name}/rules"
    )
    bounds_clamps = compile_vtc_bounds_clamps_with_phase_graph(level.bars.meters, phase_graph)
    return VTCTransitionSchedule(
        phase_graph=phase_graph,
        action_write_program=action_writes,
        affordance_gate_program=affordance_gates,
        interaction_progress_program=interaction_progress,
        passive_depletion_program=passive_depletions,
        modulation_program=modulations,
        threshold_cascade_program=threshold_cascades,
        transition_rule_program=rule_program,
        bounds_clamp_program=bounds_clamps,
    )


def _split_vfs_and_bars(
    updated: Mapping[str, torch.Tensor],
    vfs_names: Iterable[str],
    bar_names: Iterable[str],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    vfs_name_set = set(vfs_names)
    bar_name_set = set(bar_names)
    vfs_state: dict[str, torch.Tensor] = {}
    bars_state: dict[str, torch.Tensor] = {}
    for name, value in updated.items():
        if name in bar_name_set:
            bars_state[name] = value
        elif name in vfs_name_set:
            vfs_state[name] = value
        else:
            raise KeyError(f"VTC transition produced unknown state variable '{name}'")
    return vfs_state, bars_state
