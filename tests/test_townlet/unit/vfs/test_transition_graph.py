"""Transition phase graph scheduling tests."""

import pytest

from townlet.identity import identity
from townlet.vfs.transition_graph import DEFAULT_TRANSITION_PHASES, TransitionPhaseGraph


def test_default_transition_phase_graph_is_the_executed_schedule() -> None:
    """The default graph declares exactly the eleven phases step() executes, in order."""
    assert DEFAULT_TRANSITION_PHASES == (
        "before_movement",
        "after_movement",
        "resolve_affordance_access_and_occupancy",
        "after_access",
        "advance_interaction_progress",
        "after_interactions",
        "after_completions",
        "tick",
        "after_tick",
        "after_effects",
        "clamp_and_validate",
    )
    graph = TransitionPhaseGraph.default()
    assert graph.ordered_phases == DEFAULT_TRANSITION_PHASES
    assert graph.last_action_phase == "after_completions"
    assert graph.action_phases == DEFAULT_TRANSITION_PHASES[:7]


def test_transition_phase_graph_rejects_unknown_last_action_phase() -> None:
    with pytest.raises(ValueError, match="last_action_phase 'missing'"):
        TransitionPhaseGraph(("phase_a",), "missing")


def test_transition_phase_graph_rejects_duplicate_phase_names() -> None:
    """Duplicate phase names make ordering ambiguous and should fail at construction."""
    with pytest.raises(ValueError, match="Duplicate transition phase"):
        TransitionPhaseGraph(("phase_a", "phase_a"), "phase_a")


def test_transition_phase_graph_rejects_empty_phase_names() -> None:
    """Phase names must be explicit non-empty identifiers."""
    with pytest.raises(ValueError, match="non-empty"):
        TransitionPhaseGraph(("phase_a", " "), "phase_a")


def test_transition_phase_graph_exposes_canonical_edges() -> None:
    """The configured order should be representable as a deterministic graph payload."""
    graph = TransitionPhaseGraph(("phase_b", "phase_a", "phase_c"), "phase_a")

    assert graph.edges == (("phase_b", "phase_a"), ("phase_a", "phase_c"))
    assert identity(graph) != identity(TransitionPhaseGraph(("phase_a", "phase_b", "phase_c"), "phase_a"))
    assert identity(graph) != identity(TransitionPhaseGraph(graph.ordered_phases, "phase_c"))
    assert graph.action_phases == ("phase_b", "phase_a")


def test_transition_phase_graph_rejects_unknown_phase_lookup() -> None:
    """Schedulers should fail loudly when a rule references an unconfigured phase."""
    graph = TransitionPhaseGraph(("phase_a", "phase_b"), "phase_b")

    with pytest.raises(ValueError, match="Unknown transition phase"):
        graph.sort_key("after_interactions")
