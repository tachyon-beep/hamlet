"""Variable & Feature System (VFS) module.

The VFS provides a declarative way to define variables, observations, and
action effects for the Townlet environment.

Phase 1: Schema definitions, registry, observation specs
Phase 2: Derivation graphs, complex types, expression evaluation
"""

from townlet.vfs import vtc_kernels
from townlet.vfs.registry import VariableRegistry
from townlet.vfs.schema import (
    NormalizationSpec,
    VariableDef,
    WriteSpec,
)
from townlet.vfs.schema_hashes import (
    compute_action_schema_hash,
    compute_variable_schema_hash,
    compute_vfs_hash,
)
from townlet.vfs.transition_graph import DEFAULT_TRANSITION_PHASES, TransitionPhaseGraph
from townlet.vfs.vtc import (
    CompiledVTCActionWrite,
    CompiledVTCInteractionCompletionBonus,
    CompiledVTCInteractionProgress,
    CompiledVTCTransitionRule,
    VTCActionWriteProgram,
    VTCActionWriteSource,
    VTCInteractionProgressProgram,
    VTCInteractionProgressResult,
    VTCInteractionProgressSource,
    VTCTransitionRuleProgram,
    VTCTransitionRuleSource,
    VTCWriteTarget,
    compile_vtc_action_writes,
    compile_vtc_action_writes_with_phase_graph,
    compile_vtc_affordance_occupancy,
    compile_vtc_affordance_occupancy_with_phase_graph,
    compile_vtc_interaction_progress,
    compile_vtc_interaction_progress_with_phase_graph,
    compile_vtc_transition_rules,
    compile_vtc_transition_rules_with_phase_graph,
    vtc_write_targets,
)

__all__ = [
    "CompiledVTCActionWrite",
    "CompiledVTCInteractionCompletionBonus",
    "CompiledVTCInteractionProgress",
    "CompiledVTCTransitionRule",
    "DEFAULT_TRANSITION_PHASES",
    "NormalizationSpec",
    "VariableDef",
    "VariableRegistry",
    "TransitionPhaseGraph",
    "VTCActionWriteProgram",
    "VTCActionWriteSource",
    "VTCInteractionProgressProgram",
    "VTCInteractionProgressResult",
    "VTCInteractionProgressSource",
    "VTCTransitionRuleProgram",
    "VTCTransitionRuleSource",
    "VTCWriteTarget",
    "WriteSpec",
    "compute_action_schema_hash",
    "compute_variable_schema_hash",
    "compute_vfs_hash",
    "compile_vtc_action_writes",
    "compile_vtc_action_writes_with_phase_graph",
    "compile_vtc_affordance_occupancy",
    "compile_vtc_affordance_occupancy_with_phase_graph",
    "compile_vtc_interaction_progress",
    "compile_vtc_interaction_progress_with_phase_graph",
    "compile_vtc_transition_rules",
    "compile_vtc_transition_rules_with_phase_graph",
    "vtc_kernels",
    "vtc_write_targets",
]
