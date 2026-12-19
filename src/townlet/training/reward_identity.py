"""Inputs to the delivered reward that the authored drive alone cannot identify."""

from typing import TYPE_CHECKING, Any

from townlet.universe.ast_codec import encode_ast

if TYPE_CHECKING:
    from townlet.universe.compiled import CompiledUniverse


def learner_reward_parameters(universe: CompiledUniverse, level_name: str) -> dict[str, Any]:
    """Describe effective payouts for a checked level. Only training also transforms targets."""
    level = universe.get_level(level_name)
    program = level.reward_program
    exploration = universe.exploration_policy_for_level(level_name)
    progress = level.progress_declaration
    return {
        "reward_phase": exploration.reward_observation_phase,
        "intrinsic": level.learner.intrinsic.model_dump(mode="json", exclude={"weight"}),
        "weight": None if program.weight is None else encode_ast(program.weight.ast),
        "progress": (
            (exploration.progress_measure, progress.model_dump(mode="json"))
            if exploration.strategy == "adaptive_rnd" and progress is not None
            else None
        ),
        "potential_gamma": program.gamma,
        "day_length": level.settings.day_length if program.uses_day_length else None,
    }
