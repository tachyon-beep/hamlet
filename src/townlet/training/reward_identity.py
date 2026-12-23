"""What a delivered reward depends on: for a finished evaluation, and for scores that move to another run."""

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from townlet.config.intrinsic_config import NoIntrinsicConfig
from townlet.config.world_roster import canonical_hash
from townlet.universe.ast_codec import encode_ast
from townlet.universe.inspection import named_formulas
from townlet.world.expression.ast_nodes import ASTNode, read_paths
from townlet.world.expression.functions import REQUIRES_DAY_LENGTH
from townlet.world.expression.proofs import calls_requiring, constant_number, is_constant

if TYPE_CHECKING:
    from townlet.universe.compiled import CompiledUniverse


def learner_reward_parameters(universe: CompiledUniverse, level_name: str) -> dict[str, Any]:
    """Describe effective payouts for a checked level. Only training also transforms targets.

    An evaluation reports these with its drive. Curiosity belongs here, because it changes what was paid.
    """
    level = universe.get_level(level_name)
    program = level.reward_program
    exploration = universe.exploration_policy_for_level(level_name)
    return {
        "reward_phase": exploration.reward_observation_phase,
        "intrinsic": level.learner.intrinsic.model_dump(mode="json", exclude={"weight"}),
        "weight": None if program.weight is None else encode_ast(program.weight.ast),
        "progress": (
            (exploration.progress_measure, level.measure_identity(exploration.progress_measure))
            if exploration.strategy == "adaptive_rnd" and exploration.progress_measure is not None
            else None
        ),
        "potential_gamma": program.gamma,
        "day_length": level.settings.day_length if program.uses_day_length else None,
    }


def transferred_reward_identity(level: CompiledUniverse.LevelMetadata) -> str:
    """What a transferred score is a score of: the drive, the target transform and a potential's discount.

    Curiosity is a training aid (q59), so a transfer reports it and does not compare it here. The day
    length is compared beside this identity, only where ``clocked_terms`` finds a term that reads it.
    """
    return canonical_hash(
        {
            "drive": level.drive_hash,
            "potential_gamma": level.reward_program.gamma,
            "reward_transform": level.learner.reward_transform.model_dump(mode="json"),
        }
    )


def clocked_terms(universe: CompiledUniverse, level: CompiledUniverse.LevelMetadata) -> tuple[str, ...]:
    """The drive terms whose payment depends on the day length, by id in declared order.

    A term can reach it directly, through a named formula or through the terminal condition that it
    names. State that a rule stored is a fact of the world and ends the search, as does curiosity.
    """
    formulas = named_formulas(universe)
    terminals = level.terminal_program
    events = {name: terminals.entries[index].predicate for name, (_, index) in terminals.bindings.items()}

    def reads_the_clock(roots: Iterable[ASTNode]) -> bool:
        pending, followed = list(roots), set[str]()
        while pending:
            ast = pending.pop()
            if calls_requiring(ast, REQUIRES_DAY_LENGTH):
                return True
            for name in read_paths(ast) - followed:
                followed.add(name)
                if name in formulas:
                    pending.append(formulas[name])
                elif name in events:
                    pending.append(events[name])
        return False

    found = []
    for term in level.reward_program.terms:
        roots = [expr.ast for expr in term.expressions]
        if term.terminal_index is not None:
            roots.append(terminals.entries[term.terminal_index].predicate)
        if reads_the_clock(roots):
            found.append(term.id)
    return tuple(found)


def pays_novelty(level: CompiledUniverse.LevelMetadata) -> bool:
    """Whether the declared curiosity can add to a payment. A zero factor or a delivery without it cannot."""
    curiosity, program = level.learner.intrinsic, level.reward_program
    if isinstance(curiosity, NoIntrinsicConfig) or 0.0 in (curiosity.base_weight, curiosity.initial_weight):
        return False
    if program.weight is not None and is_constant(program.weight.ast):
        if constant_number(program.weight.ast, level.settings.day_length) == 0:
            return False
    return any(read.name in ("combined", "intrinsic") for read in program.delivery.reads)
