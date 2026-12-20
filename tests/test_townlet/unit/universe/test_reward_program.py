"""The compiled reward program: authored drive terms lowered to checked expressions and evaluated.

Pins ``lower_drive`` plus ``RewardRuntime.apply`` on synthetic contexts. A "dead" world is one that
ends on the step at the authored lethal terminal ``energy_lethal_min``, which pays its ``0.0`` term
as a pack's lethal bound does; its step terms, shaping and intrinsic term are masked. Each case is
the authored form of a formula the deleted strategy menu computed, with its values unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from tests.test_townlet._fixtures.curiosity import declare_intrinsic
from tests.test_townlet.helpers.drive import (
    RewardInputs,
    authored_drive,
    lethal_terminal,
    pay_every_terminal,
    potential_term,
    step_term,
    synthetic_context,
    synthetic_program,
    terminal_term,
)
from tests.test_townlet.utils.builders import make_grid2d_substrate
from townlet.config.intrinsic_config import IntrinsicStrategyConfig
from townlet.universe.compilers.rewards import CompiledRewards, RewardStep
from townlet.universe.compilers.terminals import AuthoredTerminal, CompiledTerminals
from townlet.universe.errors import CompilationError
from townlet.vfs.namespace import REWARD_POTENTIAL, REWARD_TERM, Namespace
from townlet.world.affordance_layout import AffordanceLayout
from townlet.world.expression.ast_nodes import Constant
from townlet.world.expression.checked import ExpressionCheckError, Origin, check_expr
from townlet.world.expression.functions import FunctionFacts

# One lethal terminal, index 0: a world whose winner is 0 ends on this step and is paid its 0.0 term.
_LETHAL = CompiledTerminals((lethal_terminal("energy"),), (0,))

_CRISIS = "where(energy >= 0.3, 1.0, 0.0)"

# The synthetic level learner's discount, bound into a program only when it has a potential term.
_GAMMA = 0.5


def _intrinsic(strategy: str = "rnd", **fields: Any) -> IntrinsicStrategyConfig:
    return declare_intrinsic(strategy, scope="shared", **fields)


def _program(
    drive: RewardInputs, *, meters=("energy",), affordances=("Bed",), variables=(), terminals=_LETHAL, gamma=_GAMMA
) -> CompiledRewards:
    selected_lethal = tuple(index for index in terminals.stops if terminals.entries[index].id == "energy_lethal_min")
    drive = pay_every_terminal(drive, CompiledTerminals(terminals.entries, selected_lethal))
    return synthetic_program(drive, meters=meters, affordances=affordances, variables=variables, terminals=terminals, gamma=gamma)


def _step(
    program: CompiledRewards,
    *,
    meters: dict[str, list[float]],
    variables: dict[str, list[float]] | None = None,
    dead: tuple[int, ...] = (),
    intrinsic_raw: list[float] | None = None,
    completed: dict[str, list[bool]] | None = None,
    positions: torch.Tensor | None = None,
    layout: AffordanceLayout | None = None,
    substrate=None,
    winner: list[int] | None = None,
) -> RewardStep:
    worlds = len(next(iter(meters.values())))
    winners = torch.full((worlds,), -1, dtype=torch.long) if winner is None else torch.tensor(winner)
    winners[list(dead)] = 0
    raw = torch.zeros(worlds) if intrinsic_raw is None else torch.tensor(intrinsic_raw)
    context = synthetic_context(
        program,
        worlds=worlds,
        meters={name: torch.tensor(values) for name, values in meters.items()},
        variables={name: torch.tensor(values) for name, values in (variables or {}).items()},
        completed=completed or {},
        positions=positions,
        layout=layout,
        substrate=substrate,
    )
    runtime = program.bind(worlds=worlds, device=torch.device("cpu"))
    return runtime.apply(
        context,
        draws=lambda: None,
        winner=winners,
        active=torch.ones(worlds, dtype=torch.bool),
        phi_entry=None,
        intrinsic_raw=raw,
        runtime_intrinsic_scale=torch.ones(worlds),
    )


def _term(program, term_id: str):
    return next(term for term in program.terms if term.id == term_id)


def _alive(value: str = "1.0 * energy") -> list:
    return [step_term("alive", value)]


class TestLowering:
    def test_drive_lowers_to_checked_terms(self):
        program = _program(
            authored_drive(
                extrinsic=_alive(),
                shaping=[step_term("completed_bed", "1.0", when='completed("Bed")')],
                intrinsic=_intrinsic(base_weight=0.1, weight=_CRISIS),
            )
        )
        assert [(term.id, term.ledger, term.kind) for term in program.terms] == [
            ("alive", "extrinsic", "step"),
            ("energy_lethal_min_pay", "extrinsic", "terminal"),
            ("completed_bed", "shaping", "step"),
        ]
        assert program.terms[0].when is None  # literal true folds to unconditional
        assert program.terms[2].when is not None
        assert program.intrinsic == "curiosity" and program.base_weight == 0.1 and program.weight is not None

    @pytest.mark.parametrize("weight", ["1.0", "1"])
    def test_literal_unit_weight_folds(self, weight):
        program = _program(authored_drive(extrinsic=_alive(), intrinsic=_intrinsic(base_weight=0.1, weight=weight)))
        assert program.weight is None

    def test_other_literal_weight_is_kept(self):
        program = _program(authored_drive(extrinsic=_alive(), intrinsic=_intrinsic(base_weight=0.1, weight="0.5")))
        assert program.weight is not None and isinstance(program.weight.ast, Constant)

    def test_read_free_true_gate_folds(self):
        program = _program(authored_drive(extrinsic=[step_term("alive", "1.0", when="1 < 2")]))
        assert program.terms[0].when is None

    def test_terminal_term_binds_its_terminal_index(self):
        terminals = CompiledTerminals((*_LETHAL.entries, AuthoredTerminal("goal", Constant(True), frozenset())), (0, 1))
        program = _program(authored_drive(extrinsic=[*_alive(), terminal_term("arrived", "goal", "1.0")]), terminals=terminals)
        assert [(term.kind, term.terminal_index) for term in program.terms] == [("step", None), ("terminal", 1), ("terminal", 0)]

    def test_undeclared_bar_refuses_at_compile(self):
        """A drive reading a meter the level does not declare is refused when lowered, naming it and the term path."""
        with pytest.raises(CompilationError, match="health") as excinfo:
            _program(authored_drive(extrinsic=_alive("1.0 * energy * health")), meters=("energy",))
        assert "drive:extrinsic[0].value" in str(excinfo.value)

    def test_undeclared_weight_variable_refuses_at_compile(self):
        """An intrinsic weight over a missing variable is refused when lowered, naming the variable and the field."""
        drive = authored_drive(
            extrinsic=_alive(),
            intrinsic=_intrinsic(base_weight=0.1, weight="where(nonexistent_social_score >= 0.5, 1.5, 0.5)"),
        )
        with pytest.raises(CompilationError) as excinfo:
            _program(drive)
        assert "nonexistent_social_score" in str(excinfo.value)
        assert "intrinsic.weight" in str(excinfo.value)

    def test_approach_to_undeployed_affordance_refuses_at_compile(self):
        """No silent zero for an approach target the level does not deploy."""
        drive = authored_drive(
            extrinsic=_alive(),
            shaping=[step_term("approach_bed", 'clamp(0.5 * (1.0 - distance_to_affordance("Bed") / 10.0), 0.0, 0.5)')],
        )
        with pytest.raises(CompilationError, match="Bed"):
            _program(drive, affordances=("Fridge",))

    def test_every_problem_of_a_drive_is_collected(self):
        drive = authored_drive(
            extrinsic=[step_term("a", "nope"), step_term("a", "1.0", when="false")],
            shaping=[step_term("b", "true")],
        )
        with pytest.raises(CompilationError) as excinfo:
            _program(drive)
        text = str(excinfo.value)
        for fragment in ("extrinsic[0].value", "extrinsic[1].id", "extrinsic[1].when", "shaping[0].value"):
            assert fragment in text, fragment


class TestIntrinsicWeight:
    def _weights(self, weight: str, *, meters, variables=(), values=None) -> list[float]:
        drive = authored_drive(extrinsic=_alive(), intrinsic=_intrinsic(base_weight=0.1, weight=weight))
        program = _program(drive, variables=variables)
        return _step(program, meters=meters, variables=values).intrinsic_weight.tolist()

    def test_crisis_range(self):
        assert self._weights(_CRISIS, meters={"energy": [0.1, 0.2, 0.5, 0.8]}) == [0.0, 0.0, 1.0, 1.0]

    def test_normal_range(self):
        assert self._weights(_CRISIS, meters={"energy": [0.4, 0.6, 0.8, 1.0]}) == [1.0, 1.0, 1.0, 1.0]

    def test_variable_weight(self):
        weights = self._weights(
            "where(social_score >= 0.5, 1.5, 0.5)",
            meters={"energy": [1.0] * 4},
            variables=(("social_score", "agent", "scalar"),),
            values={"social_score": [0.1, 0.3, 0.6, 0.9]},
        )
        assert weights == [0.5, 0.5, 1.5, 1.5]


class TestExtrinsicTerms:
    def test_product_of_meters(self):
        program = _program(authored_drive(extrinsic=_alive("2.0 * energy")))
        step = _step(program, meters={"energy": [0.5, 0.8, 1.0, 0.0]}, dead=(3,))
        assert torch.allclose(step.components["extrinsic"], torch.tensor([1.0, 1.6, 2.0, 0.0], dtype=torch.float64))

    def test_product_of_two_meters(self):
        program = _program(authored_drive(extrinsic=_alive("1.0 * energy * health")), meters=("energy", "health"))
        step = _step(program, meters={"energy": [0.5, 1.0, 0.2, 0.0], "health": [0.8, 1.0, 0.5, 1.0]})
        assert torch.allclose(step.components["extrinsic"], torch.tensor([0.4, 1.0, 0.1, 0.0], dtype=torch.float64), atol=1e-6)

    def test_constant_base_with_centered_bonus(self):
        program = _program(authored_drive(extrinsic=_alive("1.0 + 0.5 * (energy - 0.5)")))
        step = _step(program, meters={"energy": [0.0, 0.5, 1.0, 0.25]})
        assert torch.allclose(step.components["extrinsic"], torch.tensor([0.75, 1.0, 1.25, 0.875], dtype=torch.float64))

    def test_constant_base_with_several_bonuses(self):
        program = _program(
            authored_drive(extrinsic=_alive("2.0 + 0.5 * (energy - 0.5) + 0.3 * (health - 0.5) + 2.0 * custom_score")),
            meters=("energy", "health"),
            variables=(("custom_score", "agent", "scalar"),),
        )
        step = _step(
            program,
            meters={"energy": [0.5, 0.8, 0.2, 1.0], "health": [0.5, 0.6, 0.4, 1.0]},
            variables={"custom_score": [0.1, 0.2, 0.3, 0.4]},
        )
        assert torch.allclose(step.components["extrinsic"], torch.tensor([2.2, 2.58, 2.42, 3.2], dtype=torch.float64), atol=1e-6)

    @pytest.mark.parametrize("value", ["2.0 * energy", "1.0 + 0.5 * (energy - 0.5)"])
    def test_step_terms_pay_dead_worlds_nothing(self, value):
        program = _program(authored_drive(extrinsic=_alive(value)))
        rewards = _step(program, meters={"energy": [1.0, 0.8, 1.0, 0.9]}, dead=(2, 3)).components["extrinsic"]
        assert rewards[0] > 0.0 and rewards[1] > 0.0
        assert rewards[2] == 0.0 and rewards[3] == 0.0

    def test_variable_term(self):
        program = _program(
            authored_drive(extrinsic=[step_term("custom_reward", "custom_reward")]), variables=(("custom_reward", "agent", "scalar"),)
        )
        step = _step(program, meters={"energy": [1.0] * 4}, variables={"custom_reward": [0.5, 1.0, 1.5, 2.0]})
        assert torch.allclose(step.components["extrinsic"], torch.tensor([0.5, 1.0, 1.5, 2.0], dtype=torch.float64))
        assert [term.id for term in program.terms] == ["custom_reward", "energy_lethal_min_pay"]

    def test_gated_step_term_pays_only_where_its_gate_holds(self):
        program = _program(authored_drive(extrinsic=[step_term("rich", "0.25", when="energy > 0.5")]))
        step = _step(program, meters={"energy": [0.4, 0.6, 0.9, 0.5]})
        assert step.components["extrinsic"].tolist() == [0.0, 0.25, 0.25, 0.0]

    def test_terminal_term_pays_only_on_the_winning_transition(self):
        """The terminal step pays only its terminal terms: the step term is masked where a terminal won."""
        terminals = CompiledTerminals((*_LETHAL.entries, AuthoredTerminal("goal", Constant(True), frozenset())), (0, 1))
        program = _program(
            authored_drive(extrinsic=[step_term("alive", "0.5"), terminal_term("arrived", "goal", "1.0 + energy")]),
            terminals=terminals,
        )
        step = _step(program, meters={"energy": [0.25, 0.25, 0.25]}, winner=[-1, 1, 0])
        assert step.components["extrinsic"].tolist() == [0.5, 1.25, 0.0]


class TestShapingTerms:
    def test_approach_term(self):
        program = _program(
            authored_drive(
                extrinsic=_alive(),
                shaping=[step_term("approach_bed", 'clamp(0.5 * (1.0 - distance_to_affordance("Bed") / 10.0), 0.0, 0.5)')],
            )
        )
        step = _step(
            program,
            meters={"energy": [1.0] * 3},
            positions=torch.tensor([[1.0, 1.0], [8.0, 1.0], [20.0, 20.0]]),
            layout=AffordanceLayout(torch.tensor([[[3.0, 1.0]]]).expand(3, -1, -1), {"Bed": 0}),
            substrate=make_grid2d_substrate(distance_metric="euclidean"),
        )
        bonuses = step.components["shaping"]
        # distance 2 -> 0.5 * (1 - 2/10); distance 5 -> 0.5 * (1 - 5/10); distance ~24 -> clamped to 0.
        assert torch.isclose(bonuses[0], torch.tensor(0.4, dtype=torch.float64), atol=1e-5)
        assert torch.isclose(bonuses[1], torch.tensor(0.25, dtype=torch.float64), atol=1e-5)
        assert bonuses[2] == 0.0

    def test_approach_term_measures_euclidean_distance(self):
        program = _program(
            authored_drive(
                extrinsic=_alive(),
                shaping=[step_term("approach_bed", 'clamp(1.0 * (1.0 - distance_to_affordance("Bed") / 5.0), 0.0, 1.0)')],
            )
        )
        step = _step(
            program,
            meters={"energy": [1.0, 1.0]},
            positions=torch.tensor([[0.0, 0.0], [3.0, 0.0]]),
            layout=AffordanceLayout(torch.tensor([[[0.0, 2.0]]]).expand(2, -1, -1), {"Bed": 0}),
            substrate=make_grid2d_substrate(distance_metric="euclidean"),
        )
        assert torch.allclose(step.components["shaping"][0], torch.tensor(0.6, dtype=torch.float64))
        assert torch.allclose(step.components["shaping"][1], torch.tensor(1.0 * (1.0 - 3.606 / 5.0), dtype=torch.float64), atol=1e-3)

    def test_completion_term(self):
        program = _program(
            authored_drive(extrinsic=_alive(), shaping=[step_term("completed_bed", "1.0", when='completed("Bed")')]),
            affordances=("Bed", "Fridge"),
        )
        # World 0 completed Bed, world 1 Fridge, world 2 nothing, world 3 Bed.
        step = _step(
            program,
            meters={"energy": [1.0] * 4},
            completed={"Bed": [True, False, False, True], "Fridge": [False, True, False, False]},
        )
        assert step.components["shaping"].tolist() == [1.0, 0.0, 0.0, 1.0]

    def test_completion_term_without_completions(self):
        program = _program(authored_drive(extrinsic=_alive(), shaping=[step_term("completed_bed", "5.0", when='completed("Bed")')]))
        step = _step(program, meters={"energy": [1.0] * 3})
        assert step.components["shaping"].tolist() == [0.0, 0.0, 0.0]


class TestComposition:
    def test_composition(self):
        program = _program(
            authored_drive(
                extrinsic=_alive(),
                intrinsic=_intrinsic(base_weight=0.1, weight="where(energy >= 0.5, 1.0, 0.5)"),
                shaping=[step_term("completed_bed", "2.0", when='completed("Bed")')],
            )
        )
        # World 0 completes Bed; dead world 3 completing it is masked.
        step = _step(
            program,
            meters={"energy": [0.8, 0.6, 0.3, 0.0]},
            dead=(3,),
            intrinsic_raw=[1.0, 1.0, 1.0, 1.0],
            completed={"Bed": [True, False, False, True]},
        )
        assert torch.allclose(step.components["extrinsic"], torch.tensor([0.8, 0.6, 0.3, 0.0], dtype=torch.float64))
        assert torch.allclose(step.components["intrinsic"], torch.tensor([0.1, 0.1, 0.05, 0.0], dtype=torch.float64))
        assert torch.allclose(step.components["shaping"], torch.tensor([2.0, 0.0, 0.0, 0.0], dtype=torch.float64))
        assert torch.allclose(step.delivered, torch.tensor([2.9, 0.7, 0.35, 0.0]))
        # The published weight is not masked by the ending.
        assert torch.allclose(step.intrinsic_weight, torch.tensor([1.0, 1.0, 0.5, 0.5]))

    def test_all_components(self):
        program = _program(
            authored_drive(
                extrinsic=_alive("1.0 * energy * health"),
                intrinsic=_intrinsic(base_weight=0.1, weight="where(health >= 0.3, 1.0, 0.0)"),
                shaping=[step_term("completed_bed", "5.0", when='completed("Bed")')],
            ),
            meters=("energy", "health"),
            affordances=("Bed", "Fridge"),
        )
        step = _step(
            program,
            meters={"energy": [1.0, 0.5, 0.8], "health": [1.0, 0.5, 0.2]},
            intrinsic_raw=[2.0, 2.0, 2.0],
            completed={"Bed": [True, False, False], "Fridge": [False, True, False]},
        )
        assert torch.allclose(step.delivered, torch.tensor([6.2, 0.45, 0.16]))

    def test_components_include_intrinsic_raw(self):
        """``intrinsic_raw`` is the provider's raw times the base weight, before the weight."""
        program = _program(
            authored_drive(
                extrinsic=_alive("1.0 * energy * health"),
                intrinsic=_intrinsic(base_weight=0.5, weight="where(energy >= 0.2, 1.0, 0.0)"),
            ),
            meters=("energy", "health"),
        )
        step = _step(program, meters={"energy": [1.0, 0.5, 0.1], "health": [1.0, 0.8, 0.5]}, intrinsic_raw=[2.0, 3.0, 4.0])
        assert torch.allclose(step.components["intrinsic_raw"], torch.tensor([1.0, 1.5, 2.0]))
        assert torch.allclose(step.components["intrinsic"], torch.tensor([1.0, 1.5, 0.0], dtype=torch.float64))
        assert torch.allclose(step.intrinsic_weight, torch.tensor([1.0, 1.0, 0.0]))

    def test_no_intrinsic(self):
        program = _program(authored_drive(extrinsic=_alive("2.0 * energy")))
        step = _step(program, meters={"energy": [1.0, 0.5]})
        assert torch.allclose(step.delivered, torch.tensor([2.0, 1.0]))
        assert step.components["intrinsic"].tolist() == [0.0, 0.0]
        assert step.delivered.device == torch.device("cpu")


class TestMasksAndWeights:
    def test_dead_worlds_receive_zero_rewards(self):
        program = _program(
            authored_drive(
                extrinsic=_alive("1.0 * energy * health"),
                intrinsic=_intrinsic(base_weight=0.5),
                shaping=[step_term("completed_bed", "0.2", when='completed("Bed")')],
            ),
            meters=("energy", "health"),
        )
        step = _step(
            program,
            meters={"energy": [0.8, 0.0, 0.7, 0.6], "health": [0.9, 0.5, 0.8, 0.0]},
            dead=(1, 3),
            intrinsic_raw=[0.1, 0.2, 0.15, 0.25],
            completed={"Bed": [True] * 4},
        )
        for name in ("extrinsic", "intrinsic", "shaping"):
            assert step.components[name][1] == 0.0 and step.components[name][3] == 0.0, name
        for name in ("intrinsic", "shaping"):
            assert step.components[name][0] > 0.0 and step.components[name][2] > 0.0, name

    def test_intrinsic_is_raw_times_scale_times_base_times_weight(self):
        program = _program(authored_drive(extrinsic=_alive(), intrinsic=_intrinsic(base_weight=0.3, weight="2.0")))
        step = _step(program, meters={"energy": [1.0, 1.0]}, intrinsic_raw=[1.0, 2.0])
        assert torch.allclose(step.components["intrinsic"], torch.tensor([0.6, 1.2], dtype=torch.float64))

    def test_intrinsic_weight_applies_its_modifier(self):
        """R2a's apply_modifiers: [modifier_a] (a single 2.0 range) lowered to weight "2.0"; modifier_b is not named."""
        program = _program(authored_drive(extrinsic=_alive(), intrinsic=_intrinsic(base_weight=1.0, weight="2.0")))
        step = _step(program, meters={"energy": [0.5, 0.5]}, intrinsic_raw=[1.0, 1.0])
        assert step.components["intrinsic"].tolist() == [2.0, 2.0]

    def test_intrinsic_base_weight_applied(self):
        program = _program(authored_drive(extrinsic=_alive(), intrinsic=_intrinsic(base_weight=0.3)))
        step = _step(program, meters={"energy": [1.0, 1.0]}, intrinsic_raw=[1.0, 2.0])
        assert torch.allclose(step.components["intrinsic"], torch.tensor([0.3, 0.6], dtype=torch.float64))

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("(1.0 * energy * health) * (2.0)", [0.4, 0.36]),
            ("(0.0 + 1.0 * energy + 1.0 * health) * (2.0)", [1.8, 1.8]),
        ],
    )
    def test_extrinsic_scaled_by_a_factor(self, value, expected):
        program = _program(authored_drive(extrinsic=_alive(value)), meters=("energy", "health"))
        step = _step(program, meters={"energy": [0.5, 0.6], "health": [0.4, 0.3]})
        assert torch.allclose(step.components["extrinsic"], torch.tensor(expected, dtype=torch.float64))


class TestPotentialAdmission:
    """A potential is read at the entry state, where no interaction or draw of the step exists yet."""

    @pytest.mark.parametrize(
        "text",
        ['where(completed("Bed"), 1.0, 0.0)', 'where(interacted("Bed"), 1.0, 0.0)', 'interaction_progress("Bed")', "uniform(0.0, 1.0)"],
    )
    def test_potential_refuses_interactions_and_draws(self, text):
        facts = FunctionFacts(
            item_bounds={},
            day_lengths={"test": None},
            position_rank=2,
            affordances=frozenset({"Bed"}),
            deployed={"test": frozenset({"Bed"})},
            bounds={},
        )
        namespace = Namespace(variables=[("energy", "agent", "scalar", ())], item_profiles={}).with_function_facts(facts)
        origin = Origin(Path("."), 1, 1, "test:phi")
        assert check_expr(text, origin, REWARD_TERM, namespace).type == "float"  # a legal step term
        with pytest.raises(ExpressionCheckError):
            check_expr(text, origin, REWARD_POTENTIAL, namespace)

    @pytest.mark.parametrize("text", ['where(completed("Bed"), 1.0, 0.0)', 'where(interacted("Bed"), 1.0, 0.0)', "normal_dist(0.0, 1.0)"])
    def test_lowering_checks_a_potential_in_the_potential_context(self, text):
        """The same text lowers as a step term and refuses as a potential, at the potential's value."""
        assert _term(_program(authored_drive(shaping=[step_term("phi", text)])), "phi").kind == "step"
        with pytest.raises(CompilationError) as excinfo:
            _program(authored_drive(shaping=[potential_term("phi", text)]))
        assert "drive:shaping[0].value" in str(excinfo.value)

    def test_a_potential_must_be_numeric(self):
        with pytest.raises(CompilationError, match=r"drive:shaping\[0\]\.value: expression 'energy > 0.5' is bool, not numeric"):
            _program(authored_drive(shaping=[potential_term("phi", "energy > 0.5")]))

    def test_potential_lowers_ungated_without_draws_and_binds_gamma(self):
        program = _program(authored_drive(extrinsic=_alive(), shaping=[potential_term("phi", "2.0 * energy")]), gamma=0.75)
        phi = _term(program, "phi")
        assert (phi.kind, phi.ledger, phi.when, phi.uses_draws, phi.terminal_index) == ("potential", "shaping", None, False, None)
        assert phi.value.origin.pointer == "levels/test/drive:shaping[0].value"
        assert program.gamma == 0.75
        assert program.to_plain()["gamma"] == 0.75

    def test_gamma_is_bound_only_with_a_potential(self):
        """A drive without a potential lowers identically under any learner."""
        drive = authored_drive(extrinsic=_alive(), shaping=[step_term("bonus", "0.1")])
        assert _program(drive, gamma=0.75).gamma is None
        assert _program(drive, gamma=0.75).to_plain() == _program(drive, gamma=0.25).to_plain()

    def test_runtime_pays_inactive_rows_nothing(self):
        """The program itself masks a world already ended on entry (the env masks it again)."""
        program = _program(authored_drive(shaping=[potential_term("phi", "energy")]))
        assert program.gamma == 0.5
        context = synthetic_context(program, worlds=2, meters={"energy": torch.tensor([0.75, 0.75])})
        step = program.bind(worlds=2, device=torch.device("cpu")).apply(
            context,
            draws=lambda: None,
            winner=torch.tensor([-1, -1]),
            active=torch.tensor([True, False]),
            phi_entry=(torch.tensor([0.25, 0.25]),),
            intrinsic_raw=torch.zeros(2),
            runtime_intrinsic_scale=torch.zeros(2),
        )
        assert step.components["shaping"].tolist() == [0.5 * 0.75 - 0.25, 0.0]


@pytest.mark.parametrize(
    "ordinary,novelty,expected",
    [
        ("live", "live", [3.0, 8.0]),
        ("live", "continuing", [3.0, 7.0]),
        ("continuing", "live", [3.0, 6.0]),
        ("continuing", "continuing", [3.0, 5.0]),
    ],
)
def test_live_and_continuing_pay_are_independent_of_the_selected_stop(ordinary, novelty, expected):
    from dataclasses import replace

    terms = [
        step_term("work", "2.0").model_copy(update={"eligibility": ordinary}),
        step_term("observed_zero", "0.0").model_copy(update={"eligibility": "live"}),
        terminal_term("bonus", "energy_lethal_min", "5.0"),
    ]
    authored = authored_drive(extrinsic=terms, intrinsic=_intrinsic(base_weight=1.0))
    program = _program(replace(authored, drive=authored.drive.model_copy(update={"novelty": novelty})))
    result = _step(program, meters={"energy": [1.0, 0.0]}, winner=[-1, 0], intrinsic_raw=[1.0, 1.0])
    assert result.delivered.tolist() == expected
    assert result.fired.tolist() == [[True, ordinary == "live"], [True, True], [False, True]]
    assert result.components["intrinsic_fired"].tolist() == [True, novelty == "live"]
    assert result.terms[1].tolist() == [0.0, 0.0]
