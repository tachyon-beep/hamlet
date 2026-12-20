"""Bind generated cases at both terminal sites and compare each world alone."""

from dataclasses import replace
from itertools import product
from pathlib import Path

import pytest
import torch

from tests.test_townlet.helpers.expression import expression_context
from townlet.config.terminals_config import TerminalConditionsConfig, TerminalConfig, TerminalsConfig
from townlet.config.variables_config import VariableBody
from townlet.universe.compilers.expressions import level_namespace, resolve_expressions
from townlet.universe.parsed_pack import ParsedPack
from townlet.vfs.namespace import REWARD_TERM, TERMINAL_PREDICATE
from townlet.world.expression.ast_nodes import OperatorType
from townlet.world.expression.checked import Origin, check_expr
from townlet.world.expression.evaluator import Evaluator
from townlet.world.expression.frame import Frame
from townlet.world.expression.functions import FUNCTION_SPECS, REQUIRES_VARIABLE_BOUNDS, VectorTypes
from townlet.world.expression.parser import ExpressionParser

_LEVEL = "L0_goal"
_SAMPLES = {
    "float": ("progress", "1.5", "fuel"),
    "bool": ("progress > 0.0", "true", "fuel > 2.0"),
    "int": ("argmax(progress, 1.5)", "1", "2"),
    "str": ('"euclidean"',),
    "vecNf": ("payload", "one_hot(1, width)"),
    "vecNi": ("indices",),
    "tensor1d": ("weights",),
    "tensor2d": ("candidates",),
}

# Defined only for a positive (`log`) or non-negative (`sqrt`) argument: the samples include
# negative and zero values, so these cases read the sample raised to at least 1 (same type).
_POSITIVE_FIRST_ARGUMENT = frozenset({"log", "sqrt"})


def _function_cases():
    """Derive cases from the signatures and the same literal rules as the checker."""
    parser = ExpressionParser()
    for spec in FUNCTION_SPECS.values():
        if not set(spec.requires) <= TERMINAL_PREDICATE.carries:
            continue
        max_arity = spec.max_args if spec.max_args is not None else spec.min_args + 2
        for arity in range(spec.min_args, max_arity + 1):
            for kinds in product(_SAMPLES, repeat=arity):
                try:
                    spec.validate_args(list(kinds))
                except ValueError:
                    continue
                args = [_SAMPLES[k][i % len(_SAMPLES[k])] for i, k in enumerate(kinds)]
                if spec.name in _POSITIVE_FIRST_ARGUMENT:
                    args[0] = f"max({args[0]}, 1)"
                if REQUIRES_VARIABLE_BOUNDS in spec.requires:
                    # Scaled by declared bounds: read the pack's bounded variable.
                    args[0] = "fuel"
                nodes = tuple(parser.parse(arg.replace("width", "2")) for arg in args)
                if any(rule(spec.name, nodes, None, {}) for rule in spec.literal_rules):
                    continue
                kind = spec.return_type(list(kinds))
                expression = f"{spec.name}({', '.join(args)})"
                if kind in VectorTypes | {"tensor1d"}:
                    expression = f"gather({expression}, 0)"
                elif kind == "tensor2d":
                    expression = f"nearest(payload, {expression})"
                yield pytest.param(expression, kind == "bool", id=f"{spec.name}-{arity}-{'-'.join(kinds)}")


def _operator_cases():
    for op in OperatorType:
        if op is OperatorType.STORAGE_FLOAT32:
            continue  # Only the compiler inserts this conversion in expanded variable reads.
        if op is OperatorType.NOT:
            yield pytest.param("not (progress > 0.0)", True, id="not")
        elif op in {OperatorType.AND, OperatorType.OR}:
            yield pytest.param(f"(progress > 0.0) {op.value} (fuel > 2.0)", True, id=op.name)
        else:
            is_comparison = op in {OperatorType.EQ, OperatorType.NEQ, OperatorType.GT, OperatorType.LT, OperatorType.GTE, OperatorType.LTE}
            # A negative base to a fractional power is NaN, outside the domain.
            base = "abs(progress)" if op is OperatorType.POW else "progress"
            yield pytest.param(f"{base} {op.value} 1.25", is_comparison, id=op.name)
    yield pytest.param("-progress", False, id="negation")
    yield pytest.param("if progress > 0.0 then fuel else 2.0", False, id="if")
    yield pytest.param("gather(if progress > 0.0 then one_hot(0, width) else one_hot(1, width), 0)", False, id="vector-if")


@pytest.fixture(scope="module")
def terminal_pack():
    raw = ParsedPack.from_experiment_dir(Path("configs/test/terminal_goal"))
    # The generated cases include windows. Give both their compiler and their evaluator a live clock.
    stratum = raw.stratum.model_copy(update={"stratum": raw.stratum.stratum.model_copy(update={"temporal_support": "enabled"})})
    level = raw.levels[_LEVEL]
    settings = level.settings.model_copy(update={"active_temporal": True, "day_length": 7})
    return replace(raw, levels={_LEVEL: replace(level, settings=settings)}, family_values={**raw.family_values, "stratum": stratum})


@pytest.mark.parametrize("expression,boolean", [*_operator_cases(), *_function_cases()])
@pytest.mark.parametrize("worlds", [2, 3])
def test_terminal_expression_batch_matches_single_world(terminal_pack, expression, boolean, worlds):
    # Bind each case through both production sites. Evaluate the native result at its
    # primary site so differences are not hidden by the terminal winner or a comparison.
    expression = expression.replace("width", str(worlds))
    predicate = f"({expression}) or (progress > 100.0)" if boolean else f"({expression}) > progress"
    reward = f"if ({expression}) then 1 else 0" if boolean else expression
    level = terminal_pack.levels[_LEVEL]
    level = replace(
        level,
        family_values={
            **level.family_values,
            "terminals": TerminalsConfig(
                terminals=TerminalConditionsConfig(conditions=[TerminalConfig(id="goal", when=predicate)], stops=["goal"])
            ),
        },
    )
    new_variables = [
        VariableBody(
            id=name,
            type=kind,
            lifetime="episode",
            expression=None,
            readable_by=["engine"],
            writable_by=["engine"],
            exposed_to=[],
            bounds=None,
            initial_value=values,
            **shape,
        )
        for name, kind, values, shape in (
            ("payload", "vecNf", [0.0] * worlds, {"dims": worlds}),
            ("indices", "vecNi", [0] * worlds, {"dims": worlds}),
            ("weights", "tensor1d", [1.0] * worlds, {"shape": [worlds]}),
            ("candidates", "tensor2d", [[0.0] * worlds] * 2, {"shape": [2, worlds]}),
        )
    ]
    world = terminal_pack.family_values["variables"]
    variables = world.model_copy(update={"declarations": [*world.declarations, *new_variables]})
    raw = replace(terminal_pack, levels={_LEVEL: level}, family_values={**terminal_pack.family_values, "variables": variables})
    sites = resolve_expressions(raw, raw.source_map).levels[_LEVEL]
    progress = torch.tensor([-0.25, 1.25, 2.125])[:worlds]
    fuel = torch.tensor([4.0, 0.5, 2.0])[:worlds]

    world_rows = torch.arange(worlds)[:, None]
    values = {
        "progress": progress,
        "payload": world_rows.float() + torch.arange(worlds) * -0.5,
        "indices": (world_rows + torch.arange(worlds)) % worlds,
        "weights": torch.arange(worlds).float() - world_rows,
        "candidates": (world_rows.float() + torch.arange(worlds)).unsqueeze(1).expand(-1, 2, -1),
    }
    schema = {v.id: v.type for v in new_variables}

    def evaluate(selection, ast):
        frame = Frame(len(progress[selection]), ())
        context = expression_context(
            frame,
            vfs={name: value[selection] for name, value in values.items()},
            bars={"fuel": fuel[selection]},
            temporal={},
            schema=schema,
            day_length=level.settings.day_length,
            variable_bounds={"fuel": (torch.tensor(0.0), torch.tensor(10.0))},
        )
        return Evaluator(frame, context).settled(ast)

    # The terminal term's value is checked where the drive is lowered, in the drive term context.
    paid = check_expr(reward, Origin(Path("."), 1, 1, "drive:extrinsic[1].value"), REWARD_TERM, level_namespace(raw, _LEVEL))
    for ast in (sites[f"levels/{_LEVEL}/terminals:conditions[0].when"].ast, paid.ast):
        alone = torch.cat([evaluate(slice(i, i + 1), ast) for i in range(worlds)])
        batch = evaluate(slice(None), ast)
        assert batch.shape == (worlds,)
        torch.testing.assert_close(batch, alone, rtol=0, atol=0, equal_nan=True)
        if batch.is_floating_point():
            keep = ~batch.isnan()
            assert torch.equal(batch[keep].view(torch.uint8), alone[keep].view(torch.uint8))


@pytest.mark.parametrize("stops", [[], ["fact"]])
def test_named_fact_can_be_reported_without_a_verdict(stops):
    declaration = TerminalConditionsConfig(conditions=[TerminalConfig(id="fact", when="true")], stops=stops)
    assert declaration.model_dump() == {"conditions": [{"id": "fact", "when": "true"}], "stops": stops}


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ({"conditions": [], "stops": ["missing"]}, "Unknown event ID"),
        ({"conditions": [{"id": "x", "when": "true"}], "stops": ["x", "x"]}, "Duplicate event ID"),
        ({"conditions": [{"id": "x", "when": "true", "outcome": "success"}], "stops": ["x"]}, "Retired terminal"),
        ({"conditions": [{"id": "x", "when": "true"}]}, "stops"),
    ],
)
def test_bad_stop_references_and_retired_verdicts_are_rejected(body, reason):
    with pytest.raises(ValueError, match=reason):
        TerminalConditionsConfig.model_validate(body)
