"""The terminal subset must give each world the same result alone or in a batch."""

from dataclasses import replace
from itertools import product
from pathlib import Path

import pytest
import torch

from townlet.config.drive_as_code import TerminalRewardConfig
from townlet.config.terminals_config import TerminalConditionsConfig, TerminalConfig, TerminalsConfig
from townlet.universe.compilers.expressions import resolve_expressions
from townlet.universe.raw_configs_v21 import RawConfigsV21
from townlet.vfs.namespace import TERMINAL_PREDICATE
from townlet.world.expression.ast_nodes import OperatorType
from townlet.world.expression.context import ExecutionContext
from townlet.world.expression.evaluator import Evaluator
from townlet.world.expression.functions import FUNCTION_SPECS

_LEVEL = "L0_goal"
_SAMPLES = {
    "float": ("progress", "1.5", "bar.fuel"),
    "bool": ("progress > 0.0", "true", "bar.fuel > 2.0"),
    "int": ("if progress > 0.0 then 1 else 2", "2", "3"),
    "str": ('"euclidean"',),
}


def _function_cases():
    """Derive scalar cases from the signatures, including optional and variadic arguments."""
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
                kind = spec.return_type(list(kinds))
                if kind not in {"float", "int", "bool"}:
                    continue
                args = [_SAMPLES[k][i % len(_SAMPLES[k])] for i, k in enumerate(kinds)]
                if spec.name in {"perlin_noise", "simplex_noise"} and arity == 3:
                    args[2] = "3"
                yield pytest.param(f"{spec.name}({', '.join(args)})", kind == "bool", id=f"{spec.name}-{arity}")
                break


def _operator_cases():
    for op in OperatorType:
        if op is OperatorType.NOT:
            yield pytest.param("not (progress > 0.0)", True, id="not")
        elif op in {OperatorType.AND, OperatorType.OR}:
            yield pytest.param(f"(progress > 0.0) {op.value} (bar.fuel > 2.0)", True, id=op.name)
        else:
            is_comparison = op in {OperatorType.EQ, OperatorType.NEQ, OperatorType.GT, OperatorType.LT, OperatorType.GTE, OperatorType.LTE}
            yield pytest.param(f"progress {op.value} 1.25", is_comparison, id=op.name)
    yield pytest.param("-progress", False, id="negation")
    yield pytest.param("if progress > 0.0 then bar.fuel else 2.0", False, id="if")


@pytest.fixture(scope="module")
def terminal_pack():
    return RawConfigsV21.from_experiment_dir(Path("configs/test/terminal_goal"))


@pytest.mark.parametrize("expression,boolean", [*_operator_cases(), *_function_cases()])
@pytest.mark.parametrize("worlds", [2, 3])
def test_terminal_expression_batch_matches_single_world(terminal_pack, expression, boolean, worlds):
    # Bind each case through both production sites. Evaluate the native result at its
    # primary site so differences are not hidden by the terminal winner or a comparison.
    predicate = f"({expression}) or (progress > 100.0)" if boolean else f"({expression}) > progress"
    reward = f"if ({expression}) then 1 else 0" if boolean else expression
    level = terminal_pack.levels[_LEVEL]
    level = replace(
        level,
        family_values={
            **level.family_values,
            "terminals": TerminalsConfig(
                terminals=TerminalConditionsConfig(conditions=[TerminalConfig(id="goal", when=predicate, outcome="success")])
            ),
            "drive": level.drive.model_copy(update={"terminal_rewards": [TerminalRewardConfig(terminal="goal", value=reward)]}),
        },
    )
    raw = replace(terminal_pack, levels={_LEVEL: level})
    sites = resolve_expressions(raw, raw.source_map, _LEVEL).levels[_LEVEL]
    progress = torch.tensor([-0.25, 1.25, 2.125])[:worlds]
    fuel = torch.tensor([4.0, 0.5, 2.0])[:worlds]

    def evaluate(progress, fuel, ast):
        context = ExecutionContext(vfs={"progress": progress}, bars={"fuel": fuel}, temporal={}, device=progress.device)
        return Evaluator(context).evaluate(ast).expand_as(progress)

    for key in (f"levels/{_LEVEL}/terminals:conditions[0].when", f"levels/{_LEVEL}/drive:terminal_rewards[0].value"):
        ast = sites[key].ast
        alone = torch.cat([evaluate(progress[i : i + 1], fuel[i : i + 1], ast) for i in range(worlds)])
        torch.testing.assert_close(evaluate(progress, fuel, ast), alone, rtol=0, atol=0, equal_nan=True)
