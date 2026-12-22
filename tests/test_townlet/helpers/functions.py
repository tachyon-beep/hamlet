"""Small worlds for authored functions: a library over a few variables, and its programs run on plain tensors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
import yaml

from townlet.config.functions_config import FunctionsConfig
from townlet.config.variables_config import VariableDeclaration
from townlet.vfs.functions import WRITING_FUNCTION, FunctionLibrary, FunctionProgram, FunctionResult, compile_functions
from townlet.vfs.namespace import ExpressionSource, Namespace, bind_reads, expression_sources
from townlet.vfs.profiles import VFSProfileCompiler
from townlet.vfs.schema import VariableScope, variable_element_shape
from townlet.world.expression.checked import Origin
from townlet.world.expression.context import ExecutionContext
from townlet.world.expression.frame import Frame
from townlet.world.expression.functions import FunctionFacts

CPU = torch.device("cpu")


def agent(name: str, kind: str = "scalar", **extra: object) -> VariableDeclaration:
    initial: object = 0.0
    if kind in {"int", "bool"}:
        initial = {"int": 0, "bool": False}[kind]
    elif kind.endswith("_ref"):
        initial = -1
    elif kind.startswith("vec"):
        width = extra.get("dims", None if kind.startswith("vecN") else int(kind[3]))
        initial = [0 if kind.endswith("i") else 0.0] * width
    declaration = {
        "id": name,
        "scope": "agent",
        "type": kind,
        "expression": None,
        "lifetime": "episode",
        "readable_by": ["engine", "agent"],
        "writable_by": ["engine"],
        "exposed_to": [],
        "initial_value": initial,
        "bounds": None,
        **extra,
    }
    return VariableDeclaration.model_validate(declaration)


class World:
    """Declared variables with a library over them, and a way to run one writing function on given columns."""

    def __init__(self, functions: str, *variables: VariableDeclaration, rank: int = 2) -> None:
        self.variables = {variable.id: variable for variable in variables}
        self.facts = FunctionFacts(position_rank=rank, affordances=frozenset(), deployed={}, bounds={}, item_bounds={}, day_lengths={})
        self.namespace = Namespace(
            variables=[(v.id, v.scope, v.type, variable_element_shape(v)) for v in variables], item_profiles={}
        ).with_function_facts(self.facts)
        config = FunctionsConfig.model_validate({"version": "1.0", "functions": yaml.safe_load(functions)})
        self.library: FunctionLibrary = compile_functions(
            config,
            namespace=self.namespace,
            variables=self.variables,
            rank=rank,
            locate=lambda pointer: Origin(Path("functions.yaml"), None, None, pointer),
            declared_at=lambda name: f"groups.yaml:{name}",
        )

    @property
    def refusals(self) -> list[tuple[str, str]]:
        return [(problem.code, problem.message) for problem in self.library.problems]

    @property
    def sources(self) -> dict[str, ExpressionSource]:
        profiles = []
        for scope in (VariableScope.GLOBAL, VariableScope.AGENT):
            rows = [variable for variable in self.variables.values() if variable.scope == scope]
            if rows:
                others = [variable for variable in self.variables.values() if variable.scope != scope]
                profiles.append(VFSProfileCompiler().compile_profile(rows, cross_scope=others))
        return expression_sources(profiles)

    def program(self, name: str) -> FunctionProgram:
        assert self.library.problems == ()
        return self.library.lower(
            name, context=WRITING_FUNCTION, namespace=self.namespace.with_functions(self.library), sources=self.sources
        )

    def run(
        self,
        program: FunctionProgram,
        state: Mapping[str, torch.Tensor],
        inputs: Sequence[torch.Tensor] = (),
        mask: Sequence[bool] | None = None,
    ) -> FunctionResult:
        worlds = next(iter([*state.values(), *inputs])).shape[0]
        frame = Frame(worlds, ())
        symbols = self.namespace.entries(WRITING_FUNCTION)
        reads = bind_reads(frame, {name: symbols[name] for name in program.reads}, state)
        context = ExecutionContext(
            frame, reads, CPU, None, None, None, None, None,
            substrate=None, variable_bounds=None, interactions=None, collection_read=None, day_length=None,
        )  # fmt: skip
        live = torch.ones(worlds, dtype=torch.bool) if mask is None else torch.tensor(mask)
        return program.run(context, inputs, live, literals=program.bind_literals(CPU))
